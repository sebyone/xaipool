"""Cascata di moderazione (portata da aiasm): testo, immagini, o entrambi.

    testo:     regole -> Naive Bayes -> XLM-R -> giudizio LLM
    immagine:  YOLO/NudeNet (nudita' rifiuta, persone e veicoli sfocati) -> giudizio LLM -> OCR + regole

Ordinata per costo: il primo rifiuto ferma quel contenuto. Un controllo incerto e' `dubbio` e va a un
operatore (`da_validare`), mai a un rifiuto automatico. Un errore tecnico (pool giu', stadio mancante)
non e' mai un verdetto: `riprova`.

Il giudizio LLM e l'OCR sono modelli del pool (`PoolClient`); Naive Bayes, XLM-R e YOLO girano in questo
processo, sulla fetta MIG dell'istanza.
"""
from __future__ import annotations

import base64
import logging
import threading
from dataclasses import dataclass, field
from time import perf_counter

from aipool.common.client import PoolError
from aipool.moderation import alfanumerico, blasphemy, dati_personali, esiti, immagini
from aipool.moderation.giudizio import RispostaNonValida

log = logging.getLogger(__name__)

# soglie di default (come aiasm): rifiuto da `soglia`, dubbio nella banda [dubbio, soglia)
NB_SOGLIA, TOX_SOGLIA = 0.85, 0.9
NB_DUBBIO, TOX_DUBBIO = 0.7, 0.8
# etichette di nudita' esplicita (minuscole, come le restituisce visione.YoloCV): rifiuto invece di sfocatura
NUDITA = {"female_breast_exposed", "female_genitalia_exposed", "male_genitalia_exposed",
          "buttocks_exposed", "anus_exposed"}
OCR_MIN_CARATTERI = 6          # sotto, l'OCR ha letto rumore (una foto di paesaggio non ha testo)
GIUDICE_LATO_MAX = 896         # px: ~1000 token di immagine, lontano dal contesto del modello


@dataclass
class Stadio:
    name: str
    status: str                       # passed | rejected | dubbio | skipped | error | busy
    reason: str | None = None
    detail: dict = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def as_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "reason": self.reason,
                "detail": self.detail, "elapsed_ms": round(self.elapsed_ms, 2)}


class Moderazione:
    """`nb`, `tox`, `yolo`: gli stadi locali (None = non caricato); `giudice`: giudizio.Giudice;
    `ocr`: ocr.Ocr. Uno stadio in `obbligatori` che manca da' `riprova`, mai un controllo in meno."""

    def __init__(self, *, nb=None, tox=None, yolo=None, giudice=None, ocr=None,
                 opzioni: dict | None = None, obbligatori=()):
        o = opzioni or {}
        self.nb, self.tox, self.yolo, self.giudice, self.ocr = nb, tox, yolo, giudice, ocr
        self.nb_soglia = float(o.get("nb_threshold", NB_SOGLIA))
        self.tox_soglia = float(o.get("tox_threshold", TOX_SOGLIA))
        self.nb_dubbio = min(self.nb_soglia, float(o.get("nb_dubbio", NB_DUBBIO)))
        self.tox_dubbio = min(self.tox_soglia, float(o.get("tox_dubbio", TOX_DUBBIO)))
        self.max_image_side = int(o.get("max_image_side", 1280))
        self.obbligatori = frozenset(obbligatori)
        self._lock = {"tox": threading.Lock(), "yolo": threading.Lock()}  # un'istanza sola: forward serializzato

    # ------------------------------------------------------------------ stadi
    def _mancante(self, name: str) -> Stadio:
        if name in self.obbligatori:
            return Stadio(name, "error", reason="stadio_mancante")
        return Stadio(name, "skipped", reason="no_model")

    def problemi(self) -> list[str]:
        return [f"stadio '{n}' non caricato" for n in sorted(self.obbligatori) if getattr(self, n, None) is None]

    @staticmethod
    def _esegui(name: str, f) -> Stadio:
        """Lo stadio con le eccezioni tradotte: pool giu' `busy` (non conta), il resto `error`."""
        t0 = perf_counter()
        try:
            s = f()
        except PoolError as e:
            return Stadio(name, "busy", reason=f"pool: {e}"[:200], elapsed_ms=1000 * (perf_counter() - t0))
        except immagini.ImmagineNonValida as e:
            return Stadio(name, "error", reason=f"{esiti_immagine_non_valida()}: {e}")
        except Exception as e:  # noqa: BLE001
            log.exception("stadio %s fallito", name)
            return Stadio(name, "error", reason=str(e)[:200])
        s.elapsed_ms = s.elapsed_ms or 1000 * (perf_counter() - t0)
        return s

    def run_regole(self, testo: str) -> Stadio:
        """Bestemmie, dati personali, lettere+cifre: i casi che i classificatori non imparano."""
        for reason, detail_key, trova in (("blasphemy", "bestemmia", blasphemy.find),
                                          ("dati_personali", "tipo", dati_personali.find),
                                          ("alphanumeric_word", "parola", alfanumerico.find)):
            trovato = trova(testo)
            if trovato:
                return Stadio("regole", "rejected", reason=reason, detail={detail_key: trovato})
        return Stadio("regole", "passed")

    def run_nb(self, testo: str, con_dubbio: bool) -> Stadio:
        if self.nb is None or not self.nb.is_trained():
            return self._mancante("nb")
        score, segmento = self.nb.classify(testo)
        detail = {"score": round(score, 4), "threshold": self.nb_soglia}
        if score >= self.nb_soglia:
            return Stadio("nb", "rejected", reason="text_flagged", detail={**detail, "segmento": segmento[:80]})
        if con_dubbio and score >= self.nb_dubbio:
            return Stadio("nb", "dubbio", reason="testo_dubbio", detail={**detail, "segmento": segmento[:80]})
        return Stadio("nb", "passed", detail=detail)

    def run_tox(self, testo: str, con_dubbio: bool) -> Stadio:
        if self.tox is None:
            return self._mancante("tox")
        with self._lock["tox"]:
            score = self.tox.score(testo)
        detail = {"score": round(score, 4), "threshold": self.tox_soglia}
        if score >= self.tox_soglia:
            return Stadio("tox", "rejected", reason="text_flagged", detail=detail)
        if con_dubbio and score >= self.tox_dubbio:
            return Stadio("tox", "dubbio", reason="testo_dubbio", detail=detail)
        return Stadio("tox", "passed", detail=detail)

    @staticmethod
    def _giudizio(g: dict) -> Stadio:
        """blocca -> rifiuto `inopportuno_<categoria>`; dubbio -> `contenuto_dubbio`."""
        detail = {"esito": g["esito"], "categoria": g["categoria"], "motivo": g["motivo"]}
        if g["esito"] == "blocca":
            return Stadio("giudice", "rejected", reason=f"inopportuno_{g['categoria'] or 'generico'}", detail=detail)
        if g["esito"] == "dubbio":
            return Stadio("giudice", "dubbio", reason="contenuto_dubbio", detail=detail)
        return Stadio("giudice", "passed", detail=detail)

    # ------------------------------------------------------------------ testo
    def modera_testo(self, testo: str, usa_giudice: bool) -> list[Stadio]:
        """Gli stadi eseguiti, fino al primo rifiuto. Con il giudice attivo decide lui sui casi
        incerti: la banda di dubbio di NB e XLM-R (pensata per le segnalazioni) e' spenta."""
        con_dubbio = not usa_giudice
        stadi: list[Stadio] = []
        for name, f in (("regole", lambda: self.run_regole(testo)),
                        ("nb", lambda: self.run_nb(testo, con_dubbio)),
                        ("tox", lambda: self.run_tox(testo, con_dubbio))):
            stadi.append(self._esegui(name, f))
            if stadi[-1].status in ("rejected", "error", "busy"):
                return stadi
        if usa_giudice:
            stadi.append(self._esegui("giudice", lambda: self._giudizio(self.giudice.testo(testo))))
        return stadi

    # ------------------------------------------------------------------ immagine
    def _yolo(self, frame):
        if self.yolo is None:
            return self._mancante("yolo"), frame
        t0 = perf_counter()
        with self._lock["yolo"]:
            trovati = self.yolo.detect(frame)
            esplicite = [d for d in trovati if d[0] in NUDITA]
            if esplicite:
                return Stadio("yolo", "rejected", reason="explicit_image",
                              detail={"explicit": sorted({d[0] for d in esplicite})},
                              elapsed_ms=1000 * (perf_counter() - t0)), frame
            da_sfocare = [d for d in trovati if d not in esplicite]
            frame = self.yolo.blur(frame, da_sfocare)
        return Stadio("yolo", "passed", detail={"blurred": len(da_sfocare)},
                      elapsed_ms=1000 * (perf_counter() - t0)), frame

    @staticmethod
    def _jpeg_per_modello(frame) -> bytes:
        import cv2

        lato = max(frame.shape[:2])
        if lato > GIUDICE_LATO_MAX:  # il contesto del modello e' di 8192 token: una foto grande li sfora
            s = GIUDICE_LATO_MAX / lato
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        jpeg = immagini.codifica_jpeg(frame, 85)
        if jpeg is None:
            raise ValueError("immagine non codificabile per il modello")
        return jpeg

    def _ocr_regole(self, jpeg: bytes) -> Stadio:
        """Testo letto nella foto -> stesse regole del testo: telefono/email sono dati personali."""
        letto = self.ocr.leggi(jpeg)
        if len(letto.strip()) < OCR_MIN_CARATTERI:
            return Stadio("ocr", "passed", detail={"caratteri": len(letto.strip())})
        for reason, trova in (("blasphemy", blasphemy.find), ("dati_personali", dati_personali.find)):
            if trova(letto):
                return Stadio("ocr", "rejected", reason=reason, detail={"caratteri": len(letto)})
        if self.nb is not None and self.nb.is_trained():
            score, segmento = self.nb.classify(letto)
            if score >= self.nb_soglia:
                return Stadio("ocr", "rejected", reason="text_flagged",
                              detail={"score": round(score, 4), "segmento": segmento[:80]})
        return Stadio("ocr", "passed", detail={"caratteri": len(letto)})

    def modera_immagine(self, dati: bytes, usa_giudice: bool, usa_ocr: bool) -> tuple[list[Stadio], object]:
        """(stadi, frame sanificato). Si ferma al primo rifiuto."""
        stadi: list[Stadio] = []
        try:
            frame = immagini.decodifica(dati, self.max_image_side)
        except immagini.ImmagineNonValida as e:
            return [Stadio("immagine", "error", reason=f"{esiti_immagine_non_valida()}: {e}")], None
        stadio_yolo, frame = self._yolo(frame)
        stadi.append(stadio_yolo)
        if stadio_yolo.status in ("rejected", "error", "busy"):
            return stadi, frame
        jpeg = None
        if usa_giudice or usa_ocr:
            try:
                jpeg = self._jpeg_per_modello(frame)  # sull'immagine gia' sanificata
            except ValueError as e:
                stadi.append(Stadio("immagine", "error", reason=str(e)))
                return stadi, frame
        if usa_giudice:
            stadi.append(self._esegui("giudice", lambda: self._giudizio(self.giudice.immagine(jpeg))))
            if stadi[-1].status in ("rejected", "error", "busy"):
                return stadi, frame
        if usa_ocr:
            stadi.append(self._esegui("ocr", lambda: self._ocr_regole(jpeg)))
        return stadi, frame

    # ------------------------------------------------------------------ insieme
    def modera(self, testo: str | None, immagini_dati: list[bytes], opzioni: dict | None = None) -> dict:
        """Verdetto su testo e/o immagini. Serve almeno uno dei due."""
        o = opzioni or {}
        testo = (testo or "").strip() or None
        if not testo and not immagini_dati:
            raise ValueError("serve almeno un testo o un'immagine")
        usa_giudice = bool(o.get("giudice", True)) and self.giudice is not None
        usa_ocr = bool(o.get("ocr", True)) and self.ocr is not None
        t0 = perf_counter()

        out_testo, out_img = [], []
        motivi, dubbi, errori, busy = [], [], [], False

        def raccogli(stadi: list[Stadio], dove: str):
            nonlocal busy
            for s in stadi:
                if s.status == "rejected":
                    motivi.append(f"{dove}: {s.reason}")
                elif s.status == "dubbio":
                    dubbi.append(f"{dove}: {s.reason}")
                elif s.status == "busy":
                    busy = True
                    errori.append(f"{dove}/{s.name}: {s.reason}")
                elif s.status == "error":
                    errori.append(f"{dove}/{s.name}: {s.reason}")

        if testo:
            out_testo = self.modera_testo(testo, usa_giudice)
            raccogli(out_testo, "testo")
        # se il testo e' rifiutato le immagini non si elaborano nemmeno (come in aiasm)
        if not motivi:
            for n, dati in enumerate(immagini_dati, 1):
                stadi, frame = self.modera_immagine(dati, usa_giudice, usa_ocr)
                voce = {"n": n, "stages": [s.as_dict() for s in stadi]}
                if o.get("restituisci_immagini") and frame is not None and not any(
                        s.status in ("rejected", "error", "busy") for s in stadi):
                    jpeg = immagini.codifica_jpeg(frame, 85)
                    if jpeg:
                        voce["sanificata"] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
                out_img.append(voce)
                raccogli(stadi, f"#{n}")

        if motivi:
            verdetto = "rifiuta"
        elif errori:
            verdetto = "riprova"
        elif dubbi:
            verdetto = "da_validare"
        else:
            verdetto = "approva"
        esito = {"accettata": verdetto == "approva", "motivo": "; ".join(motivi) or None}
        return {"verdetto": verdetto, "accettata": esito["accettata"], "motivo": esito["motivo"],
                "dubbi": dubbi, "errori": errori, "busy": busy,
                "nota": (esiti.testo_esito(esito) if verdetto == "rifiuta"
                         else esiti.testo_dubbio(dubbi) if verdetto == "da_validare"
                         else esiti.APPROVATO if verdetto == "approva" else None),
                "testo": [s.as_dict() for s in out_testo] or None,
                "immagini": out_img, "total_ms": round(1000 * (perf_counter() - t0), 2)}


def esiti_immagine_non_valida() -> str:
    return "immagine_non_valida"


__all__ = ["Moderazione", "Stadio", "RispostaNonValida"]
