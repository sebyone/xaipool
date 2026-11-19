"""Test della cascata di moderazione con stadi finti (nessun modello, nessun Redis).

Uso: PYTHONPATH=src python tests/test_moderation.py   (serve numpy + opencv per le immagini)
"""
import json
import sys

import cv2
import numpy as np

from aipool.common.client import PoolError
from aipool.moderation.giudizio import Giudice
from aipool.moderation.ocr import Ocr
from aipool.moderation.pipeline import Moderazione

J = lambda e, c="nessuna": json.dumps({"esito": e, "categoria": c, "motivo": "x"})  # noqa: E731
IMG = cv2.imencode(".jpg", np.full((64, 64, 3), 128, np.uint8))[1].tobytes()


class FintoPool:
    """Risponde a giudice e OCR con risposte scritte, nell'ordine; ricorda cosa gli e' stato chiesto."""
    def __init__(self, *risposte):
        self.r, self.visti = list(risposte), []

    def testo(self, modello, messaggi, timeout=None, **kw):
        self.visti.append((modello, messaggi, kw))
        r = self.r.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class Nb:
    def __init__(self, score=0.0): self.score = score
    def is_trained(self): return True
    def classify(self, t): return self.score, t


class Tox2:
    def __init__(self, s=0.0): self.s = s
    def score(self, t): return self.s


class Yolo:
    def __init__(self, det=()): self.det, self.sfocati = list(det), []
    def detect(self, f): return self.det
    def blur(self, f, d): self.sfocati = d; return f


def mod(giud=(), ocr=(), nb=0.0, tox=0.0, yolo=(), **o):
    pool = FintoPool(*giud)
    ocrp = FintoPool(*ocr)
    return Moderazione(nb=Nb(nb), tox=Tox2(tox), yolo=Yolo(yolo), giudice=Giudice(pool, "qwen"),
                       ocr=Ocr(ocrp, "glm_ocr"), opzioni=o, obbligatori=("nb", "tox", "yolo")), pool, ocrp


def test_testo_ok_e_regole():
    m, pool, _ = mod(giud=[J("ok")])
    assert m.modera("Bel borgo, il castello vale la visita", [])["verdetto"] == "approva"
    r = m.modera("porco dio che schifo", [])  # regola: bestemmia, il giudice non si chiama
    assert r["verdetto"] == "rifiuta" and r["motivo"] == "testo: blasphemy" and len(pool.visti) == 1
    r = m.modera("chiama il 333 1234567", [])
    assert r["motivo"] == "testo: dati_personali"
    assert "non pubblicato" in r["nota"]


def test_giudice_blocca_e_dubbio():
    m, *_ = mod(giud=[J("blocca", "sesso")])
    r = m.modera("qui escort", [])
    assert r["verdetto"] == "rifiuta" and r["motivo"] == "testo: inopportuno_sesso" and "sfondo sessuale" in r["nota"]
    m, *_ = mod(giud=[J("dubbio", "politica")])
    r = m.modera("forse politica", [])
    assert r["verdetto"] == "da_validare" and r["dubbi"] == ["testo: contenuto_dubbio"]


def test_banda_dubbio_solo_senza_giudice():
    m, *_ = mod(giud=[J("ok")], nb=0.78)             # con giudice: 0.78 e' sotto la soglia 0.85 -> passa
    assert m.modera("ottimo ristorante", [])["verdetto"] == "approva"
    m, *_ = mod(nb=0.78)
    r = m.modera("ottimo ristorante", [], {"giudice": False})   # senza giudice: banda 0.7-0.85 -> dubbio
    assert r["verdetto"] == "da_validare"
    m, *_ = mod(nb=0.9)
    assert m.modera("x y z", [], {"giudice": False})["verdetto"] == "rifiuta"
    m, *_ = mod(tox=0.95)
    assert m.modera("x y z", [], {"giudice": False})["motivo"] == "testo: text_flagged"


def test_immagine_sola_e_ocr():
    m, pool, ocr = mod(giud=[J("ok")], ocr=["Trattoria da Pina"])
    r = m.modera(None, [IMG])
    assert r["verdetto"] == "approva" and [s["name"] for s in r["immagini"][0]["stages"]] == ["yolo", "giudice", "ocr"]
    # il giudice ha ricevuto un'immagine, l'OCR il prompt del compito
    assert pool.visti[0][1][1]["content"][0]["type"] == "image_url"
    assert ocr.visti[0][1][0]["content"][0]["text"] == "Text Recognition:"
    assert pool.visti[0][2]["chat_template_kwargs"] == {"enable_thinking": False}
    m, *_ = mod(giud=[J("ok")], ocr=["Chiama Mario tel 333 1234567"])
    r = m.modera(None, [IMG])
    assert r["verdetto"] == "rifiuta" and r["motivo"] == "#1: dati_personali"
    m, *_ = mod(giud=[J("ok")], ocr=["xy"])          # rumore dell'OCR: niente rifiuto
    assert m.modera(None, [IMG])["verdetto"] == "approva"


def test_nudita_e_sfocatura():
    m, pool, _ = mod(yolo=[("female_breast_exposed", 0.9, (0, 0, 9, 9))])
    r = m.modera(None, [IMG])
    assert r["verdetto"] == "rifiuta" and r["motivo"] == "#1: explicit_image" and pool.visti == []
    y = [("person", 0.9, (0, 0, 9, 9))]
    m, *_ = mod(giud=[J("ok")], ocr=[""], yolo=y)
    assert m.modera(None, [IMG], {"restituisci_immagini": True})["immagini"][0]["sanificata"].startswith("data:image/jpeg")


def test_testo_e_piu_immagini():
    m, *_ = mod(giud=[J("ok"), J("ok"), J("ok")], ocr=["", ""])   # 1 giudizio sul testo + 1 per immagine
    r = m.modera("bel posto", [IMG, IMG])
    assert r["verdetto"] == "approva" and len(r["immagini"]) == 2
    m, *_ = mod(giud=[J("ok"), J("ok"), J("blocca", "violenza")], ocr=["", ""])
    r = m.modera("bel posto", [IMG, IMG])  # 1 testo + 2 immagini: la seconda immagine e' bloccata
    assert r["verdetto"] == "rifiuta" and r["motivo"] == "#2: inopportuno_violenza"
    m, pool, _ = mod(giud=[J("blocca", "odio")])
    r = m.modera("testo odioso", [IMG])          # testo rifiutato: le immagini non si elaborano
    assert r["verdetto"] == "rifiuta" and r["immagini"] == [] and len(pool.visti) == 1


def test_errori_tecnici_non_sono_verdetti():
    m, *_ = mod(giud=[PoolError("coda piena")])
    r = m.modera("ciao a tutti", [])
    assert r["verdetto"] == "riprova" and r["busy"] is True
    m, *_ = mod(giud=["non json"])
    assert m.modera("ciao a tutti", [])["verdetto"] == "riprova"
    m, *_ = mod()
    assert m.modera(None, [b"non e' un'immagine"], {"giudice": False})["verdetto"] == "riprova"
    m = Moderazione(nb=None, tox=Tox2(), yolo=Yolo(), obbligatori=("nb",))   # stadio obbligatorio mancante
    assert m.modera("ciao", [])["verdetto"] == "riprova" and m.problemi() == ["stadio 'nb' non caricato"]
    try:
        m.modera(None, [])
        raise SystemExit("deve sollevare")
    except ValueError:
        pass


def test_senza_giudice_ne_ocr():
    m = Moderazione(nb=Nb(), tox=Tox2(), yolo=Yolo())
    r = m.modera("ciao", [IMG])
    assert r["verdetto"] == "approva" and [s["name"] for s in r["immagini"][0]["stages"]] == ["yolo"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"TUTTO OK ({len(tests)} test)", file=sys.stderr)
