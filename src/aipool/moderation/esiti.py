"""L'esito della moderazione come frase per il cittadino.

Va al backend come `note` nell'unlock: finisce in `annotazioni` e nell'email
di cambio stato (se lo stato ha `avvisa_email > 0`). Quindi niente gergo, ne'
modelli ne' soglie, e il rifiuto dichiara sempre di essere automatico.
"""

from __future__ import annotations

#: Codice della pipeline -> motivo, da incastonare in una frase. Un codice
#: sconosciuto ricade su `_GENERICO`: mai un codice grezzo in un'email.
MOTIVI = {
    "blasphemy":           "contiene espressioni blasfeme",
    "alphanumeric_word":   "contiene parole con lettere e cifre mescolate, "
                           "usate di solito per aggirare i filtri",
    "text_flagged":        "contiene linguaggio offensivo o inappropriato",
    "explicit_image":      "contiene un'immagine con contenuti espliciti",
    "unsafe_content":      "contiene un'immagine con contenuti inappropriati",
    "image_text_mismatch": "contiene un'immagine che non corrisponde a quanto "
                           "descritto nel testo",
    "senza_contenuto":     "non contiene ne' testo ne' immagini",
    "inopportuno_sesso":   "contiene contenuti a sfondo sessuale",
    "inopportuno_religione": "contiene contenuti offensivi o inappropriati in ambito religioso",
    "inopportuno_odio":    "contiene contenuti offensivi o discriminatori",
    "inopportuno_politica": "contiene propaganda politica",
    "inopportuno_violenza": "contiene contenuti violenti",
    "inopportuno_dati_personali": "contiene dati personali che non possono essere pubblicati",
    "inopportuno_spam":    "contiene pubblicita' o promozioni",
    "inopportuno_generico": "contiene contenuti non adatti alla pubblicazione",
    "dati_personali":      "contiene dati personali, come numeri di telefono o "
                           "indirizzi email, che non possono essere pubblicati",
    "risposta_non_pertinente": "la risposta non e' pertinente alla domanda",
    "risposta_fuori_tema":     "la risposta parla d'altro rispetto alla domanda",
    "risposta_non_risponde":   "la risposta non risponde a quanto chiesto",
    "risposta_promozionale":   "la risposta contiene pubblicita' o promozioni",
}

#: Codici di un dubbio (`da_validare`) -> frase per la nota.
DUBBI = {
    "testo_dubbio":            "il testo potrebbe contenere linguaggio inappropriato",
    "testo_leggibile":         "testo leggibile o loghi da oscurare: verificare",
    "domanda_non_disponibile": "domanda non disponibile",
    "contenuto_dubbio":        "il contenuto potrebbe non essere adatto alla pubblicazione",
}
_DUBBIO_GENERICO = "un controllo automatico non ha dato un esito certo"

_DUBBIO = ("Contributo in attesa di verifica da parte di un operatore: la "
           "verifica automatica non ha potuto decidere da sola ({motivi}). Non "
           "si tratta di un rifiuto: il contributo sara' valutato da una persona.")

APPROVATO = ("Contributo verificato automaticamente e ritenuto conforme "
             "alle regole di pubblicazione.")

_RIFIUTO = "Contributo non pubblicato: la verifica automatica ha rilevato che {motivo}."
_CODA = ("La verifica e' eseguita da un sistema automatico e puo' contenere "
         "errori: se ritieni che il contributo sia conforme, puoi rivolgerti "
         "all'ente di riferimento.")

_GENERICO = "non rispetta le regole di pubblicazione"

#: Dopo `tentativi_max` errori tecnici: non e' un rifiuto, e il testo lo dice.
_DA_VALIDARE = ("Contributo in attesa di verifica da parte di un operatore: "
                "la verifica automatica non e' riuscita a completare il "
                "controllo dopo {tentativi} tentativi ({causa}). Non si tratta "
                "di un rifiuto: il contributo sara' valutato da una persona.")

#: Le `causa` di `segnalazioni.DaRiprovare` -> frase.
CAUSE = {
    "immagine_non_disponibile": "un'immagine allegata non si riesce a scaricare",
    "immagine_non_valida":      "un'immagine allegata non si riesce a leggere "
                                "o supera i limiti di dimensione",
    "controllo_in_errore":      "uno dei controlli automatici e' andato in errore",
    "errore_piattaforma":       "errore nel dialogo con la piattaforma",
}
_CAUSA_GENERICA = "errore tecnico"


def _codici(motivo: str | None) -> list[str]:
    """I codici distinti di `"testo: blasphemy"` o `"#1: explicit_image; #2: ..."`."""
    if not motivo:
        return []
    codici = []
    for segmento in motivo.split(";"):
        _, _, codice = segmento.rpartition(":")
        codice = codice.strip()
        if codice and codice not in codici:
            codici.append(codice)
    return codici


def testo_da_validare(tentativi: int, causa: str | None,
                      immagine: int | None = None) -> str:
    """La `note` per un contenuto mandato a un operatore."""
    frase = CAUSE.get(causa or "", _CAUSA_GENERICA)
    if immagine is not None and causa in ("immagine_non_disponibile",
                                          "immagine_non_valida"):
        frase = frase.replace("un'immagine allegata", f"l'immagine n. {immagine}")
    return _DA_VALIDARE.format(tentativi=tentativi, causa=frase)


def testo_dubbio(dubbi: list[str]) -> str:
    """La `note` per un dubbio: `["testo: testo_dubbio", "#2: testo_leggibile"]`."""
    frasi = []
    for dubbio in dubbi:
        dove, _, codice = dubbio.rpartition(":")
        frase = DUBBI.get(codice.strip(), _DUBBIO_GENERICO)
        if dove.strip().startswith("#"):
            frase = f"immagine n. {dove.strip()[1:]}: {frase}"
        if frase not in frasi:
            frasi.append(frase)
    return _DUBBIO.format(motivi="; ".join(frasi) or _DUBBIO_GENERICO)


def testo_esito(esito: dict) -> str:
    """La `note` per l'esito di `Moderatore._modera()`: i motivi distinti."""
    if esito.get("accettata"):
        return APPROVATO
    distinti = []
    for codice in _codici(esito.get("motivo")):
        testo = MOTIVI.get(codice, _GENERICO)
        if testo not in distinti:
            distinti.append(testo)
    motivo = "; ".join(distinti) or _GENERICO
    return _RIFIUTO.format(motivo=motivo) + " " + _CODA
