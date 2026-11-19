"""
Filtro sulle parole che mescolano lettere e cifre (`c0glione`, `f1ca`).

Fuori dalle misure e dalle sigle stradali, le cifre dentro una parola sono un
modo di non farsi leggere: il Naive Bayes il leetspeak lo prende solo se la
parola sciolta l'ha gia' vista, l'XLM-R per niente. Le eccezioni servono alle
segnalazioni civiche ("buca di 50cm sulla SS106 al civico 12b").
"""

from __future__ import annotations

import re
import unicodedata

# lettere e cifre attaccate: "r0ma12" e' un token, "via Roma, 12" sono due
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

ECCEZIONI = (
    # misura + unita': 50cm, 3km, 2h, 10mq, 220v
    r"^\d+(?:[.,]\d+)?(?:mm|cm|dm|m|km|mq|mc|kg|g|t|h|min|s|l|ml|v|w|kw|a|hz|°c|%)$",
    # strade: SS106, SP12, A2, E45, SR534
    r"^(?:ss|sp|sr|sc|a|e)\d{1,4}$",
    # civico con lettera: 12b, 12/a
    r"^\d{1,4}[a-z]$",
    # sigle: covid19, art4, l241, dpr380, mp3, h2o, 3d
    r"^(?:covid|art|l|dl|dlgs|dpr|dm|mp|h|d)\d{1,4}$",
)
ECCEZIONI_RE = [re.compile(forma) for forma in ECCEZIONI]


def _piatto(text: str) -> str:
    """Minuscolo e senza accenti, ma col leetspeak intatto."""
    piatto = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(char for char in piatto if not unicodedata.combining(char))


def ammesso(token: str) -> bool:
    return any(forma.match(token) for forma in ECCEZIONI_RE)


def find(text: str) -> str | None:
    """La prima parola lettere+cifre non ammessa (per mostrare il motivo), o None."""
    for token in TOKEN.findall(_piatto(text or "")):
        if not (any(c.isalpha() for c in token) and any(c.isdigit() for c in token)):
            continue
        if ammesso(token):
            continue
        return token
    return None


def contains(text: str) -> bool:
    return find(text) is not None
