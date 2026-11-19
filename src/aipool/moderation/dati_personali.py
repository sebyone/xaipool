"""Dati personali nel testo: numeri di telefono italiani e indirizzi email.

La policy dei contenuti non ammette dati personali di terzi. I numeri si
riconoscono dalla forma (cellulare 3xx, fisso 0x, prefisso +39/0039), dopo
avere tolto date, orari, prezzi e coordinate, che hanno le stesse cifre.
"""

from __future__ import annotations

import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}", re.IGNORECASE)

# Tolte prima di cercare i numeri: diventano "|", che spezza la sequenza.
NON_TELEFONI = [re.compile(forma, re.IGNORECASE) for forma in (
    r"\b(?:0?[1-9]|[12]\d|3[01])[./-](?:0?[1-9]|1[0-2])[./-]\d{2,4}\b",   # date
    r"\b\d{1,2}[.:]\d{2}\s*[-–]\s*\d{1,2}[.:]\d{2}\b",         # fasce orarie
    r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b",                          # orari
    r"(?:€|\beur(?:o)?\b)\s*\d[\d.,]*",                         # prezzi
    r"\d[\d.,]*\s*(?:€|\beuro\b|\beur\b)",
    r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b",                        # migliaia: 350.000.000
    r"\b[1-9]\d?[.,]\d{4,}\b",                                  # coordinate: 39.298312
    r"\b(?:prot(?:ocollo)?\.?|pratica|codice|cod\.|matricola)\s*\d[\d\s./-]*",
)]

_SEP = r"[\s.\-/()]{1,2}"
TELEFONO = re.compile(rf"(?<![\w+])(?:(?:\+|00)\s?39(?:{_SEP})?)?\(?\d+(?:{_SEP}\d+)*(?!\w)")
PREFISSO = re.compile(r"(?:\+|00)\s?39")


def _e_telefono(candidato: str) -> bool:
    prefisso = PREFISSO.match(candidato)
    gruppi = re.findall(r"\d+", candidato[prefisso.end():] if prefisso else candidato)
    if not gruppi:
        return False
    cifre = "".join(gruppi)
    # senza prefisso il primo gruppo deve essere un 3xx o uno 0x: "31-33-35-37-39"
    # sono civici, non un cellulare
    if cifre.startswith("3"):
        return 9 <= len(cifre) <= 10 and (prefisso or len(gruppi[0]) >= 3)
    if cifre.startswith("0") and not cifre.startswith("00"):
        return 6 <= len(cifre) <= 11 and (prefisso or len(gruppi[0]) >= 2)
    return False


def find(text: str) -> str | None:
    """"telefono" | "email" | None: il tipo, mai il dato (finisce nei log)."""
    text = str(text or "")
    if EMAIL.search(text):
        return "email"
    for forma in NON_TELEFONI:
        text = forma.sub("|", text)
    if any(_e_telefono(m.group(0)) for m in TELEFONO.finditer(text)):
        return "telefono"
    return None
