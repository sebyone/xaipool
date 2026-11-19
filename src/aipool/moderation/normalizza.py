"""Normalizzazione del testo, uguale in addestramento e in predizione (regole e Naive Bayes).

Modulo leggero di proposito: le regole (bestemmie, ...) la usano senza portarsi dietro sklearn.
"""
import re
import unicodedata

LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
LEET_TABLE = str.maketrans(LEET)

REPEATED = re.compile(r"(.)\1{2,}")
PUNCTUATION = re.compile(r"[^\w\s]")
SPACES = re.compile(r"\s+")


def deleet(token: str) -> str:
    """Scioglie il leetspeak solo nei token con lettere: "m3rda" si', "2024" no."""
    if any(char.isalpha() for char in token) and any(char in LEET for char in token):
        return token.translate(LEET_TABLE)
    return token


def normalize(text: str) -> str:
    """Minuscolo, senza accenti, leetspeak sciolto, ripetizioni compattate
    (in training e in predizione)."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = " ".join(deleet(token) for token in text.split())
    text = REPEATED.sub(r"\1\1", text)          # "stupidoooo" -> "stupidoo"
    text = PUNCTUATION.sub(" ", text)
    return SPACES.sub(" ", text).strip()
