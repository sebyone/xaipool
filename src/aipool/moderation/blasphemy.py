"""
Rilevatore di bestemmie italiane: un lemma religioso e uno profano vicini o
attaccati. Nel train ce ne sono 8 su 15.422 righe, quindi una regola invece di
un modello. Lavora sul testo di naive_bayes.normalize ("d1o can3" = "dio cane").
"""

from aipool.moderation.normalizza import normalize

# Forme intere, non prefissi: "crist" prenderebbe "cristallo" e "Cristina".
RELIGIOUS = {
    "dio", "ddio", "dii", "iddio", "diu", "dee",
    "madonna", "madonne", "madonn", "madonnina", "maronna", "madosca",
    "gesu", "gesucristo", "giesu", "gesucrist",
    "cristo", "crist", "cristu", "cristoddio",
    "santo", "santa", "sacramento", "eucaristia", "papa",
}

# Fuori di proposito "santo", "buono", "mio" ("dio mio" e' un'esclamazione) e
# "crocifisso", "serpente", "scannato" (scattavano su citazioni religiose).
PROFANE = {
    "cane", "can", "cana", "boia", "porco", "porca", "porcu",
    "ladro", "ladra", "merda", "merdoso", "puttana", "puttano", "troia",
    "bastardo", "bastarda", "maiale", "maiala", "stronzo", "stronza",
    "bestia", "cagna", "schifoso", "infame", "impestato", "cornuto",
    "sporco", "sporca", "fetente", "zoccola", "mignotta",
    # imprecazioni: bestemmie solo accanto al lemma religioso
    "mannaggia", "mannagg", "mannaja", "mannaia",
    "maledetto", "maledetta", "stramaledetto", "maledizione",
    "vaffanculo", "vaffangulo", "fanculo",
}

# A 1 sfuggirebbe "dio porco cane", oltre 2 si legano frasi diverse.
MAX_DISTANCE = 2

# Forme attaccate ("porcodio"): lemmi interi, un prefisso corto prendeva "infamare".
GLUED_MIN = 6
GLUED_MIN_LEMMA = 3


def _glued(token: str) -> bool:
    if len(token) < GLUED_MIN:
        return False
    for heads, tails in ((RELIGIOUS, PROFANE), (PROFANE, RELIGIOUS)):
        for head in heads:
            if len(head) < GLUED_MIN_LEMMA or not token.startswith(head):
                continue
            rest = token[len(head):]
            if any(len(tail) >= GLUED_MIN_LEMMA and rest.startswith(tail) for tail in tails):
                return True
    return False


def find(text: str) -> str | None:
    """Il frammento che contiene la bestemmia (per mostrare il motivo), o None."""
    tokens = normalize(text).split()
    for token in tokens:
        if _glued(token):
            return token

    religious = [index for index, token in enumerate(tokens) if token in RELIGIOUS]
    profane = [index for index, token in enumerate(tokens) if token in PROFANE]
    for first in religious:
        for second in profane:
            if 0 < abs(first - second) <= MAX_DISTANCE:
                start, end = min(first, second), max(first, second)
                return " ".join(tokens[start:end + 1])
    return None
