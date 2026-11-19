import logging
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

REJECT_LABEL = "bad"           # il dataset ha "ok" e "bad"

from aipool.moderation import normalizza
from aipool.moderation.normalizza import normalize  # noqa: F401  (ri-esportata)

SENTENCE = re.compile(r"[.!?;:\n]+")

# Finestre di 6 parole con passo 3: a 8 l'insulto annegato passa ("sei uno
# stronzo ma comunque..." 0.53 contro 0.89), piu' strette alzano i falsi positivi.
WINDOW_WORDS, WINDOW_STRIDE, MIN_SEGMENT_WORDS = 6, 3, 3

def segments(text: str) -> list[str]:
    """Il testo intero, le frasi e le finestre delle frasi lunghe.

    Contro la diluizione: "sei uno stronzo" da solo prende 0.994, seguito da
    due righe di complimenti 0.199."""
    found = [text]
    for sentence in SENTENCE.split(text):
        words = sentence.split()
        if len(words) < MIN_SEGMENT_WORDS:
            continue
        if len(words) <= WINDOW_WORDS:
            found.append(sentence.strip())
        else:
            for start in range(0, len(words) - WINDOW_WORDS + 1, WINDOW_STRIDE):
                found.append(" ".join(words[start:start + WINDOW_WORDS]))
    return list(dict.fromkeys(part for part in found if part.strip()))


def build_model() -> object:
    """Word e char n-gram in parallelo: i char reggono le storpiature mai viste."""
    return make_pipeline(
        FeatureUnion([
            ("word", TfidfVectorizer(
                preprocessor=normalize,
                ngram_range=(1, 2),
                min_df=2,                # gli hapax sono rumore, non segnale
                max_features=300_000,
                sublinear_tf=True,       # smorza le ripetizioni negli spam
            )),
            ("char", TfidfVectorizer(
                preprocessor=normalize,
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=300_000,
                sublinear_tf=True,
            )),
        ]),
        MultinomialNB())


def _alias_modulo_aiasm():
    """Il joblib addestrato in aiasm referenzia `naive_bayes.normalize` (il preprocessore dei TF-IDF): qui la
    funzione sta in `normalizza`. Si registra il vecchio nome perche' il pickle si risolva senza riaddestrare."""
    sys.modules.setdefault("naive_bayes", normalizza)


class NaiveBayes:

    def __init__(self, stored_model_path=None):
        if stored_model_path:
            _alias_modulo_aiasm()
        self.model = joblib.load(stored_model_path) if stored_model_path else None
        if self.model is None:
            self.model = build_model()

    def save_model(self, path):
        if self.model is None:
            raise ValueError("Model is not trained yet. Cannot save an untrained model.")
        # data/ non e' versionata: al primo avvio non esiste
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def train(self, dataset_path, text_column="text", label_column="label"):
        """Addestra su un CSV con le colonne del testo e dell'etichetta."""
        if dataset_path is None:
            raise ValueError("Dataset path is None. Cannot train the model without a dataset.")

        data = pd.read_csv(dataset_path)
        if text_column not in data.columns or label_column not in data.columns:
            raise ValueError(
                f"Dataset {dataset_path} must have '{text_column}' and '{label_column}' columns, "
                f"found {list(data.columns)}"
            )

        self.model.fit(data[text_column].astype(str), data[label_column])
        logger.info(f"Naive Bayes trained on {len(data)} rows, classes: {list(self.model.classes_)}")

    def is_trained(self) -> bool:
        try:
            check_is_fitted(self.model[-1])
            return True
        except NotFittedError:
            return False

    def copy(self):
        """Un'altra istanza con gli stessi pesi: sklearn predice in sola lettura."""
        clone = NaiveBayes.__new__(NaiveBayes)
        clone.model = self.model
        return clone

    def classify(self, text: str) -> tuple[float, str]:
        """(punteggio, segmento peggiore): il massimo fra testo intero e segmenti."""
        classes = list(self.model.classes_)
        if REJECT_LABEL not in classes:
            return 0.0, text

        column = classes.index(REJECT_LABEL)
        parts = segments(text)
        scores = self.model.predict_proba(parts)[:, column]
        worst = int(scores.argmax())
        return float(scores[worst]), parts[worst]
