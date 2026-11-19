"""
Classificatore di tossicita' multilingue (XLM-R), secondo parere sul testo.

Sbaglia cose diverse dal Naive Bayes: prende dialetto e parafrasi, ma non regge
il leetspeak e si perde le bestemmie ("Mustang rossa dio cane": NB 0.796,
XLM-R 0.004). In cascata, sull'eval di 11.930 righe, il recall sale da 0.771 a
0.867 (it) e da 0.876 a 0.941 (en), con 4 punti di precision in meno.
"""

import logging

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "textdetox/xlmr-large-toxicity-classifier"
TOXIC_LABEL = "toxic"
MAX_TOKENS = 128


class ToxicityClassifier:

    def __init__(self, model_name: str = DEFAULT_MODEL, max_tokens: int = MAX_TOKENS):
        self.model_name = model_name
        self.max_tokens = max_tokens

        logger.info(f"Loading toxicity classifier {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()

        labels = {name.lower(): index for index, name in self.model.config.id2label.items()}
        self.toxic_index = labels.get(TOXIC_LABEL, len(labels) - 1)

    def copy(self):
        """Un'altra istanza con gli stessi pesi (2.2 GB): il forward e' in sola lettura."""
        clone = ToxicityClassifier.__new__(ToxicityClassifier)
        clone.model_name = self.model_name
        clone.max_tokens = self.max_tokens
        clone.tokenizer = self.tokenizer
        clone.model = self.model
        clone.toxic_index = self.toxic_index
        return clone

    @torch.inference_mode()
    def score(self, text: str) -> float:
        """Probabilita' che il testo sia tossico, fra 0 e 1."""
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=self.max_tokens)
        probabilities = torch.softmax(self.model(**inputs).logits, dim=-1)[0]
        return float(probabilities[self.toxic_index])
