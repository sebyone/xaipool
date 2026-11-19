"""OCR del testo leggibile in una foto (numeri di telefono, nomi su citofoni, insegne), via un modello OCR del
pool (default `glm_ocr`). Il testo letto passa poi dalle stesse regole del testo scritto dall'utente."""
from __future__ import annotations

import base64

PROMPT = "Text Recognition:"   # il compito di GLM-OCR (vedi docs/INTEGRATION.md)


class Ocr:
    def __init__(self, pool, modello: str = "glm_ocr", timeout: float = 60.0, max_tokens: int = 512):
        self.pool = pool            # common.client.PoolClient, o un finto nei test
        self.modello = modello
        self.timeout = timeout
        self.max_tokens = max_tokens

    def leggi(self, jpeg: bytes) -> str:
        """Il testo letto nell'immagine ("" se non c'e'). Gli errori del pool risalgono (PoolError)."""
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        return self.pool.testo(
            self.modello,
            [{"role": "user", "content": [{"type": "text", "text": PROMPT},
                                          {"type": "image_url", "image_url": {"url": url}}]}],
            timeout=self.timeout, temperature=0, max_tokens=self.max_tokens).strip()
