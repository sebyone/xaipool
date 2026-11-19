"""Giudizio di inopportunita' via LLM del pool (fallback quando il pool non ha /moderate). Riusa prompt e schema del
modulo di moderazione del pool, cosi' la console e la cascata giudicano con le stesse regole."""
from __future__ import annotations

import base64

from aipool.moderation.giudizio import ISTRUZIONI_IMMAGINE, ISTRUZIONI_TESTO, SCHEMA, _analizza
from xconsole.pool import PoolHttp


async def _chiedi(pool: PoolHttp, modello: str, messaggi: list) -> dict:
    t = await pool.testo(modello, messaggi, temperature=0, max_tokens=120,
                         response_format={"type": "json_schema", "json_schema": {"name": "giudizio", "schema": SCHEMA}})
    return _analizza(t)


async def giudica_testo(pool: PoolHttp, modello: str, testo: str) -> dict:
    return await _chiedi(pool, modello, [{"role": "system", "content": ISTRUZIONI_TESTO},
                                         {"role": "user", "content": "Testo:\n" + testo[:4000]}])


async def giudica_immagine(pool: PoolHttp, modello: str, png: bytes) -> dict:
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return await _chiedi(pool, modello, [{"role": "system", "content": ISTRUZIONI_IMMAGINE}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Giudica questa immagine."}]}])
