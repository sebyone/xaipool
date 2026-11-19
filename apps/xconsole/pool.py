"""Client HTTP del pool (gateway): sottomette un task, ne attende il risultato. Il pool e' un servizio come un altro:
la console non conosce Redis ne' le code, solo POST /llm/{modello}, /classify, /moderate e GET /tasks/{id}."""
from __future__ import annotations

import asyncio
import json
import time

import httpx


class PoolError(RuntimeError):
    """Il pool non ha risposto: coda piena, task fallito o scaduto, servizio giu'."""


class PoolHttp:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout          # un cambio di modello sul pool puo' durare oltre un minuto
        self.http = httpx.AsyncClient(timeout=30.0)

    async def _json(self, metodo: str, percorso: str, **kw) -> dict:
        try:
            r = await self.http.request(metodo, self.base + percorso, **kw)
        except httpx.HTTPError as e:
            raise PoolError(f"pool non raggiungibile ({self.base}): {e}") from e
        if r.status_code >= 400:
            raise PoolError(f"{metodo} {percorso} -> HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    async def capacita(self) -> dict:
        """Cosa offre il pool: modelli (dalle code), quelli gia' caricati, endpoint opzionali."""
        stato, api = await asyncio.gather(self._json("GET", "/status"), self._json("GET", "/openapi.json"))
        caricati = set()
        for w in stato.get("workers", {}).values():
            caricati.update(x for x in str(w.get("loaded", "")).split(",") if x)
        percorsi = set(api.get("paths", {}))
        return {"pool": self.base, "versione": stato.get("version"),
                "modelli": sorted(k.removeprefix("queue_") for k in stato.get("queues", {})),
                "caricati": sorted(caricati),
                "classify": "/classify" in percorsi, "moderate": "/moderate" in percorsi}

    async def attendi(self, task_id: str, timeout: float | None = None) -> dict:
        scadenza = time.monotonic() + (timeout or self.timeout)
        pausa = 0.25
        while time.monotonic() < scadenza:
            t = await self._json("GET", f"/tasks/{task_id}")
            if t["status"] == "done":
                return t["result"]
            if t["status"] == "failed":
                raise PoolError(f"task {task_id} ({t.get('model')}) fallito: {t.get('error')}")
            await asyncio.sleep(pausa)
            pausa = min(pausa * 1.4, 1.5)
        raise PoolError(f"task {task_id}: nessun risultato entro {timeout or self.timeout:.0f} s")

    async def invia(self, percorso: str, timeout: float | None = None, **kw) -> dict:
        """POST + attesa: percorso '/llm/qwen' con json=..., '/moderate' con data/files=..."""
        t = await self._json("POST", percorso, **kw)
        return await self.attendi(t["task_id"], timeout)

    async def chat(self, modello: str, messaggi: list, timeout: float | None = None, **parametri) -> dict:
        return await self.invia(f"/llm/{modello}", timeout, json={"messages": messaggi, **parametri})

    async def testo(self, modello: str, messaggi: list, timeout: float | None = None, **parametri) -> str:
        r = await self.chat(modello, messaggi, timeout, **parametri)
        scelte = r.get("choices") or []
        return (scelte[0].get("message", {}).get("content") or "") if scelte else ""

    async def json_schema(self, modello: str, messaggi: list, nome: str, schema: dict, timeout: float | None = None,
                          **parametri) -> dict:
        """Risposta vincolata a uno schema: sempre JSON valido (salvo troncamento per max_tokens)."""
        t = await self.testo(modello, messaggi, timeout, temperature=0,
                             response_format={"type": "json_schema", "json_schema": {"name": nome, "schema": schema}},
                             **parametri)
        try:
            return json.loads(t)
        except ValueError as e:
            raise PoolError(f"risposta non JSON da {modello}: {t[:200]!r}") from e

    async def chiudi(self):
        await self.http.aclose()
