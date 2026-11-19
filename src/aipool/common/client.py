"""Client interno del pool: un servizio del pool (es. la moderazione) chiama gli altri modelli
mettendo i task nelle stesse code Redis del gateway, senza passare da HTTP.

    pc = PoolClient(cfg)
    testo = pc.testo("qwen", [{"role": "user", "content": "..."}], timeout=60, temperature=0)

Rispetta la stessa backpressure del gateway (`max_queue_len`) e gli stessi TTL dei task.
"""
from __future__ import annotations

import json
import time
import uuid

from aipool.common.config import Config
from aipool.common.redis_client import get_sync
from aipool.common.tasks import TASK_TTL_S, task_key


class PoolError(RuntimeError):
    """Il pool non ha risposto: modello sconosciuto, coda piena, task fallito o scaduto.

    E' un problema della piattaforma, non del contenuto in esame."""


class PoolClient:
    def __init__(self, cfg: Config, r=None, poll_s: float = 0.1):
        self.cfg = cfg
        self.r = r or get_sync()
        self.poll_s = poll_s

    def chat(self, model: str, body: dict, timeout: float = 60.0) -> dict:
        """Chat completion bloccante verso un modello vllm/external: la risposta completa."""
        m = self.cfg.models.get(model)
        if m is None or m.engine not in ("vllm", "external"):
            raise PoolError(f"modello '{model}' non disponibile per /llm")
        if self.r.llen(m.queue) >= self.cfg.gateway.max_queue_len:
            raise PoolError(f"coda di {model} piena")
        task_id = uuid.uuid4().hex
        pipe = self.r.pipeline()
        pipe.hset(task_key(task_id), mapping={
            "status": "queued", "model": model, "instance": m.instance or "external",
            "queue": m.queue, "created_at": time.time(), "payload": json.dumps(body)})
        pipe.expire(task_key(task_id), TASK_TTL_S)
        pipe.execute()
        self.r.rpush(m.queue, task_id)
        return self._wait(task_id, model, time.monotonic() + timeout)

    def _wait(self, task_id: str, model: str, deadline: float) -> dict:
        while time.monotonic() < deadline:
            t = self.r.hgetall(task_key(task_id))
            if not t:
                raise PoolError(f"task {task_id} ({model}) scaduto")
            if t["status"] == "done":
                return json.loads(t["result"])
            if t["status"] == "failed":
                raise PoolError(f"task {task_id} ({model}) fallito: {t.get('error')}")
            time.sleep(self.poll_s)
        raise PoolError(f"task {task_id} ({model}): nessun risultato entro il tempo massimo")

    def testo(self, model: str, messaggi: list, timeout: float | None = None, **parametri) -> str:
        """Solo il testo della prima scelta ("" se il modello non ha risposto)."""
        parametri.pop("stream", None)
        risposta = self.chat(model, {"messages": messaggi, **parametri}, timeout or 60.0)
        scelte = risposta.get("choices") or []
        return (scelte[0].get("message", {}).get("content") or "") if scelte else ""
