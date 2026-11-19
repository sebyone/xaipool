"""Worker per i modelli esterni (engine: external).

Stesse code, stesso formato dei task e stesso recupero dopo crash dei worker locali: cambia solo chi esegue la
richiesta. Non usa la GPU, quindi non ha un'istanza MIG ne' cambi di modello: ogni modello ha un suo limite di
richieste in parallelo (external.max_concurrency).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

from aipool.common.config import Config
from aipool.common.redis_client import get_async
from aipool.common.tasks import TASK_TTL_S, inflight_key, state_key, task_key
from aipool.external.providers import ProviderError, build_provider

log = logging.getLogger(__name__)
OWNER = "external:api"


class ExternalWorker:
    def __init__(self, cfg: Config):
        self.models = {n: m for n, m in cfg.models.items() if m.engine == "external"}
        self.r = get_async()
        self.providers: dict = {}
        self.inflight = {n: 0 for n in self.models}

    async def _provider(self, name: str):
        if name not in self.providers:
            self.providers[name] = build_provider(self.models[name].external)
        return self.providers[name]

    async def _finish(self, task_id: str, *, result: dict | None = None, error: str | None = None):
        key = task_key(task_id)
        fields = {"status": "done", "result": json.dumps(result)} if error is None else {"status": "failed", "error": error}
        fields["finished_at"] = time.time()
        await self.r.hset(key, mapping=fields)
        await self.r.expire(key, TASK_TTL_S)
        await self.r.srem(inflight_key(OWNER), task_id)

    async def _handle(self, task_id: str, name: str):
        t0 = time.monotonic()
        try:
            t = await self.r.hgetall(task_key(task_id))
            if not t:
                return
            await self.r.hset(task_key(task_id), mapping={"status": "running", "started_at": time.time()})
            result = await (await self._provider(name)).chat(json.loads(t["payload"]))
            await self._finish(task_id, result=result)
            log.info("task %s %s: done in %.1fs", task_id, name, time.monotonic() - t0)
        except ProviderError as e:
            log.error("task %s %s: %s", task_id, name, e)
            await self._finish(task_id, error=str(e))
        except Exception as e:  # noqa: BLE001
            log.exception("task %s %s fallito", task_id, name)
            await self._finish(task_id, error=repr(e))
        finally:
            self.inflight[name] -= 1

    async def requeue_inflight(self):
        for task_id in await self.r.smembers(inflight_key(OWNER)):
            queue = await self.r.hget(task_key(task_id), "queue")
            if queue:
                await self.r.hset(task_key(task_id), "status", "queued")
                await self.r.lpush(queue, task_id)
            await self.r.srem(inflight_key(OWNER), task_id)

    async def _heartbeat(self):
        await self.r.hset(state_key(OWNER), mapping={"loaded": ",".join(self.models),
                                                     "inflight": sum(self.inflight.values()), "ts": time.time()})
        await self.r.expire(state_key(OWNER), 15)

    async def run(self):
        if not self.models:
            log.info("nessun modello external configurato: in attesa")
            await asyncio.Event().wait()
        await self.requeue_inflight()
        last_hb = 0.0
        while True:
            if time.monotonic() - last_hb > 5:
                await self._heartbeat()
                last_hb = time.monotonic()
            dispatched = False
            for name, m in self.models.items():
                while self.inflight[name] < m.external.max_concurrency:
                    task_id = await self.r.lpop(m.queue)
                    if task_id is None:
                        break
                    await self.r.sadd(inflight_key(OWNER), task_id)
                    self.inflight[name] += 1
                    asyncio.create_task(self._handle(task_id, name))
                    dispatched = True
            if not dispatched:
                await asyncio.sleep(0.05)
