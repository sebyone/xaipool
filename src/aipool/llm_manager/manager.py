"""Manager vLLM per una istanza MIG: un solo modello vLLM residente alla volta.

Politica di scheduling:
  1. serve le code del modello corrente;
  2. se il modello corrente non ha lavoro e un altro modello e' in coda -> switch;
  3. se un altro modello aspetta piu' di max_wait_s, smette di dispatchare, drena l'inflight e fa switch;
  4. di default il modello resta caricato anche se inattivo (risposta immediata alla richiesta successiva);
     solo se il modello ha idle_timeout_s, dopo quel tempo senza lavoro vLLM viene fermato.
"""
import asyncio
import json
import logging
import time

import httpx

from aipool.common.config import Config
from aipool.common.redis_client import get_async
from aipool.common.tasks import TASK_TTL_S, inflight_key, state_key, task_key
from aipool.common.vram import nvml_mem_gb, wait_until_free_gb
from aipool.llm_manager.vllm_process import VllmProcess

log = logging.getLogger(__name__)


class LlmManager:
    def __init__(self, cfg: Config, instance: str):
        self.instance = instance
        self.inst = cfg.instances[instance]
        self.models = cfg.models_for(instance, "vllm")
        if not self.models:
            raise SystemExit(f"nessun modello vllm per l'istanza '{instance}'")
        self.owner = f"{instance}:vllm"
        self.r = get_async()
        self.http = httpx.AsyncClient(timeout=None)
        self.current: str | None = None
        self.proc: VllmProcess | None = None
        self.inflight = 0
        self.last_activity = time.monotonic()

    # ------------------------------------------------------------ helpers
    async def _head_age(self, model: str) -> float | None:
        task_id = await self.r.lindex(self.models[model].queue, 0)
        if task_id is None:
            return None
        ts = await self.r.hget(task_key(task_id), "created_at")
        return time.time() - float(ts) if ts else 0.0

    async def _fail(self, task_id: str, error: str):
        await self.r.hset(task_key(task_id), mapping={"status": "failed", "error": error})
        await self.r.srem(inflight_key(self.owner), task_id)

    async def _heartbeat(self):
        key = state_key(self.owner)
        mem = nvml_mem_gb()
        await self.r.hset(key, mapping={"loaded": self.current or "", "inflight": self.inflight,
                                        "free_gb": f"{mem[0]:.2f}" if mem else "", "ts": time.time()})
        await self.r.expire(key, 15)

    async def requeue_inflight(self):
        """Dopo un crash: i task rimasti 'running' tornano in testa alla loro coda."""
        for task_id in await self.r.smembers(inflight_key(self.owner)):
            queue = await self.r.hget(task_key(task_id), "queue")
            if queue:
                await self.r.hset(task_key(task_id), "status", "queued")
                await self.r.lpush(queue, task_id)
            await self.r.srem(inflight_key(self.owner), task_id)
            log.warning("task %s rimesso in coda dopo restart", task_id)

    # ------------------------------------------------------------ switch
    async def _stop(self):
        if self.proc:
            log.info("stop vLLM (%s)", self.current)
            await self.proc.stop()
        self.proc, self.current = None, None

    async def _switch_to(self, model: str):
        await self._stop()
        mc = self.models[model]
        util = mc.vllm.gpu_memory_utilization or self.inst.vllm_gpu_memory_utilization
        mem = nvml_mem_gb()
        if mem:  # attende che la VRAM del modello precedente sia davvero tornata libera
            await asyncio.to_thread(wait_until_free_gb, util * mem[1], 60)
        proc = VllmProcess(mc, self.inst)
        try:
            await proc.start()
        except Exception as e:  # noqa: BLE001
            log.exception("avvio di %s fallito", model)
            await proc.stop()
            while (tid := await self.r.lpop(mc.queue)) is not None:  # evita loop infinito di restart
                await self._fail(tid, f"avvio vLLM fallito: {e}")
            return
        self.proc, self.current = proc, model
        self.last_activity = time.monotonic()

    # ------------------------------------------------------------ dispatch
    async def _handle(self, task_id: str, model: str):
        key = task_key(task_id)
        t0 = time.monotonic()
        try:
            t = await self.r.hgetall(key)
            if not t:
                return
            await self.r.hset(key, mapping={"status": "running", "started_at": time.time()})
            log.info("task %s %s: avviato", task_id, model)
            payload = json.loads(t["payload"])
            payload.update(model=model, stream=False)
            resp = await self.http.post(f"{self.proc.base_url}/v1/chat/completions", json=payload)
            if resp.status_code == 200:
                log.info("task %s %s: done in %.1fs", task_id, model, time.monotonic() - t0)
                await self.r.hset(key, mapping={"status": "done", "result": resp.text, "finished_at": time.time()})
                await self.r.srem(inflight_key(self.owner), task_id)
            else:
                log.error("task %s %s: vLLM ha risposto %s: %s", task_id, model, resp.status_code, resp.text[:300])
                await self._fail(task_id, f"vLLM {resp.status_code}: {resp.text[:500]}")
            await self.r.expire(key, TASK_TTL_S)
        except Exception as e:  # noqa: BLE001
            log.exception("task %s fallito", task_id)
            await self._fail(task_id, repr(e))
        finally:
            self.inflight -= 1
            self.last_activity = time.monotonic()

    async def _dispatch(self, model: str):
        mc = self.models[model]
        while self.inflight < mc.vllm.max_concurrency:
            task_id = await self.r.lpop(mc.queue)
            if task_id is None:
                return
            await self.r.sadd(inflight_key(self.owner), task_id)
            self.inflight += 1
            asyncio.create_task(self._handle(task_id, model))

    # ------------------------------------------------------------ main loop
    async def run(self):
        await self.requeue_inflight()
        last_hb = 0.0
        while True:
            if time.monotonic() - last_hb > 5:
                await self._heartbeat()
                last_hb = time.monotonic()
            ages = {m: a for m in self.models if (a := await self._head_age(m)) is not None}

            if self.current is not None and self.proc and not self.proc.alive:
                log.error("vLLM e' morto, reset")
                await self._stop()

            if self.current is None:
                if ages:
                    await self._switch_to(max(ages, key=ages.get))
                else:
                    await asyncio.sleep(0.2)
                continue

            others = {m: a for m, a in ages.items() if m != self.current}
            starving = any(a > self.models[m].max_wait_s for m, a in others.items())
            if self.current in ages and not starving:
                await self._dispatch(self.current)
            if self.inflight == 0 and others and (self.current not in ages or starving):
                await self._switch_to(max(others, key=others.get))
                continue
            idle_for = time.monotonic() - self.last_activity
            idle_timeout = self.models[self.current].idle_timeout_s
            if self.inflight == 0 and not ages and idle_timeout and idle_for > idle_timeout:
                log.info("idle timeout: scarico %s", self.current)
                await self._stop()
            await asyncio.sleep(0.05)
