"""Vision worker: una istanza MIG, N modelli torch, una coda per modello, micro-batching.

Ciclo:
  1. sceglie la coda da servire (preferisce il modello gia' residente, con tetto di batch consecutivi
     per non affamare gli altri);
  2. pool.acquire(modello): carica (eventualmente evictando un altro) mentre gli item si accumulano in coda;
  3. micro-batcher: fino a N item entro max_wait_ms;
  4. forward come unico batch; su OOM svuota la cache, evicta gli altri e dimezza il batch.
"""
import json
import logging
import signal
import sys
import time

import torch

from aipool.common.config import Config
from aipool.common.redis_client import get_sync
from aipool.common.tasks import TASK_TTL_S, blob_key, inflight_key, state_key, task_key
from aipool.common.vram import GB, VramLeak, cuda_stats, free_cuda_memory
from aipool.vision_worker.micro_batcher import collect_batch
from aipool.vision_worker.model_pool import ModelPool

log = logging.getLogger(__name__)

MAX_CONSECUTIVE_BATCHES = 20  # oltre, se un altro modello ha lavoro, gli si lascia il turno
EXIT_RESTART = 75             # codice di uscita: docker `restart: unless-stopped` riavvia il processo


class VisionWorker:
    def __init__(self, cfg: Config, instance: str):
        self.instance = instance
        self.models = cfg.models_for(instance, "torch")
        if not self.models:
            raise SystemExit(f"nessun modello torch per l'istanza '{instance}'")
        self.owner = f"{instance}:torch"
        self.pool = ModelPool(self.models, cfg.instances[instance].torch_cap_gb)
        self.r, self.rb = get_sync(), get_sync(binary=True)
        self.streak, self.last = 0, None
        self.stop = False
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))

    # ------------------------------------------------------------ crash recovery
    def requeue_inflight(self):
        for tid in self.r.smembers(inflight_key(self.owner)):
            queue = self.r.hget(task_key(tid), "queue")
            if queue:
                self.r.hset(task_key(tid), "status", "queued")
                self.r.lpush(queue, tid)
                log.warning("task %s rimesso in coda dopo restart", tid)
            self.r.srem(inflight_key(self.owner), tid)

    def heartbeat(self):
        key = state_key(self.owner)
        self.r.hset(key, mapping={"loaded": ",".join(self.pool.loaded), **{k: f"{v:.2f}" for k, v in cuda_stats().items()},
                                  "ts": time.time()})
        self.r.expire(key, 15)

    # ------------------------------------------------------------ scheduling
    def next_model(self) -> str | None:
        lens = {n: self.r.llen(m.queue) for n, m in self.models.items()}
        ready = [n for n, ln in lens.items() if ln > 0]
        if not ready:
            return None
        resident = [n for n in ready if n in self.pool.loaded]
        others = [n for n in ready if n != self.last]
        if resident and not (self.streak >= MAX_CONSECUTIVE_BATCHES and others):
            return self.last if self.last in resident else resident[0]
        return max(others or ready, key=lambda n: lens[n])

    # ------------------------------------------------------------ inference
    def _infer(self, name: str, items: list[bytes]) -> list[dict]:
        model = self.pool.acquire(name)
        oom = False
        try:
            return model.infer_batch(items)
        except torch.cuda.OutOfMemoryError:
            oom = True  # gestito fuori dall'except: il traceback terrebbe vivi i tensori del forward
        log.warning("OOM su batch di %d per %s: pulizia e retry", len(items), name)
        self.pool.evict_others(name)
        free_cuda_memory()
        if len(items) == 1:
            raise torch.cuda.OutOfMemoryError(f"OOM anche con batch=1 per {name}")
        mid = len(items) // 2
        return self._infer(name, items[:mid]) + self._infer(name, items[mid:])

    def process(self, name: str):
        mc = self.models[name]
        self.pool.acquire(name)  # il load avviene prima del prelievo: intanto la coda si riempie
        ids = collect_batch(self.r, mc.queue, mc.batch.max_size, mc.batch.max_wait_ms)
        if not ids:
            return
        self.r.sadd(inflight_key(self.owner), *ids)
        pipe = self.r.pipeline()
        for tid in ids:
            pipe.hset(task_key(tid), mapping={"status": "running", "started_at": time.time()})
        pipe.execute()

        blobs = [self.rb.get(blob_key(tid)) for tid in ids]
        valid = [(tid, b) for tid, b in zip(ids, blobs) if b is not None]
        for tid, b in zip(ids, blobs):
            if b is None:
                self._finish(tid, error="input scaduto")
        if valid:
            t0 = time.monotonic()
            try:
                results = self._infer(name, [b for _, b in valid])
                for (tid, _), res in zip(valid, results):
                    self._finish(tid, result=res)
                log.info("%s: batch=%d in %.0f ms tasks=%s", name, len(valid), (time.monotonic() - t0) * 1000,
                         ",".join(t for t, _ in valid))
            except (VramLeak, SystemExit):
                self.r.srem(inflight_key(self.owner), *[t for t, _ in valid])  # resta in coda per il restart
                for tid, _ in valid:
                    self.r.hset(task_key(tid), "status", "queued")
                    self.r.lpush(mc.queue, tid)
                raise
            except Exception as e:  # noqa: BLE001
                log.exception("%s: batch fallito tasks=%s", name, ",".join(t for t, _ in valid))
                for tid, _ in valid:
                    self._finish(tid, error=repr(e))
        self.streak = self.streak + 1 if name == self.last else 1
        self.last = name

    def _finish(self, tid: str, result: dict | None = None, error: str | None = None):
        fields = {"status": "done", "result": json.dumps(result)} if error is None else {"status": "failed", "error": error}
        fields["finished_at"] = time.time()
        self.r.hset(task_key(tid), mapping=fields)
        self.r.expire(task_key(tid), TASK_TTL_S)
        self.r.delete(blob_key(tid))
        self.r.srem(inflight_key(self.owner), tid)

    # ------------------------------------------------------------ main loop
    def run(self):
        self.requeue_inflight()
        last_hb = 0.0
        while not self.stop:
            try:
                name = self.next_model()
                if name is None:
                    self.pool.unload_idle()
                    time.sleep(0.01)
                else:
                    self.process(name)
                if time.monotonic() - last_hb > 5:
                    self.heartbeat()
                    last_hb = time.monotonic()
            except VramLeak as e:
                log.error("%s -> riavvio del worker per recuperare la VRAM", e)
                sys.exit(EXIT_RESTART)
        self.pool.unload_all()
