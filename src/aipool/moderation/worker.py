"""Worker di moderazione: consuma `queue_<modello>` (engine `moderation`) e scrive il verdetto nel task.

Il payload porta `text`, `options` e `n_images`; le immagini stanno in `blob:<task>:<n>`. Il lavoro e' I/O verso
il pool (giudizio, OCR) piu' inferenza locale (NB, XLM-R, YOLO): piu' thread consumano la stessa coda, gli stadi
con un'unica istanza si serializzano da soli (vedi `Moderazione._lock`).
"""
from __future__ import annotations

import json
import logging
import signal
import threading
import time

from aipool.common.client import PoolClient
from aipool.common.config import Config, ModelCfg
from aipool.common.redis_client import get_sync
from aipool.common.tasks import TASK_TTL_S, blob_n_key, inflight_key, state_key, task_key

log = logging.getLogger(__name__)


def costruisci(mc: ModelCfg, cfg: Config, pool_client=None):
    """La cascata con gli stadi disponibili. Cio' che manca (file, pacchetto) resta None: se e' in
    `required` la richiesta da' `riprova`, altrimenti lo stadio e' saltato e lo dice il risultato."""
    from aipool.moderation.giudizio import Giudice
    from aipool.moderation.ocr import Ocr
    from aipool.moderation.pipeline import Moderazione

    o = mc.options
    base = mc.path
    nb = tox = yolo = None

    nb_path = f"{base}/{o.get('nb_file', 'nb_model.joblib')}"
    try:
        from aipool.moderation.testo_nb import NaiveBayes
        nb = NaiveBayes(nb_path)
        log.info("Naive Bayes caricato da %s", nb_path)
    except Exception as e:  # noqa: BLE001
        log.warning("Naive Bayes non caricato (%s): %s", nb_path, e)
    try:
        from aipool.moderation.testo_tox import ToxicityClassifier
        tox = ToxicityClassifier(o.get("tox_model", "textdetox/xlmr-large-toxicity-classifier"))
        import torch
        if torch.cuda.is_available():
            tox.model.to("cuda")
    except Exception as e:  # noqa: BLE001
        log.warning("XLM-R non caricato: %s", e)
    try:
        from aipool.moderation.visione import YoloCV
        yolo = YoloCV(f"{base}/{o.get('yolo_file', 'yolo11n.pt')}", detect_nudity=bool(o.get("nudenet", True)))
    except Exception as e:  # noqa: BLE001
        log.warning("YOLO/NudeNet non caricati: %s", e)

    pc = pool_client or PoolClient(cfg)
    giudice = Giudice(pc, o.get("judge_model", "qwen"), timeout=float(o.get("judge_timeout_s", 60)))
    ocr = Ocr(pc, o.get("ocr_model", "glm_ocr"), timeout=float(o.get("ocr_timeout_s", 60)))
    return Moderazione(nb=nb, tox=tox, yolo=yolo, giudice=giudice, ocr=ocr, opzioni=o,
                       obbligatori=o.get("required", ["nb", "tox", "yolo"]))


class ModerationWorker:
    def __init__(self, cfg: Config, instance: str, moderazione=None):
        self.cfg, self.instance = cfg, instance
        mods = cfg.models_for(instance, "moderation")
        if len(mods) != 1:
            raise SystemExit(f"l'istanza '{instance}' deve avere esattamente un modello moderation (trovati {len(mods)})")
        self.name, self.mc = next(iter(mods.items()))
        self.owner = f"{instance}:moderation"
        self.r, self.rb = get_sync(), get_sync(binary=True)
        self.mod = moderazione or costruisci(self.mc, cfg)
        self.threads = int(self.mc.options.get("threads", 2))
        self.stop = threading.Event()
        self.done = 0
        signal.signal(signal.SIGTERM, lambda *_: self.stop.set())

    def requeue_inflight(self):
        for tid in self.r.smembers(inflight_key(self.owner)):
            if self.r.exists(task_key(tid)):
                self.r.hset(task_key(tid), "status", "queued")
                self.r.lpush(self.mc.queue, tid)
                log.warning("task %s rimesso in coda dopo restart", tid)
            self.r.srem(inflight_key(self.owner), tid)

    def heartbeat(self):
        key = state_key(self.owner)
        self.r.hset(key, mapping={"loaded": self.name, "threads": self.threads, "done": self.done,
                                  "problemi": ";".join(self.mod.problemi()), "ts": time.time()})
        self.r.expire(key, 15)

    def _finish(self, tid: str, result: dict | None = None, error: str | None = None):
        f = {"status": "done", "result": json.dumps(result)} if error is None else {"status": "failed", "error": error}
        f["finished_at"] = time.time()
        pipe = self.r.pipeline()
        pipe.hset(task_key(tid), mapping=f)
        pipe.expire(task_key(tid), TASK_TTL_S)
        pipe.srem(inflight_key(self.owner), tid)
        pipe.execute()

    def process(self, tid: str):
        payload = self.r.hget(task_key(tid), "payload")
        if payload is None:
            return  # scaduto
        self.r.sadd(inflight_key(self.owner), tid)
        self.r.hset(task_key(tid), mapping={"status": "running", "started_at": time.time()})
        try:
            p = json.loads(payload)
            blobs = [self.rb.get(blob_n_key(tid, n)) for n in range(int(p.get("n_images", 0)))]
            if any(b is None for b in blobs):
                return self._finish(tid, error="input scaduto")
            t0 = time.monotonic()
            result = self.mod.modera(p.get("text"), blobs, p.get("options") or {})
            for n in range(len(blobs)):
                self.rb.delete(blob_n_key(tid, n))
            self._finish(tid, result=result)
            self.done += 1
            log.info("moderazione %s: %s in %.0f ms (testo=%s, immagini=%d)", tid, result["verdetto"],
                     (time.monotonic() - t0) * 1000, bool(p.get("text")), len(blobs))
        except Exception as e:  # noqa: BLE001
            log.exception("moderazione %s fallita", tid)
            self._finish(tid, error=repr(e))

    def _loop(self):
        while not self.stop.is_set():
            tid = self.r.lpop(self.mc.queue)
            if tid is None:
                time.sleep(0.05)
            else:
                self.process(tid)

    def run(self):
        self.requeue_inflight()
        pool = [threading.Thread(target=self._loop, daemon=True, name=f"mod-{i}") for i in range(self.threads)]
        for t in pool:
            t.start()
        log.info("moderazione '%s' pronta: %d thread su %s (problemi: %s)", self.name, self.threads,
                 self.mc.queue, self.mod.problemi() or "nessuno")
        while not self.stop.is_set():
            self.heartbeat()
            self.stop.wait(5)
        for t in pool:
            t.join(timeout=30)
