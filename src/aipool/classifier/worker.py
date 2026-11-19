"""Worker di classificazione: consuma `queue_<modello>` (engine `classifier`) e scrive il risultato nel task.

Avvia simple-jev come processo figlio (modello da `path`, GPU dalla fetta MIG ereditata dall'ambiente) e traduce
ogni richiesta in una domanda `choice`. simple-jev elabora in serie e una classificazione e' un solo forward:
un solo thread basta.
"""
from __future__ import annotations

import json
import logging
import signal
import sys
import time

from aipool.classifier.jev import (ErroreClassificatore, JevProcess, ISTRUZIONI, analizza, costruisci_richiesta,
                                   porta_libera, valida_etichette, valida_richiesta)
from aipool.common.config import Config
from aipool.common.redis_client import get_sync
from aipool.common.tasks import TASK_TTL_S, inflight_key, state_key, task_key

log = logging.getLogger(__name__)


def comando_server(mc, port: int) -> list[str]:
    o = mc.options
    cmd = [o.get("python", sys.executable), "-m", "hf_server", "--model", mc.path,
           "--served-model-name", mc.name, "--host", "127.0.0.1", "--port", str(port),
           "--device", o.get("device", "cuda"), "--dtype", o.get("dtype", "bfloat16"),
           "--max-model-len", str(o.get("max_model_len", 4096)),
           "--max-request-branches", "4",
           # senza questo il server sceglie la policy dal profilo del modello e, se non lo conosce, avvisa
           "--classifier-prompt-policy", o.get("prompt_policy", "baseline")]
    return cmd + list(o.get("extra_args", []))


class ClassifierWorker:
    def __init__(self, cfg: Config, instance: str, jev=None):
        mods = cfg.models_for(instance, "classifier")
        if len(mods) != 1:
            raise SystemExit(f"l'istanza '{instance}' deve avere esattamente un modello classifier (trovati {len(mods)})")
        self.name, self.mc = next(iter(mods.items()))
        o = self.mc.options
        self.etichette = valida_etichette(o["labels"])
        self.istruzioni = o.get("instructions", ISTRUZIONI)
        self.soglia_conf = float(o.get("soglia_confidenza", 0.5))
        self.soglia_margine = float(o.get("soglia_margine", 0.15))
        self.owner = f"{instance}:classifier"
        self.r = get_sync()
        port = int(o.get("port") or porta_libera())
        self.jev = jev or JevProcess(comando_server(self.mc, port), port)
        self.stop = False
        self.done = 0
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))

    def classifica(self, p: dict) -> dict:
        testo, allegati = valida_richiesta(p.get("text"), p.get("attachments"))
        etichette = valida_etichette(p["labels"]) if p.get("labels") else self.etichette
        t0 = time.monotonic()
        risposta = self.jev.client.classifica(costruisci_richiesta(testo, allegati, etichette, self.name, self.istruzioni))
        out = analizza(risposta, self.soglia_conf, self.soglia_margine)
        out["modello"] = self.name
        out["ms"] = round(1000 * (time.monotonic() - t0), 1)
        return out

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
            self._finish(tid, result=self.classifica(json.loads(payload)))
            self.done += 1
        except ValueError as e:            # richiesta non valida: non si riprova
            self._finish(tid, error=f"richiesta non valida: {e}")
        except ErroreClassificatore as e:  # server giu': si riavvia e la richiesta resta in coda
            log.error("classificazione %s: %s", tid, e)
            self._finish(tid, error=str(e))
        except Exception as e:  # noqa: BLE001
            log.exception("classificazione %s fallita", tid)
            self._finish(tid, error=repr(e))

    def heartbeat(self):
        key = state_key(self.owner)
        self.r.hset(key, mapping={"loaded": self.name, "done": self.done, "alive": int(self.jev.alive),
                                  "ts": time.time()})
        self.r.expire(key, 15)

    def requeue_inflight(self):
        for tid in self.r.smembers(inflight_key(self.owner)):
            if self.r.exists(task_key(tid)):
                self.r.hset(task_key(tid), "status", "queued")
                self.r.lpush(self.mc.queue, tid)
            self.r.srem(inflight_key(self.owner), tid)

    def run(self):
        self.requeue_inflight()
        self.jev.start()
        last_hb = 0.0
        log.info("classificatore '%s' pronto su %s (%d etichette)", self.name, self.mc.queue, len(self.etichette))
        try:
            while not self.stop:
                if not self.jev.alive:                    # simple-jev e' morto: riparte, altrimenti si esce (systemd)
                    log.error("simple-jev non e' piu' attivo: riavvio")
                    self.jev.start()
                tid = self.r.lpop(self.mc.queue)
                if tid is None:
                    time.sleep(0.02)
                else:
                    self.process(tid)
                if time.monotonic() - last_hb > 5:
                    self.heartbeat()
                    last_hb = time.monotonic()
        finally:
            self.jev.stop()
