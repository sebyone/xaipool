"""Percorso completo POST /moderate -> Redis -> ModerationWorker -> GET /tasks, con stadi finti.

Serve un Redis (usare un database di prova: REDIS_URL=redis://127.0.0.1:6379/15) e il venv gateway.
Uso: REDIS_URL=... AIPOOL_CONFIG=config/xai_models_config.yaml PYTHONPATH=src:tests python tests/test_gateway_worker.py
"""
import json
import sys
import threading
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from aipool.common.config import load_config
from aipool.common.redis_client import get_sync
from aipool.gateway.main import app
from aipool.moderation.giudizio import Giudice
from aipool.moderation.pipeline import Moderazione
from aipool.moderation.worker import ModerationWorker
from test_moderation import FintoPool, J, Nb, Tox2, Yolo  # noqa: E402

IMG = cv2.imencode(".jpg", np.full((64, 64, 3), 128, np.uint8))[1].tobytes()


def attendi(c, tid, secondi=10):
    t0 = time.time()
    while time.time() - t0 < secondi:
        t = c.get(f"/tasks/{tid}").json()
        if t["status"] in ("done", "failed"):
            return t
        time.sleep(0.05)
    raise SystemExit(f"task {tid} non finito")


def main():
    r = get_sync()
    assert r.dbsize() == 0, "il database Redis di prova non e' vuoto: non lo tocco"
    cfg = load_config()
    mod = Moderazione(nb=Nb(), tox=Tox2(), yolo=Yolo(), giudice=Giudice(FintoPool(J("ok"), J("blocca", "sesso"), J("ok"), J("ok")), "qwen"),
                      opzioni={}, obbligatori=("nb", "tox", "yolo"))
    w = ModerationWorker(cfg, "modera", moderazione=mod)
    th = threading.Thread(target=w.run, daemon=True)
    th.start()
    try:
        with TestClient(app) as c:
            # 400: ne' testo ne' immagini; 400: options non JSON; 404: modello sbagliato
            assert c.post("/moderate", data={}).status_code == 400
            assert c.post("/moderate", data={"text": "x", "options": "{non json"}).status_code == 400
            assert c.post("/moderate?model=qwen", data={"text": "x"}).status_code == 404
            # solo testo, approvato
            tid = c.post("/moderate", data={"text": "Bel borgo, il castello vale la visita"}).json()["task_id"]
            t = attendi(c, tid)
            assert t["status"] == "done" and t["result"]["verdetto"] == "approva", t
            # testo + 2 immagini: giudizio sul testo bloccato -> immagini non elaborate
            f = [("images", ("a.jpg", IMG, "image/jpeg")), ("images", ("b.jpg", IMG, "image/jpeg"))]
            tid = c.post("/moderate", data={"text": "qui escort"}, files=f).json()["task_id"]
            t = attendi(c, tid)
            assert t["result"]["verdetto"] == "rifiuta" and t["result"]["motivo"] == "testo: inopportuno_sesso" and t["result"]["immagini"] == [], t
            # solo immagini (2): un giudizio ciascuna, entrambe ok
            tid = c.post("/moderate", data={"options": json.dumps({"ocr": False})}, files=f).json()["task_id"]
            t = attendi(c, tid)
            assert t["result"]["verdetto"] == "approva" and len(t["result"]["immagini"]) == 2, t
            # il blob delle immagini e' stato ripulito, la coda e' vuota, lo stato del worker e' visibile
            assert not [k for k in r.scan_iter("blob:*")], "blob rimasti in Redis"
            st = c.get("/status").json()
            assert st["queues"]["queue_moderazione"] == 0 and "modera:moderation" in st["workers"], st
    finally:
        w.stop.set()
        th.join(timeout=10)
    print("TUTTO OK", file=sys.stderr)


if __name__ == "__main__":
    main()
