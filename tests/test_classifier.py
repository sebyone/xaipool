"""Test del classificatore: funzioni pure, e il percorso POST /classify -> Redis -> worker -> GET /tasks con un
server simple-jev finto (nessun modello). Serve Redis di prova (REDIS_URL=redis://127.0.0.1:6379/15) e il venv jev.

Uso: REDIS_URL=... AIPOOL_CONFIG=config/xai_models_config.yaml PYTHONPATH=src python tests/test_classifier.py
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from aipool.classifier.jev import (ErroreClassificatore, JevClient, analizza, costruisci_richiesta, valida_etichette,
                                   valida_richiesta)

VISTE = []   # le richieste che il finto simple-jev ha ricevuto


def probabilita(testo: str, etichette: list[str]) -> dict:
    """Il finto modello: 'immagine' -> ocr, 'controlla' -> moderazione, 'incerto' -> distribuzione piatta."""
    p = {e: 0.02 for e in etichette}
    scelta = ("ocr" if "estrai" in testo else "moderazione" if "controlla" in testo else "chat")
    if scelta not in p:
        scelta = etichette[0]
    if "incerto" in testo:
        return {e: round(1 / len(etichette), 4) for e in etichette}
    p[scelta] = round(1 - 0.02 * (len(etichette) - 1), 4)
    return p


class FintoJev(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b'{"status":"ready"}')

    def do_POST(self):
        corpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        VISTE.append(corpo)
        crit = list(corpo["questions"]["tipo"]["criteria"])
        p = probabilita(corpo["state"]["richiesta_utente"], crit)
        scelta = max(p, key=p.get)
        r = {"model": corpo["model"], "answers": {"tipo": {"type": "choice", "choice": scelta, "confidence": p[scelta],
                                                           "probabilities": p}}, "usage": {"input_tokens": 1, "output_tokens": 0}}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(r).encode())


class JevStub:  # al posto di JevProcess: il server finto e' gia' acceso
    def __init__(self, url):
        self.client, self.alive = JevClient(url), True
    def start(self, *a): pass
    def stop(self, *a): pass


def test_funzioni_pure():
    assert valida_etichette({"a": "x", "b": None}) == {"a": "x", "b": None}
    for brutto in ({"a": "x"}, {"": "x", "b": "y"}, {"a": 3, "b": "y"}, ["a", "b"], {"a": "x" * 301, "b": "y"}):
        try:
            valida_etichette(brutto)
            raise SystemExit(f"doveva rifiutare {brutto!r}")
        except ValueError:
            pass
    assert valida_richiesta("  ciao ", None) == ("ciao", [])
    for t, al in ((" ", []), (None, None), ("x" * 8001, []), ("ok", "img"), ("ok", [3])):
        try:
            valida_richiesta(t, al)
            raise SystemExit(f"doveva rifiutare {(t, al)!r}")
        except ValueError:
            pass
    r = costruisci_richiesta("ciao", ["img:jpg"], {"chat": "d", "ocr": None}, "m")
    assert r["state"] == {"richiesta_utente": "ciao", "allegati": ["img:jpg"]}
    assert costruisci_richiesta("ciao", [], {"chat": "d", "ocr": None}, "m")["state"]["allegati"] == "nessuno"
    q = r["questions"]["tipo"]
    assert q["type"] == "choice" and q["criteria"] == {"chat": "d", "ocr": None}


def test_analizza_soglie():
    ris = lambda p, c: {"answers": {"tipo": {"choice": c, "probabilities": p}}}  # noqa: E731
    a = analizza(ris({"chat": 0.9, "ocr": 0.1}, "chat"), 0.5, 0.15)
    assert a["classe"] == "chat" and a["confidenza"] == 0.9 and a["margine"] == 0.8 and not a["incerto"]
    assert analizza(ris({"chat": 0.45, "ocr": 0.35, "m": 0.2}, "chat"), 0.5, 0.15)["incerto"]       # sotto la soglia
    assert analizza(ris({"chat": 0.52, "ocr": 0.48}, "chat"), 0.5, 0.15)["incerto"]                 # margine stretto
    for brutta in ({}, {"answers": {}}, {"answers": {"tipo": {"choice": "x"}}}):
        try:
            analizza(brutta, 0.5, 0.15)
            raise SystemExit("doveva sollevare")
        except ErroreClassificatore:
            pass


def test_gateway_worker():
    from fastapi.testclient import TestClient

    from aipool.classifier.worker import ClassifierWorker
    from aipool.common.config import load_config
    from aipool.common.redis_client import get_sync
    from aipool.gateway.main import app

    r = get_sync()
    assert r.dbsize() == 0, "il database Redis di prova non e' vuoto: non lo tocco"
    srv = HTTPServer(("127.0.0.1", 0), FintoJev)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    w = ClassifierWorker(load_config(), "modera", jev=JevStub(f"http://127.0.0.1:{srv.server_port}"))
    th = threading.Thread(target=w.run, daemon=True)
    th.start()

    def attendi(c, tid):
        t0 = time.time()
        while time.time() - t0 < 10:
            t = c.get(f"/tasks/{tid}").json()
            if t["status"] in ("done", "failed"):
                return t
            time.sleep(0.05)
        raise SystemExit("task non finito")

    try:
        with TestClient(app) as c:
            assert c.post("/classify", json={}).status_code == 400
            assert c.post("/classify", json={"text": "ciao", "labels": {"solo": "una"}}).status_code == 400
            assert c.post("/classify", json={"text": "x", "attachments": "img"}).status_code == 400
            assert c.post("/classify?model=qwen", json={"text": "ciao"}).status_code == 404
            # etichette di default dalla config
            t = attendi(c, c.post("/classify", json={"text": "estrai il testo", "attachments": ["img:jpg"]}).json()["task_id"])
            res = t["result"]
            assert t["status"] == "done" and res["classe"] == "ocr" and not res["incerto"], t
            assert set(res["probabilita"]) == {"chat", "ocr", "moderazione", "tool_call"} and res["modello"] == "classificatore"
            assert VISTE[-1]["state"]["allegati"] == ["img:jpg"] and VISTE[-1]["model"] == "classificatore"
            # etichette proprie dell'app, con descrizioni
            labels = {"fattura": "documento contabile", "reclamo": "lamentela di un cliente", "altro": None}
            t = attendi(c, c.post("/classify", json={"text": "controlla questa foto", "labels": labels}).json()["task_id"])
            assert t["result"]["classe"] == "fattura" or t["result"]["classe"] in labels, t     # il finto sceglie la prima
            assert VISTE[-1]["questions"]["tipo"]["criteria"] == labels
            # distribuzione piatta -> incerto
            t = attendi(c, c.post("/classify", json={"text": "una richiesta incerto"}).json()["task_id"])
            assert t["result"]["incerto"] is True, t
            assert c.get("/status").json()["workers"]["modera:classifier"]["loaded"] == "classificatore"
    finally:
        w.stop = True
        th.join(timeout=10)
        srv.shutdown()


if __name__ == "__main__":
    for t in (test_funzioni_pure, test_analizza_soglie, test_gateway_worker):
        t()
        print("ok", t.__name__)
    print("TUTTO OK", file=sys.stderr)
