"""API Gateway: riceve richieste, restituisce un task_id, i risultati si leggono con GET /tasks/{id}.

Run: uvicorn aipool.gateway.main:app --host 0.0.0.0 --port 8080
"""
import json
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, Form, HTTPException, UploadFile

from aipool import __version__
from aipool.common.config import load_config
from aipool.common.redis_client import get_async
from aipool.common.tasks import task_key
from aipool.classifier.jev import valida_etichette, valida_richiesta
from aipool.gateway.queue import enqueue

cfg = load_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.r = get_async()
    app.state.rb = get_async(binary=True)
    yield
    await app.state.r.aclose()
    await app.state.rb.aclose()


app = FastAPI(title="AI Model Pool", version=__version__, lifespan=lifespan)


def _model(name: str, *engines: str):
    m = cfg.models.get(name)
    if m is None or m.engine not in engines:
        valid = [n for n, x in cfg.models.items() if x.engine in engines]
        raise HTTPException(404, f"modello '{name}' non disponibile per questo endpoint; validi: {valid}")
    return m


async def _check_backpressure(r, queue: str):
    if await r.llen(queue) >= cfg.gateway.max_queue_len:
        raise HTTPException(429, "coda piena, riprovare piu' tardi")


@app.post("/llm/{model}", status_code=202)
async def submit_llm(model: str, body: dict = Body(...)):
    """Body in formato OpenAI chat completions (messages, max_tokens, ...). Vale per i modelli locali (vLLM,
    anche GLM-OCR / VLM) e per quelli di provider esterni (engine external): stessa API, stesse code."""
    m = _model(model, "vllm", "external")
    r = app.state.r
    await _check_backpressure(r, m.queue)
    task_id = await enqueue(r, app.state.rb, model=model, instance=m.instance or "external", queue=m.queue,
                            payload=json.dumps(body))
    return {"task_id": task_id, "status": "queued"}


@app.post("/vision/{model}", status_code=202)
async def submit_vision(model: str, file: UploadFile):
    m = _model(model, "torch")
    r = app.state.r
    await _check_backpressure(r, m.queue)
    limit = cfg.gateway.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file oltre {cfg.gateway.max_upload_mb} MB")
    task_id = await enqueue(r, app.state.rb, model=model, instance=m.instance, queue=m.queue, blob=data)
    return {"task_id": task_id, "status": "queued"}


@app.post("/classify", status_code=202)
async def submit_classify(body: dict = Body(...), model: str = "classificatore"):
    """Tipo di una richiesta: `text`, `attachments` (es. ["img:jpg"]: solo tipo e formato, mai i pixel) e,
    opzionale, `labels` = {nome: descrizione} per usare una lista di scelte propria invece di quella della config.
    Risultato: classe, probabilita' per etichetta, `incerto`. Quello che si fa con la classe lo decide l'app."""
    m = _model(model, "classifier")
    try:
        text, attachments = valida_richiesta(body.get("text"), body.get("attachments"))
        labels = valida_etichette(body["labels"]) if body.get("labels") else None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    r = app.state.r
    await _check_backpressure(r, m.queue)
    payload = json.dumps({"text": text, "attachments": attachments, "labels": labels})
    task_id = await enqueue(r, app.state.rb, model=model, instance=m.instance, queue=m.queue, payload=payload)
    return {"task_id": task_id, "status": "queued"}


@app.post("/moderate", status_code=202)
async def submit_moderate(text: str | None = Form(None), images: list[UploadFile] = (),
                          options: str | None = Form(None), model: str = "moderazione"):
    """Moderazione di un contenuto: `text`, una o piu' `images`, o entrambi. `options` e' un JSON
    (es. {"giudice": true, "ocr": true, "restituisci_immagini": false}). Risultato come ogni task."""
    m = _model(model, "moderation")
    text = (text or "").strip() or None
    images = [f for f in images if f.filename]
    if not text and not images:
        raise HTTPException(400, "serve almeno un testo o un'immagine")
    try:
        opts = json.loads(options) if options else {}
    except ValueError:
        raise HTTPException(400, "options non e' JSON valido") from None
    r = app.state.r
    await _check_backpressure(r, m.queue)
    limit = cfg.gateway.max_upload_mb * 1024 * 1024
    blobs = []
    for f in images:
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"file oltre {cfg.gateway.max_upload_mb} MB")
        blobs.append(data)
    payload = json.dumps({"text": text, "options": opts, "n_images": len(blobs)})
    task_id = await enqueue(r, app.state.rb, model=model, instance=m.instance, queue=m.queue,
                            payload=payload, blobs=blobs)
    return {"task_id": task_id, "status": "queued"}


@app.get("/tasks/{task_id}")
async def get_task(task_id: str):
    t = await app.state.r.hgetall(task_key(task_id))
    if not t:
        raise HTTPException(404, "task sconosciuto o scaduto")
    out = {"task_id": task_id, "status": t["status"], "model": t["model"]}
    if "result" in t:
        out["result"] = json.loads(t["result"])
    if "error" in t:
        out["error"] = t["error"]
    return out


@app.get("/status")
async def status():
    """Stato dei supervisori (modello caricato, VRAM, inflight) e lunghezza delle code."""
    r = app.state.r
    workers = {}
    async for key in r.scan_iter("state:*"):
        workers[key.removeprefix("state:")] = await r.hgetall(key)
    queues = {m.queue: await r.llen(m.queue) for m in cfg.models.values()}
    return {"version": __version__, "workers": workers, "queues": queues}
