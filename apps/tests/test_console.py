"""Test della console con un pool finto: pipeline spese (immagini, PDF scansionato, testo nativo), validazione dei
messaggi, endpoint e SSE. Uso: PYTHONPATH=apps:src python apps/tests/test_console.py  (venv con fastapi, pypdfium2, pillow)"""
import asyncio
import io
import json
import re

from PIL import Image, ImageDraw

from xconsole import documenti, server, spese
from xconsole.pool import PoolError


def immagine(testo="fattura", fmt="PNG"):
    im = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(im).text((20, 80), testo, fill="black")
    b = io.BytesIO()
    im.save(b, fmt)
    return b.getvalue()


def pdf_scansione(pagine=2):
    b = io.BytesIO()
    ims = [Image.open(io.BytesIO(immagine(f"pagina {i}"))) for i in range(pagine)]
    ims[0].save(b, "PDF", save_all=True, append_images=ims[1:])
    return b.getvalue()


def doc(tot, data, imp="", iva="", comp="", valuta="EUR", num="1"):
    c = lambda v: {"etichetta_originale": "Totale documento", "valore": v, "evidenza": f"Totale {v}"}  # noqa: E731
    return {"tipo_documento": "fattura", "numero": num, "fornitore": "ACME", "data_documento": data, "periodo_competenza": comp,
            "valuta": valuta, "totale": c(tot), "imponibile": c(imp), "iva": c(iva)}


class FintoPool:
    """Risponde a OCR, estrazione e descrizione con valori scritti; registra le chiamate."""
    def __init__(self, per_doc, ocr="testo letto dall'OCR di una pagina abbastanza lungo da superare la soglia nativa"):
        self.per_doc, self.ocr, self.chiamate = per_doc, ocr, []
        self.caps = {"pool": "finto", "versione": "0", "modelli": ["glm_ocr", "mistral_nemo", "qwen_small", "yolo"],
                     "caricati": ["mistral_nemo", "qwen_small"], "classify": False, "moderate": False}

    async def capacita(self): return dict(self.caps)

    async def testo(self, modello, messaggi, timeout=None, **kw):
        self.chiamate.append(("testo", modello, messaggi, kw))
        parti = messaggi[-1]["content"]
        if isinstance(parti, list):                                   # OCR: contiene un'immagine
            if self.ocr is PoolError:
                raise PoolError("coda piena")
            return self.ocr
        return "Descrizione: ottobre 2026 totale 300,30 EUR."

    async def json_schema(self, modello, messaggi, nome, schema, timeout=None, **kw):
        self.chiamate.append(("json", modello, messaggi, kw))
        if nome == "documento":
            n = re.search(r'<documento nome="([^"]+)"', messaggi[-1]["content"]).group(1)
            r = self.per_doc[n]
            if isinstance(r, Exception):
                raise r
            return r
        return {"classe": "ocr"}

    async def chat(self, modello, messaggi, timeout=None, **kw):
        self.chiamate.append(("chat", modello, messaggi, kw))
        return {"choices": [{"message": {"content": "ciao"}, "finish_reason": "stop"}], "usage": {"total_tokens": 3}}

    async def invia(self, percorso, timeout=None, **kw): raise AssertionError("non previsto: " + percorso)


async def raccogli(pool, files, **kw):
    return [e async for e in spese.esegui(pool, files, "glm_ocr", "mistral_nemo", **kw)]


def test_pipeline_immagini():
    pool = FintoPool({"a.png": doc("100,10", "05/10/2026"), "b.jpg": doc("200,20", "30/10/2026", "180,00", "20,20"),
                      "c.png": doc("", "01/11/2026"), "d.png": PoolError("risposta non JSON")})
    ev = asyncio.run(raccogli(pool, [("a.png", immagine()), ("b.jpg", immagine(fmt="JPEG")), ("c.png", immagine()), ("d.png", immagine())]))
    passi = [(e["step"], e["stato"]) for e in ev]
    assert passi[0] == ("documenti", "start") and passi[-1] == ("fine", "ok"), passi
    fine = ev[-1]
    assert fine["totali"] == [{"mese": "2026-10", "valuta": "EUR", "totale": "300.30", "documenti": 2}], fine
    assert {e["documento"]: e["mancano"] for e in fine["esclusi"]} == {"c.png": ["totale"], "d.png": ["totale", "mese", "valuta"]}, fine
    val = next(e for e in ev if e["step"] == "validazione")
    segn = {d["nome"]: d["segnalazioni"] for d in val["documenti"]}
    assert any("estrazione non riuscita" in s for s in segn["d.png"]) and segn["b.jpg"] == [], segn
    est = next(e for e in ev if e["step"] == "estrazione" and e["stato"] != "start")
    assert est["stato"] == "avviso" and "d.png" in est["errori"]
    # il modello non calcola: l'LLM della descrizione riceve i totali gia' sommati, non i documenti
    desc = [c for c in pool.chiamate if c[0] == "testo" and isinstance(c[2][-1]["content"], str)][-1]
    assert "300.30" in desc[2][-1]["content"] and "Dati calcolati" in desc[2][-1]["content"]
    # lo schema e' vincolato e il testo del documento e' delimitato come dato
    j = next(c for c in pool.chiamate if c[0] == "json")
    assert "<documento nome=" in j[2][-1]["content"] and "DATO" in j[2][0]["content"]


def test_pdf_scansione_e_testo_nativo():
    pagine, av = documenti.apri("s.pdf", pdf_scansione(3))
    assert len(pagine) == 3 and all(p.testo_nativo == "" for p in pagine) and not av and pagine[0].png[:4] == b"\x89PNG"
    _, av = documenti.apri("lungo.pdf", pdf_scansione(3), max_pagine=2)
    assert av and "solo le prime 2" in av[0]
    pool = FintoPool({"s.pdf": doc("50,00", "2 novembre 2026")})
    ev = asyncio.run(raccogli(pool, [("s.pdf", pdf_scansione(2))]))
    ocr = next(e for e in ev if e["step"] == "ocr" and e["stato"] == "ok")
    assert len(ocr["pagine"]) == 2 and ev[-1]["totali"][0]["mese"] == "2026-11"
    # testo nativo: nessuna chiamata di OCR
    orig = documenti.apri
    nativo = "Fattura n. 7 del 03/11/2026. Totale documento EUR 75,00. Grazie per aver scelto i nostri servizi."
    documenti.apri = lambda n, d, m=8: ([documenti.Pagina(1, b"png", nativo)], [])
    try:
        pool = FintoPool({"n.pdf": doc("75,00", "03/11/2026")})
        ev = asyncio.run(raccogli(pool, [("n.pdf", b"x")]))
    finally:
        documenti.apri = orig
    assert not any(c[0] == "testo" and isinstance(c[2][-1]["content"], list) for c in pool.chiamate), "OCR inutile"
    assert next(e for e in ev if e["step"] == "ocr" and e["stato"] == "start")["pagine"] == 0 and ev[-1]["totali"][0]["totale"] == "75.00"


def test_documenti_non_validi():
    for dati in (b"non e' un file", b"%PDF-1.4 rotto", b"x" * (documenti.MAX_BYTE + 1)):
        try:
            documenti.apri("x", dati)
            raise SystemExit("doveva rifiutare")
        except documenti.DocumentoNonValido:
            pass
    ev = asyncio.run(raccogli(FintoPool({}), [("x.bin", b"niente")]))
    assert ev[-1]["stato"] == "errore" and "nessun documento" in ev[-1]["messaggio"]


def test_errore_ocr_ferma_la_pipeline():
    ev = asyncio.run(raccogli(FintoPool({"a.png": doc("1,00", "01/01/2026")}, ocr=PoolError), [("a.png", immagine())]))
    assert ev[-1]["step"] == "ocr" and ev[-1]["stato"] == "errore" and "coda piena" in ev[-1]["messaggio"]


def test_valida_messaggi():
    ok = [{"role": "user", "content": [{"type": "text", "text": "ciao"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
    assert server.valida_messaggi(ok) == ok
    cattivi = [[], "x", [{"role": "tool", "content": "x"}], [{"role": "user", "content": 3}],
               [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://10.0.0.1/x.png"}}]}],
               [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}],
               [{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}],
               [{"role": "user", "content": [{"type": "input_audio"}]}], [{"role": "user", "content": "x" * 200_001}],
               [{"role": "user", "content": "x"}] * 61]
    for c in cattivi:
        try:
            server.valida_messaggi(c)
            raise SystemExit(f"doveva rifiutare {str(c)[:60]!r}")
        except ValueError:
            pass


def test_endpoint():
    from fastapi.testclient import TestClient

    pool = FintoPool({"a.png": doc("100,10", "05/10/2026"), "b.png": doc("200,20", "30/10/2026")})
    server.pool = pool
    c = TestClient(server.app)
    cap = c.get("/api/capacita").json()
    assert cap["llm"] == ["glm_ocr", "mistral_nemo", "qwen_small"] and cap["predefiniti"] == {"chat": "mistral_nemo", "ocr": "glm_ocr", "visione": "qwen_small"}
    assert c.get("/").status_code == 200 and "XAI console" in c.get("/").text
    r = c.post("/api/chat", json={"model": "mistral_nemo", "messages": [{"role": "user", "content": "ciao"}], "max_tokens": 99999, "temperature": 9})
    assert r.json()["testo"] == "ciao" and pool.chiamate[-1][3] == {"max_tokens": 2048, "temperature": 1.5}      # limiti applicati
    r = c.post("/api/chat", json={"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]}]})
    assert r.status_code == 400 and "niente URL" in r.json()["detail"]
    # SSE
    r = c.post("/api/spese", files=[("files", ("a.png", immagine(), "image/png")), ("files", ("b.png", immagine(), "image/png"))],
               data={"model_ocr": "glm_ocr", "model_llm": "mistral_nemo"})
    eventi = [json.loads(b[6:]) for b in r.text.split("\n\n") if b.startswith("data: ")]
    assert r.headers["content-type"].startswith("text/event-stream") and eventi[-1]["totali"][0]["totale"] == "300.30", eventi[-1]
    # OCR di un'immagine
    r = c.post("/api/ocr", files=[("files", ("a.png", immagine(), "image/png"))], data={"model": "glm_ocr"})
    assert r.json()["documenti"][0]["pagine"][0]["origine"] == "ocr"
    # classificatore: senza /classify cade sul fallback LLM
    assert c.post("/api/classifica", json={"testo": "estrai il testo", "allegati": ["img:jpg"]}).json()["classe"] == "ocr"


def test_moderazione_di_ripiego():
    from fastapi.testclient import TestClient

    class Giudice(FintoPool):
        async def testo(self, modello, messaggi, timeout=None, **kw):
            self.chiamate.append(("testo", modello, messaggi, kw))
            return json.dumps({"esito": "blocca", "categoria": "sesso", "motivo": "x"}) if "escort" in json.dumps(messaggi) else \
                json.dumps({"esito": "ok", "categoria": "nessuna", "motivo": "x"})

    server.pool = Giudice({})
    c = TestClient(server.app)
    r = c.post("/api/moderazione", data={"testo": "migliori escort della zona"}).json()
    assert r["verdetto"] == "rifiuta" and r["stadi"][0]["categoria"] == "sesso" and "fallback" in r["metodo"], r
    r = c.post("/api/moderazione", data={"testo": "bel borgo"}, files=[("files", ("a.png", immagine(), "image/png"))]).json()
    assert r["verdetto"] == "approva" and [s["cosa"] for s in r["stadi"]] == ["testo", "a.png"], r
    assert server.pool.chiamate[-1][1] == "qwen_small"                    # le immagini vanno al modello di visione


if __name__ == "__main__":
    for t in (test_pipeline_immagini, test_pdf_scansione_e_testo_nativo, test_documenti_non_validi,
              test_errore_ocr_ferma_la_pipeline, test_valida_messaggi, test_endpoint, test_moderazione_di_ripiego):
        t()
        print("ok", t.__name__)
    print("TUTTO OK")
