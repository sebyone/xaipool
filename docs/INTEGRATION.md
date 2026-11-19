# AI Model Pool: guida all'integrazione per le app

**Gateway:** `http://192.168.4.2:8080` (server A100)
**Client:** le app sulla macchina raggiunta da `192.168.2.231`

Tutti i modelli (LLM, OCR, YOLO) passano da un'unica API HTTP **asincrona**: si invia la richiesta, si riceve un `task_id`, si legge il risultato con una GET. Non esistono più chiamate sincrone dirette ai modelli.

## 1. Prerequisiti di rete

Le due macchine stanno su subnet diverse (`192.168.4.x` e `192.168.2.x`).

- Deve esistere routing tra le subnet.
- Il gateway ascolta su `0.0.0.0:8080`. Sul server A100 aprire la porta solo al client:
  ```bash
  sudo ufw allow from 192.168.2.231 to any port 8080 proto tcp
  ```
- Verifica dal client: `curl http://192.168.4.2:8080/status`
- **Redis (6379) e i processi vLLM non vanno esposti**: sono interni al server (vLLM ascolta solo su 127.0.0.1, su una porta scelta all'avvio). Le app parlano solo con la porta 8080.
- **Non c'è autenticazione.** La protezione è il firewall. Se serve di più, va aggiunta al gateway.

## 2. Modelli disponibili

| Nome | Endpoint | Cosa fa |
|---|---|---|
| `mistral_nemo` | `/llm/mistral_nemo` | LLM 12B (Mistral-Nemo) |
| `qwen` | `/llm/qwen` | LLM 9B (Qwen3.5) |
| `smallvlm` | `/llm/smallvlm` | VLM piccolo, accetta immagini |
| `nano_scraper` | `/llm/nano_scraper` | Qwen2.5-0.5B + LoRA |
| `glm_ocr` | `/llm/glm_ocr` | OCR/VLM 1B, accetta immagini |
| `yolo` | `/vision/yolo` | YOLOv8l, detection |

I nomi sono quelli di `config/models_config.yaml`. Un modello nuovo si raggiunge cambiando solo il nome nell'URL.

**Modelli esterni.** Se sul server sono configurati modelli di provider esterni (es. `claude`, `gpt`), si usano con lo stesso endpoint `/llm/{nome}` e lo stesso formato. Differenze: verso Claude `temperature` e `top_p` vengono ignorati; tool calling e streaming non sono supportati; un rifiuto del modello arriva come task `failed` con il motivo. **I dati inviati a questi modelli escono dall'azienda.**

## 3. Flusso

```
POST /llm/{model}  o  POST /vision/{model}   ->  202 {"task_id": "..."}
GET  /tasks/{task_id}  (polling)             ->  status: queued | running | done | failed
```

Il risultato resta leggibile **per 1 ora**, poi il task scade (404).

## 4. LLM: `POST /llm/{model}`

Il body è un normale body **OpenAI chat completions**. Il campo `model` viene sovrascritto dal gateway e `stream` è sempre `false`: lo streaming non è supportato.

```bash
curl -X POST http://192.168.4.2:8080/llm/qwen \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Ciao"}],"max_tokens":256,"temperature":0.2}'
# -> {"task_id":"3f9c...","status":"queued"}
```

Per i modelli con immagini (`smallvlm`, `glm_ocr`) si usa il formato multimodale OpenAI:

```json
{"messages":[{"role":"user","content":[
  {"type":"text","text":"Trascrivi il testo"},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}}
]}],"max_tokens":1024}
```

Per `glm_ocr` il prompt indica il compito: `Text Recognition:` (testo), `Formula Recognition:` (formule), `Table Recognition:` (tabelle). Usare `"temperature": 0`.

Quando il task è `done`, `result` contiene la risposta vLLM completa:
`result.choices[0].message.content` è il testo, `result.usage` ha i token.

## 5. Vision: `POST /vision/{model}`

Upload multipart, campo `file`, una sola immagine per richiesta (max 20 MB).
Il pool raggruppa da solo le richieste in arrivo in micro-batch (fino a 100 ms di attesa), quindi **conviene inviare più immagini in parallelo** invece che in sequenza.

```bash
curl -X POST http://192.168.4.2:8080/vision/yolo -F "file=@foto.jpg"
```

**YOLO**, `result`:
```json
{"image_size":[1920,1080],
 "detections":[{"box":[x1,y1,x2,y2],"conf":0.91,"cls":0,"name":"person"}]}
```

Le coordinate `box` sono in pixel dell'immagine originale.

## 6. Lettura del risultato: `GET /tasks/{task_id}`

```json
{"task_id":"...","status":"done","model":"yolo","result":{...}}
{"task_id":"...","status":"failed","model":"yolo","error":"..."}
```

Altri endpoint: `GET /status` mostra il modello caricato in ogni istanza, la VRAM libera e la lunghezza delle code.

Codici HTTP: `202` accettato, `404` modello o task sconosciuto, `413` file troppo grande, `429` coda piena (1000 task): riprovare dopo qualche secondo.

## 7. Tempi e timeout da rispettare

- **Cold start LLM:** un modello vLLM non caricato richiede **30-60 s** per avviarsi (fino a 10 minuti come limite). Con un altro modello LLM già attivo sulla stessa istanza, il sistema aspetta che finisca il lavoro in corso e poi cambia.
- Sull'istanza `llm_large` (Mistral-Nemo / Qwen) c'è **un solo modello alla volta**. Alternare le richieste tra i due causa molti cambi di modello: raggruppare le chiamate per modello quando possibile.
- Vision: i modelli restano in VRAM per 60 s dopo l'ultimo uso. La prima richiesta dopo una pausa include il caricamento (pochi secondi).
- Impostare nel client un **timeout complessivo di almeno 15 minuti** e fare polling ogni 0,5-1 s (backoff fino a 2-3 s).

## 8. Client di riferimento (Python)

Da copiare nelle app per mantenere un'interfaccia "sincrona":

```python
import time, requests

BASE = "http://192.168.4.2:8080"

def wait(task_id: str, timeout: float = 900) -> dict:
    t0, delay = time.monotonic(), 0.5
    while time.monotonic() - t0 < timeout:
        t = requests.get(f"{BASE}/tasks/{task_id}", timeout=10).json()
        if t["status"] == "done":
            return t["result"]
        if t["status"] == "failed":
            raise RuntimeError(t.get("error"))
        time.sleep(delay)
        delay = min(delay * 1.5, 3)
    raise TimeoutError(task_id)

def llm(model: str, messages: list, **params) -> str:
    r = requests.post(f"{BASE}/llm/{model}", json={"messages": messages, **params}, timeout=30)
    r.raise_for_status()
    return wait(r.json()["task_id"])["choices"][0]["message"]["content"]

def vision(model: str, path: str) -> dict:
    with open(path, "rb") as f:
        r = requests.post(f"{BASE}/vision/{model}", files={"file": f}, timeout=60)
    r.raise_for_status()
    return wait(r.json()["task_id"])
```

## 9. Checklist di migrazione per ogni app

1. Sostituire gli endpoint/host precedenti con `http://192.168.4.2:8080` e i percorsi della sezione 2.
2. Passare da chiamata sincrona a **invio + polling** (usare le funzioni sopra).
3. Per gli LLM mantenere il formato OpenAI; leggere il testo da `result.choices[0].message.content`.
4. Rimuovere ogni uso di `stream=true`.
5. Aggiornare i parser dei risultati YOLO al formato della sezione 5.
6. Gestire `failed`, `429` e i timeout (sezione 7).
7. Non assumere che il risultato sia disponibile oltre 1 ora.
8. Se un'app gira in un browser e chiama direttamente il gateway, serve configurare CORS sul gateway (ora non c'è). Le chiamate server-to-server non lo richiedono.
