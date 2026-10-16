# AI Model Pool: guida tecnica

Sistema che serve LLM, OCR e detection su una A100 da 40 GB, usando la VRAM a turno e gestendo le richieste concorrenti con code su Redis.

## 1. Architettura

```
App ──HTTP──► Gateway (FastAPI :8080) ──► Redis ◄── Manager vLLM (llm_large, llm_small, ocr)
                                            ▲
                                            └────── Worker PyTorch (vision, ocr)
```

Gateway e worker sono processi separati e comunicano **solo** tramite Redis. Ogni istanza MIG della GPU 0 ha il suo worker.

## 2. Tecnologie e perché

| Componente | Perché |
|---|---|
| **FastAPI + uvicorn** | I/O asincrono (il gateway non blocca mentre i modelli lavorano), validazione e documentazione automatica (`/docs`). |
| **Redis** | Broker condiviso tra processi: code (liste), stato dei task (hash), TTL automatico dei risultati. Un solo servizio, nessuna configurazione particolare. |
| **vLLM** (processo separato) | Continuous batching e KV cache efficiente per LLM, API compatibile OpenAI. Come **processo a sé** si può terminare per liberare *tutta* la VRAM: è il modo più affidabile di scaricare un LLM. |
| **PyTorch puro** (vision) | Controllo diretto di caricamento/scarico dei modelli e del batching dei tensori, impossibile con un server di modelli generico. |
| **MIG** (NVIDIA) | Partiziona la GPU in istanze isolate in hardware (memoria e calcolo propri): un OOM o una frammentazione in una non tocca le altre. |
| **NVML** (`nvidia-ml-py`) | Legge la VRAM libera senza inizializzare CUDA: lo usa il manager vLLM per sapere quando lo spazio è davvero libero. |
| **pydantic + YAML** | Un solo file di configurazione validato all'avvio (`config/models_config.yaml`). |
| **systemd + venv** (niente Docker) | Un servizio per componente con riavvio automatico. Tre venv separati perché vLLM e il worker torch richiedono versioni diverse di torch. |
| **ultralytics, OpenCV** | Solo per deserializzare il checkpoint YOLO, la NMS e decodificare le immagini. Il forward e il batching sono nostri. |

## 3. Layout GPU (MIG su A100 40 GB)

| Istanza | Profilo | Contenuto |
|---|---|---|
| `large` | 3g.20gb | vLLM: Mistral-Nemo 12B (fp8), Qwen3.5 9B (fp8), un modello alla volta |
| `contax` | 2g.10gb | worker torch: YOLOv8l e PPOCR, con pooling in VRAM |
| `small` | 2g.10gb | vLLM: SmolVLM, nano-scraper (LoRA su Qwen2.5-0.5B), GLM-OCR, un modello alla volta |

Il layout si crea con `scripts/setup_mig.sh` (anche a ogni boot, via `aipool-mig.service`). Gli UUID delle istanze stanno in `.env` e ogni servizio riceve il proprio tramite `scripts/run_on_mig.sh`.

## 4. API

Base: `http://192.168.4.2:8080`. Tutte le operazioni sono **asincrone**: si invia, si riceve un `task_id`, si legge il risultato.

| Metodo | Percorso | Funzione |
|---|---|---|
| `POST` | `/llm/{model}` | Richiesta a un modello vLLM (`mistral_nemo`, `qwen`, `smallvlm`, `nano_scraper`, `glm_ocr`). Body JSON formato OpenAI chat; `model` e `stream` sono forzati dal gateway. |
| `POST` | `/vision/{model}` | Immagine (multipart, campo `file`, max 20 MB) a `yolo` o `ppocr`. |
| `GET` | `/tasks/{task_id}` | `status` (`queued`, `running`, `done`, `failed`), `result` o `error`. |
| `GET` | `/status` | Modello caricato per istanza, VRAM libera, lunghezza delle code. |

Risposte di invio: `202 {"task_id", "status": "queued"}`. Errori: `404` modello/task sconosciuto, `413` file troppo grande, `429` coda piena. Dettaglio dei formati di richiesta e risultato in `docs/INTEGRATION.md`.

## 5. Gestione delle code

### 5.1 Cosa sta in Redis

| Chiave | Tipo | Contenuto |
|---|---|---|
| `queue_<modello>` | lista | `task_id` in attesa. Accodamento con `RPUSH`, prelievo con `LPOP`: **FIFO**. |
| `task:<id>` | hash | `status`, `model`, `queue`, `created_at`, `payload` (LLM), `started_at`, `finished_at`, `result`, `error`. |
| `blob:<id>` | stringa | Byte dell'immagine (solo vision); cancellata a fine elaborazione. |
| `inflight:<istanza>:<motore>` | insieme | Task che un worker sta elaborando (serve al recupero dopo crash). |
| `state:<istanza>:<motore>` | hash | Heartbeat: modello caricato, VRAM, inflight. Scade in 15 s, quindi un worker morto sparisce da `/status`. |

`task:` e `blob:` scadono dopo **1 ora**. La coda ha un limite (`max_queue_len: 1000`): oltre, il gateway risponde `429`.

### 5.2 Ciclo di vita di un task

`queued` (in coda) → `running` (prelevato da un worker) → `done` o `failed`.

### 5.3 Manager vLLM (un modello alla volta per istanza)

Ogni manager osserva le code dei propri modelli e ne tiene **uno solo** caricato (cold start 30-60 s):

1. Serve le richieste del modello corrente, fino a `max_concurrency` (32) in parallelo; vLLM le raggruppa da sé (continuous batching).
2. Se il modello corrente non ha più lavoro e un altro è in coda: ferma vLLM, attende che la VRAM sia libera, avvia il nuovo.
3. **Anti-starvation:** se un altro modello aspetta più di `max_wait_s` (60 s), il manager smette di dare nuovo lavoro al corrente, lascia finire quello in corso e cambia modello.
4. Se tutte le code sono vuote per `idle_timeout_s`, scarica il modello e libera la VRAM.
5. Tra più modelli in coda sceglie quello con la richiesta più vecchia.
6. Se un modello non riesce ad avviarsi, **tutti i suoi task in coda falliscono subito** con l'errore (niente riprovi infiniti).

### 5.4 Worker PyTorch (pooling VRAM + micro-batching)

1. **Scelta della coda:** preferisce il modello già caricato; dopo 20 batch consecutivi lascia il turno a un altro con lavoro in coda; altrimenti sceglie la coda più lunga.
2. **Caricamento:** se il modello non è in VRAM, il pool fa eviction del modello **meno usato di recente** finché la stima (`est_vram_gb`) entra, poi carica. Mentre carica, gli item continuano ad accumularsi in coda.
3. **Micro-batcher:** preleva fino a `max_size` item (16 YOLO, 8 PPOCR) entro `max_wait_ms` (100 ms), con un `LPOP count` per round-trip; se il batch è pieno parte subito. Il batch diventa **un unico tensore**.
4. **Scarico robusto:** `del model` → `gc` → `synchronize` → `empty_cache` → `ipc_collect` → secondo giro, poi verifica che la memoria allocata sia tornata al valore atteso. Allocator con `expandable_segments` per ridurre la frammentazione.
5. **OOM:** svuota la cache, scarica gli altri modelli e **dimezza il batch** riprovando; con batch=1 il task fallisce.
6. **Perdita di VRAM non recuperabile:** il worker rimette in coda i task in corso ed esce con codice 75; systemd lo riavvia.
7. Un modello viene scaricato dopo `idle_timeout_s` (60 s) di inattività.

### 5.5 Affidabilità e limiti noti

- **Recupero dopo crash:** i task segnati in `inflight` al riavvio tornano in testa alla coda. La semantica è **at-least-once**: un task interrotto può essere rieseguito.
- **Nessun riprovo automatico:** un task `failed` resta tale; il client decide se rimandarlo.
- **Nessuna priorità e nessuna cancellazione** di un task già accodato.
- Il controllo del limite di coda non è atomico: sotto carico può essere superato di poco.
- La durabilità di code e risultati dipende dalla configurazione di Redis (persistenza su disco); a un riavvio di Redis senza persistenza i task in coda vanno persi.
- **Non c'è autenticazione**: la protezione è il firewall sulla porta 8080.

## 6. Configurazione e file principali

| Percorso | Cosa contiene |
|---|---|
| `config/models_config.yaml` | Modelli, percorsi, istanza, motore, timeout, batch, parametri vLLM. |
| `src/aipool/gateway/` | API FastAPI e accodamento. |
| `src/aipool/llm_manager/` | Scheduling e gestione del processo vLLM. |
| `src/aipool/vision_worker/` | Pool VRAM, micro-batcher, backend YOLO e PPOCR. |
| `src/aipool/shims/sitecustomize.py` | Workaround per il bug vLLM + MIG su bare metal. |
| `scripts/` | `setup_mig.sh`, `setup_venvs.sh`, `install_services.sh`, `run_on_mig.sh`. |

CLI di debug: `scripts/aipool` (`status`, `logs`, `errors`, `task`, `test`, `restart`). Per provare un modello OCR senza immagine: `aipool test glm_ocr --demo-image`.

Log di ogni servizio: `sudo journalctl -u aipool-<nome> -f` (`gateway`, `llm-large`, `llm-small`, `vision`).
