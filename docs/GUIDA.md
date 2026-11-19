# AI Model Pool: documento tecnico

**Versione software:** 1.4.1 · **Data:** 18 novembre 2026 · **Server:** zeus (192.168.4.2)

---

## 1. Sintesi

L'AI Model Pool è un servizio interno che rende disponibili alle applicazioni aziendali sei modelli di intelligenza artificiale locali (modelli linguistici, OCR e riconoscimento di oggetti), estendibili con modelli di provider esterni, attraverso **un'unica API HTTP**, su **una sola GPU NVIDIA A100 da 40 GB**.

Il problema che risolve: i modelli insieme richiedono più memoria video (VRAM) di quella disponibile, e le richieste delle applicazioni arrivano in modo concorrente e imprevedibile. Il pool:

- **divide la GPU in tre partizioni isolate in hardware** (tecnologia NVIDIA MIG), così un errore o un eccesso di memoria in una non tocca le altre;
- **carica i modelli in VRAM quando servono e li tiene caricati** finché la loro partizione non serve a un altro modello: una richiesta che arriva dopo qualche minuto non attende il caricamento;
- **mette in coda le richieste** (Redis) invece di rifiutarle quando la GPU è occupata;
- **raggruppa le richieste di immagini in lotti** per sfruttare meglio la GPU;
- **si riprende da solo dai guasti**: i servizi ripartono automaticamente e i lavori interrotti tornano in coda;
- **se configurato, inoltra le richieste anche a modelli esterni** (Claude di Anthropic, GPT di OpenAI e altri provider compatibili) **con la stessa API**: per le applicazioni un modello esterno si usa esattamente come uno locale.

**Stato:** l'infrastruttura (API, code, partizionamento GPU, servizi) è installata e operativa sul server. I modelli linguistici sono in fase di verifica: è stato individuato e corretto un difetto che faceva fallire in modo intermittente GLM-OCR e nano-scraper, e la correzione è da applicare e verificare sul server. PPOCR è stato escluso dal pool e continua a girare sulle V100. Il supporto ai modelli esterni è implementato e provato con provider simulati; per attivarlo servono le chiavi API e l'autorizzazione all'invio di dati all'esterno (§5.1, §12).

**In progettazione:** un livello di orchestrazione in cui un modello centrale interpreta la richiesta e decide se rispondere direttamente, eseguire una pipeline predefinita o combinare più modelli, anche in parallelo, usando anche la GPU 1 (§13). È una proposta in discussione, non ancora implementata.

---

## 2. Obiettivi e vincoli

| Requisito | Come è soddisfatto |
|---|---|
| Ottimizzare l'uso della VRAM | Partizioni MIG + caricamento a richiesta + cambio di modello solo quando serve |
| Gestire richieste concorrenti | Code Redis per modello, elaborazione asincrona |
| Gateway e API con FastAPI | Gateway FastAPI sulla porta 8080 |
| Redis come message broker | Code, stato dei task e risultati in Redis |
| Motore LLM vLLM come processo separato | Un processo vLLM per istanza, avviato e fermato dal manager |
| Motore Vision in PyTorch puro | Worker PyTorch con batching dei tensori scritto ad hoc |
| Scarico dalla VRAM | Un modello resta caricato finché la sua istanza non serve a un altro modello, così risponde subito anche dopo una pausa. Lo scarico per inattività resta attivabile per singolo modello (`idle_timeout_s`). |
| Micro-batching (N item entro 100 ms) | Micro-batcher nel worker Vision |
| Liberazione della VRAM robusta alla frammentazione | Sequenza di scarico verificata + riavvio automatico in caso di perdita |
| Estendibilità con modelli di terze parti | Motore `external`: Claude, GPT e provider compatibili OpenAI con la stessa API (§5.1) |

**Vincoli di progetto**

- Si usa **solo la GPU 0**. La GPU 1 resta fuori dal pool (oggi ospita attività di fine-tuning). Il suo uso per l'orchestrazione è in valutazione (§13.5).
- **Niente Docker**: i componenti girano come servizi `systemd` su ambienti Python dedicati.
- Le applicazioni girano su un'altra rete (macchina raggiunta da `192.168.2.231`) e parlano con il pool solo via HTTP.

---

## 3. Architettura

![Architettura del Model Pool](img/architettura.svg)

| Componente | Ruolo |
|---|---|
| **Gateway API** (FastAPI, porta 8080) | Unico punto di ingresso. Valida la richiesta, la registra su Redis, la mette in coda e risponde subito con un `task_id`. Espone lo stato dei task e del sistema. |
| **Redis** | Message broker: una coda per modello, stato e risultati dei task, immagini in transito, elenco dei lavori in corso (per il recupero dai guasti), heartbeat dei worker. |
| **Manager vLLM** (uno per istanza: `large`, `small`) | Preleva le richieste dalle code dei propri modelli, avvia e ferma il processo vLLM del modello giusto, inoltra le richieste e scrive i risultati. |
| **Worker PyTorch** (istanza `contax`) | Serve i modelli di visione: carica e scarica i modelli in VRAM, raccoglie le richieste in lotti, esegue l'inferenza. |
| **Worker API esterne** (opzionale) | Inoltra le richieste dei modelli esterni al provider (Anthropic, OpenAI o compatibili) e restituisce la risposta nello stesso formato dei modelli locali. Non usa la GPU. |
| **GPU 0 partizionata con MIG** | Ogni worker vede **solo** la propria partizione: memoria e capacità di calcolo sono isolate in hardware. |

Il gateway e i worker **non comunicano mai direttamente**: si scambiano lavori e risultati solo tramite Redis. Questo permette di riavviare, aggiornare o aggiungere worker senza toccare il gateway e senza perdere le richieste in coda.

---

## 4. Infrastruttura GPU (MIG)

MIG (Multi-Instance GPU) è una funzione delle GPU NVIDIA A100 che divide fisicamente la scheda in istanze indipendenti, ciascuna con la propria memoria e i propri core. Per i processi è come avere GPU più piccole e separate.

| Istanza | Profilo MIG | VRAM | Servizio | Modelli |
|---|---|---|---|---|
| `large` | 3g.20gb | 20 GB | `aipool-llm-large` | Mistral-Nemo 12B, Qwen3.5 9B |
| `contax` | 2g.10gb | 10 GB | `aipool-vision` | YOLOv8l |
| `small` | 2g.10gb | 10 GB | `aipool-llm-small` | GLM-OCR, SmolVLM, nano-scraper |

- Il layout viene creato dallo script `scripts/setup_mig.sh`, rieseguito automaticamente **a ogni avvio del server** dal servizio `aipool-mig` (le istanze MIG non sopravvivono al riavvio).
- Gli identificativi delle istanze (UUID) cambiano a ogni ricreazione: lo script li scrive nel file `.env` e ogni servizio legge da lì la propria istanza.
- **Vincolo operativo:** le istanze MIG non si possono modificare mentre un qualsiasi processo usa la GPU 0, compresi processi esterni al pool.

---

## 5. Modelli serviti

| Nome API | Modello | Istanza | Motore | Note |
|---|---|---|---|---|
| `mistral_nemo` | Mistral-Nemo-Instruct-2407 (12B) | large | vLLM | quantizzazione fp8 per stare in 20 GB; contesto 8192 token |
| `qwen` | Qwen3.5-9B | large | vLLM | quantizzazione fp8; contesto 8192 token |
| `glm_ocr` | GLM-OCR (~0,9B) | small | vLLM | OCR di testo, formule e tabelle; richiede vLLM nightly |
| `smallvlm` | SmolVLM-500M-Instruct | small | vLLM | modello visione-linguaggio leggero |
| `nano_scraper` | Qwen2.5-0.5B-Instruct + adapter LoRA | small | vLLM | adapter `markuz89/nano-scraper-qwen2.5-0.5b-lora` |
| `yolo` | YOLOv8l | contax | PyTorch | rilevamento oggetti, batch fino a 16 immagini |
| `ppocr` | PP-OCRv6 medium (det + rec) | — | — | **escluso dal pool**: attualmente gira sulle V100 |

Su ogni istanza vLLM è caricato **un modello alla volta**: i modelli della stessa istanza si alternano in base alle richieste (§7). I pesi stanno in `/mnt/models` sul server.

### 5.1 Modelli esterni (opzionali)

Oltre ai modelli locali, il pool può inoltrare richieste a **modelli di provider esterni** mantenendo **la stessa API**: l'applicazione chiama `/llm/{nome}` come per un modello locale, la richiesta passa dalle stesse code e il risultato ha lo stesso formato. Così si possono aggiungere modelli più capaci, o coprire picchi di carico, senza modificare le applicazioni.

| Provider | Integrazione | Esempio di modello |
|---|---|---|
| Anthropic (Claude) | SDK ufficiale Anthropic; la richiesta viene convertita automaticamente nel formato Claude e la risposta riportata al formato del pool | `claude-opus-5-5` |
| OpenAI (GPT) e provider compatibili | chiamata diretta all'endpoint compatibile OpenAI configurato (`base_url`) | a scelta, da configurazione |

- Un modello esterno si attiva **solo da configurazione**: una voce `engine: external` nel config e la chiave API nel file `.secrets` del server. Senza configurazione non parte nessuna chiamata verso l'esterno.
- Le richieste vengono eseguite dal servizio `aipool-external`, che **non usa la GPU**: fino a 8 richieste in parallelo per modello (configurabile).
- Per Claude è attivo il **fallback lato server**: se il modello rifiuta una richiesta per motivi di sicurezza, l'API la riesegue su un modello adatto; se la rifiutano tutti, il task fallisce con un messaggio esplicito.
- Differenze per le applicazioni: verso Claude i parametri `temperature`/`top_p` vengono ignorati (non supportati dai modelli attuali); chiamate a funzioni/strumenti (*tool calling*) e risposte in streaming non sono supportate dal pool.
- **Attenzione:** i dati inviati a un modello esterno escono dall'azienda e l'uso è a pagamento per token (§12).

---

## 6. Flusso di una richiesta e API

![Ciclo di vita di una richiesta](img/flusso_richiesta.svg)

Tutte le operazioni sono **asincrone**: l'applicazione invia la richiesta, riceve subito un `task_id` e legge il risultato quando è pronto. In questo modo nessuna applicazione resta bloccata se la GPU è occupata o se un modello deve ancora caricarsi.

| Metodo | Percorso | Funzione |
|---|---|---|
| `POST` | `/llm/{modello}` | Richiesta a un modello linguistico, locale (vLLM) o esterno (§5.1). Corpo in formato OpenAI chat completions (testo, ed eventualmente immagini per `glm_ocr`, `smallvlm` e i modelli esterni che le supportano). |
| `POST` | `/vision/{modello}` | Invio di un'immagine (multipart, max 20 MB) a `yolo`. |
| `GET` | `/tasks/{task_id}` | Stato (`queued`, `running`, `done`, `failed`) e risultato. |
| `GET` | `/status` | Versione, modello caricato in ogni istanza, VRAM libera, lunghezza delle code. |
| `GET` | `/docs` | Documentazione interattiva generata automaticamente. |

Risposte di errore: `404` modello o task sconosciuto, `413` file troppo grande, `429` coda piena. Il formato dettagliato delle richieste e dei risultati, con un client Python di riferimento, è in `docs/INTEGRATION.md`.

---

## 7. Gestione delle code e scheduling

![Gestione delle code e della VRAM](img/scheduling.svg)

### 7.1 Code

- **Una coda per modello** su Redis, in ordine di arrivo (FIFO).
- **Limite di 1000 richieste** per coda: oltre, il gateway risponde `429` invece di accumulare lavoro senza fine.
- Stato, risultati e immagini **scadono dopo 1 ora**.

### 7.2 Modelli linguistici (manager vLLM)

Ogni manager tiene caricato **un solo modello** nella propria istanza e decide quando cambiarlo:

1. Serve le richieste del modello attivo, fino a **32 in parallelo** (vLLM le raggruppa internamente).
2. Quando il modello attivo non ha più richieste e un altro modello è in coda, **cambia modello**: ferma vLLM, attende che la VRAM sia libera, avvia il nuovo (30-60 secondi).
3. **Anti-attesa infinita:** se un altro modello aspetta più di `max_wait_s` (60 s), il manager smette di accettare nuovo lavoro per il modello attivo, completa quello in corso e cambia.
4. Tra più modelli in attesa sceglie quello con la richiesta più vecchia.
5. Il modello **resta caricato anche quando è inattivo**: viene fermato solo quando l'istanza serve a un altro modello. Una richiesta che arriva dopo qualche minuto riceve quindi risposta senza attendere il caricamento. Per singoli modelli si può riattivare lo scarico per inattività (`idle_timeout_s`).
6. Se un modello non riesce ad avviarsi, le sue richieste in coda vengono chiuse subito con l'errore, invece di riprovare all'infinito.

### 7.3 Modelli di visione (worker PyTorch)

1. **Scelta della coda:** privilegia il modello già in VRAM (evita caricamenti inutili), ma dopo 20 lotti consecutivi cede il turno a un altro modello in attesa.
2. **Pool VRAM:** se il modello non è caricato e la memoria non basta, scarica il modello **usato meno di recente** (LRU) e carica quello richiesto.
3. **Micro-batching:** raccoglie fino a N richieste (16 per YOLO) entro **100 ms** e le elabora come **un unico tensore**, cioè un solo passaggio sulla GPU per tutto il lotto. Se il lotto è già pieno parte subito.
4. Un modello resta in VRAM finché la memoria non serve a un altro modello.

### 7.4 Modelli esterni

Usano le stesse code dei modelli locali. Il worker `aipool-external` non ha cambi di modello né VRAM da gestire: preleva le richieste di ogni modello esterno fino al limite di parallelismo configurato (`max_concurrency`, 8 di default) e le inoltra al provider.

### 7.5 Parametri principali

Tutti i parametri sono in `config/models_config.yaml` e si cambiano senza modificare il codice.

| Parametro | Valore attuale | Effetto |
|---|---|---|
| `max_queue_len` | 1000 | lunghezza massima di ogni coda |
| `max_wait_s` | 60 s | attesa oltre la quale si forza il cambio di modello |
| `idle_timeout_s` | non impostato | se impostato, scarica il modello dopo quel tempo di inattività; senza, il modello resta caricato fino al cambio |
| `batch.max_size` / `max_wait_ms` | 16 immagini, 100 ms | dimensione e attesa dei micro-batch |
| `vllm_gpu_memory_utilization` | 0,90 (large), 0,85 (small) | quota di VRAM dell'istanza assegnata a vLLM |
| `torch_cap_gb` | 9 GB (contax) | tetto di memoria del worker PyTorch |
| `external.max_concurrency` | 8 | richieste in parallelo verso un provider esterno, per modello |

---

## 8. Gestione della VRAM e della frammentazione

- **Isolamento tra istanze:** grazie a MIG, la memoria di un'istanza non può essere sottratta da un'altra.
- **Modelli linguistici:** vLLM gira come processo separato. Per scaricare un modello il processo viene terminato, che è il modo più sicuro per restituire **tutta** la memoria alla GPU. Prima di avviare il modello successivo il manager verifica che la memoria sia davvero tornata libera.
- **Modelli di visione:** lo scarico segue una sequenza precisa (rilascio dei riferimenti, garbage collection, sincronizzazione GPU, svuotamento della cache, secondo passaggio), e poi **verifica** che la memoria allocata sia tornata al valore atteso. L'allocatore di PyTorch è configurato per ridurre la frammentazione (`expandable_segments`).
- **Rete di sicurezza:** se dopo uno scarico la memoria non torna al valore atteso, il worker rimette in coda i lavori in corso ed esce; `systemd` lo riavvia pulito.
- **Memoria esaurita (OOM) durante un lotto:** il worker libera la cache, scarica gli altri modelli e riprova con il lotto dimezzato.

---

## 9. Affidabilità

| Situazione | Comportamento |
|---|---|
| Un servizio si blocca o termina | `systemd` lo riavvia dopo 5 secondi |
| Un worker muore durante un lavoro | Al riavvio i lavori segnati come in corso tornano in coda |
| Un modello non parte | Le sue richieste falliscono subito con un messaggio d'errore chiaro |
| Riavvio del server | `aipool-mig` ricrea le partizioni GPU, poi partono i servizi |
| Worker non più attivo | Il suo heartbeat scade in 15 secondi e sparisce da `/status` |
| Provider esterno non raggiungibile, chiave mancante o limite di richieste | Il task fallisce con un messaggio chiaro; i modelli locali non sono toccati |

**Garanzie e limiti**

- La consegna è **almeno una volta**: un lavoro interrotto da un guasto può essere eseguito una seconda volta.
- Non ci sono ripetizioni automatiche: un task `failed` resta tale e l'applicazione decide se rimandarlo.
- Non ci sono priorità né cancellazione di un task già in coda.
- La durata dei dati in coda dipende dalla persistenza configurata in Redis.

---

## 10. Scelte tecnologiche

| Tecnologia | Motivo della scelta |
|---|---|
| **FastAPI** | API asincrona: il gateway non si blocca mentre i modelli lavorano. Validazione e documentazione automatiche. |
| **Redis** | Broker semplice e veloce, condiviso da tutti i processi; liste per le code e scadenza automatica dei dati. |
| **vLLM** | Motore di riferimento per servire LLM: batching continuo, gestione efficiente della memoria, API compatibile OpenAI (facile da integrare nelle app). |
| **PyTorch** | Controllo diretto su caricamento, scarico e batching dei modelli di visione, non ottenibile con un server di modelli generico. |
| **NVIDIA MIG** | Isolamento in hardware tra i gruppi di modelli: prevedibilità e nessuna interferenza. |
| **systemd** | Avvio, riavvio automatico e log centralizzati senza introdurre Docker. |
| **Ambienti Python separati** | vLLM e PyTorch richiedono versioni diverse delle stesse librerie: tenerli separati evita conflitti. |
| **Configurazione YAML** | Modelli, percorsi, istanze e parametri in un unico file, validato all'avvio. |
| **SDK Anthropic** | Integrazione ufficiale con i modelli Claude per i modelli esterni. |

---

## 11. Installazione e operatività

### 11.1 Servizi

| Servizio | Contenuto |
|---|---|
| `aipool-mig` | crea le partizioni GPU all'avvio del server |
| `aipool-gateway` | API sulla porta 8080 |
| `aipool-llm-large` | manager vLLM dell'istanza large |
| `aipool-llm-small` | manager vLLM dell'istanza small |
| `aipool-vision` | worker PyTorch dell'istanza contax |
| `aipool-external` | worker dei modelli esterni (resta inattivo se non ne è configurato nessuno) |

### 11.2 Installazione (una tantum)

```bash
sudo apt install redis-server          # Redis >= 6.2
./scripts/setup_venvs.sh               # ambienti Python: gateway, llm, vision
sudo ./scripts/install_services.sh     # crea e avvia i servizi systemd
```

### 11.3 Procedure ricorrenti

| Operazione | Procedura |
|---|---|
| Modificare modelli o parametri | modificare `config/models_config.yaml`, validarlo, riavviare i servizi |
| Cambiare il layout MIG | fermare i servizi del pool e **qualsiasi altro processo sulla GPU 0**, aggiornare `setup_mig.sh`, rieseguirlo, riavviare i servizi |
| Aggiungere un modello vLLM | scaricare i pesi in `/mnt/models`, aggiungere la voce nel config, riavviare il manager dell'istanza |
| Attivare un modello esterno | inserire la chiave in `.secrets` (permessi 600), aggiungere la voce `engine: external` nel config, riavviare `aipool-gateway` e `aipool-external` |

### 11.4 Monitoraggio e diagnosi

Il comando `aipool` (in `scripts/aipool`) raccoglie gli strumenti di diagnosi:

| Comando | Uso |
|---|---|
| `aipool status` | servizi, modello caricato per istanza, code, controllo delle istanze MIG |
| `aipool logs [servizio] -f` | log di tutti i servizi uniti, con errori evidenziati e traceback compattati |
| `aipool errors` | solo gli errori |
| `aipool task <id>` | stato e risultato di un singolo task |
| `aipool test <modello>` | prova completa con tempi; `--demo-image` genera un'immagine di prova per l'OCR |

---

## 12. Sicurezza

- L'API **non ha autenticazione**. L'accesso è limitato dal firewall alla sola macchina client (`192.168.2.231`, porta 8080).
- Redis e i processi vLLM ascoltano **solo in locale** (`127.0.0.1`) e non sono raggiungibili dalla rete.
- Raccomandazione: aggiungere una chiave API al gateway prima di aprire l'accesso ad altre macchine o reti.
- **Modelli esterni:** i dati delle richieste (testi, immagini) vengono inviati al provider e **lasciano l'infrastruttura aziendale**. Prima di attivarli va verificato quali dati vi possono essere inviati (riservatezza, GDPR, contratti con il provider). L'uso è fatturato dal provider in base ai token.
- Le chiavi dei provider stanno solo nel file `.secrets` del server (escluso dal versionamento) e non sono mai inviate alle applicazioni.
- Per gli aspetti di sicurezza dell'orchestrazione proposta (testo contenuto nelle immagini, controlli di moderazione, uso dei modelli esterni da parte dell'agente) vedi §13.7.

---

## 13. Evoluzione proposta: orchestrazione dei modelli

> **Aggiornamento (branch `xai-proto`):** il pool **non** orchestra: niente `/agent`, strumenti o agenti. Fa solo due cose, la
> classificazione del tipo di richiesta (`POST /classify`, con simple-jev) e la moderazione (`POST /moderate`); la logica dei compiti
> a piu' passi sta nelle applicazioni. Le parti sull'orchestratore restano come storia della discussione.
>
> **Stato: proposta in discussione, non implementata.** Questa sezione descrive la direzione concordata finora. Le scelte ancora aperte sono raccolte in §13.9. Il resto del documento descrive il sistema in esercizio.

### 13.1 Obiettivo

Oggi è l'applicazione a scegliere il modello (`/llm/{modello}`, `/vision/{modello}`). L'obiettivo è aggiungere un **punto di ingresso unico**, `/agent`, in cui il pool interpreta la richiesta e decide da solo come servirla:

- **risponde direttamente** con un modello di chat;
- **esegue una pipeline predefinita** (uno o più modelli in sequenza o in parallelo);
- **delega a un agente** che combina più modelli in modo libero, anche in parallelo (approccio *Mixture of Agents*).

Gli endpoint attuali **restano invariati**: chi sa già quale modello usare continua a chiamarlo direttamente.

### 13.2 Livelli di decisione

| Livello | Cosa fa | Costo |
|---|---|---|
| **0. Regole** | Casi ovvi e policy: modello indicato esplicitamente, immagine senza testo → pipeline predefinita, divieto di modelli esterni per certi dati | nullo |
| **1. Router** (*intent classifier*) | Un LLM legge la richiesta e sceglie la strada: `chat`, `pipeline` o `agent` | ~100-300 ms |
| **2. Esecuzione** | Pipeline o agente che mettono in coda i sotto-task sui modelli del pool, con le code e i worker esistenti | dipende dai modelli usati |

**Il router non guarda l'immagine.** L'intento è espresso nel testo ("estrai il testo...", "verifica che non ci sia nudità..."). Il router riceve quindi il testo dell'utente e i **metadati** degli allegati (numero, formato, dimensioni), non i pixel. Questo ha tre vantaggi:

- può essere un LLM piccolo e solo testuale, quindi veloce;
- il testo eventualmente contenuto nell'immagine non può influenzare la scelta del percorso;
- un'immagine senza testo segue una pipeline predefinita configurabile.

**Decisioni possibili.** L'output del router è JSON vincolato a uno schema (structured outputs di vLLM), quindi sempre valido. Le pipeline ammesse sono generate dal catalogo (§13.3).

| Decisione | Quando | Chi esegue |
|---|---|---|
| `chat` | domanda generica, nessun lavoro sugli allegati | modello di chat (Qwen / Mistral) |
| `pipeline` | il compito corrisponde a una pipeline del catalogo, anche di un solo passo | esecutore di pipeline: deterministico e testabile |
| `agent` | compito aperto o a più passi non coperto dal catalogo, oppure confidenza del router bassa | orchestratore con i modelli del pool come strumenti (§13.4) |

Esempi:

| Richiesta | Decisione del router |
|---|---|
| "Estrai il testo da questa immagine" + immagine | `{"decision": "pipeline", "pipeline": "ocr"}` |
| "Controlla che non ci sia nudità e che il testo sia collegato all'immagine" + immagine + testo | `{"decision": "pipeline", "pipeline": "verifica_contenuto", "params": {"criteri": [{"tipo": "nudita"}, {"tipo": "connessione_testo_immagine"}]}}` |
| "Spiegami la differenza tra fp8 e int8" | `{"decision": "chat"}` |

**Scelta del modello router, in due tempi:**

1. **Subito:** il router è lo stesso Qwen3.5-9B dell'orchestratore, con ragionamento esteso disattivato e output vincolato. È già sempre in VRAM (§13.5), è preciso senza addestramento e ogni decisione viene registrata.
2. **Con 1-2 mila decisioni raccolte e verificate:** si addestra un adapter LoRA su un modello piccolo (0,5-1,5B, ad esempio la base Qwen2.5 già usata da nano-scraper) e lo si sostituisce al router, a parità di interfaccia. Il router piccolo deve restare **sempre in VRAM**, quindi va affiancato all'orchestratore e non messo su `small`, dove verrebbe scaricato per far posto agli altri modelli.

### 13.3 Pipeline e controlli da catalogo

Le pipeline sono descritte in un file di configurazione (`config/pipelines.yaml`). Per aggiungere un caso d'uso servono una voce, un prompt e qualche esempio di test, senza modificare il codice. La `description` di ogni pipeline è ciò che il router legge per scegliere.

```yaml
ocr:
  description: "Estrae il testo da un'immagine o da un documento"
  inputs: [image]
  steps:
    - { id: testo, model: glm_ocr, input: image }
  output: testo
```

**Pipeline di verifica a criteri.** La pipeline `verifica_contenuto` riceve dal router la **lista dei criteri** estratti dal testo ed esegue un controllo per ciascuno, in parallelo. I controlli appartengono a due famiglie, verificate con strumenti diversi:

| Famiglia | Esempi | Strumento | Motivo |
|---|---|---|---|
| **Policy / sicurezza** | nudità, violenza, armi | **classificatore dedicato** con soglia (candidati da valutare: classificatore NSFW ViT, NudeNet, ShieldGemma 2) | I modelli generici sono poco affidabili e poco ripetibili su questi temi. Un classificatore dà un punteggio stabile e una soglia tarabile. I candidati leggeri girano in PyTorch su `contax`, con il micro-batching esistente. |
| **Relazione semantica** | testo e immagine collegati o no, coerenti o no | (a) un modello visione-linguaggio che vede immagine e testo insieme; (b) descrizione dell'immagine + OCR, poi un LLM che giudica | Serve comprendere il significato. La (b) si può fare con i modelli attuali. Per la (a) SmolVLM-500M è probabilmente insufficiente e va valutato un modello più capace. |
| **Criterio libero** (`custom`) | qualsiasi criterio non presente nel catalogo | giudice LLM / VLM generico | copre i casi non previsti |

Ogni controllo restituisce **lo stesso formato**, così il client tratta tutti i criteri allo stesso modo:

```json
{"criterio": "nudita", "esito": "ok | violazione | incerto", "score": 0.04,
 "evidenze": "...", "modello": "nsfw_vit"}
```

L'esito `incerto` corrisponde a un punteggio nella fascia tra due soglie configurabili: è l'applicazione a decidere se mandarlo a revisione umana.

### 13.4 Agente e Mixture of Agents

**Agente.** Per i compiti non coperti dal catalogo, l'orchestratore (Qwen3.5-9B) vede i modelli del pool come **strumenti** (tool calling). Gli schemi degli strumenti si generano da `models_config.yaml`, a cui si aggiungono descrizione, tipo di input e costo. L'agente può concatenare modelli (OCR → riassunto) o lanciarli in parallelo. I limiti sono `max_steps`, un timeout complessivo e un budget per i modelli esterni.

**Mixture of Agents (MoA).** Più modelli generano risposte alla stessa richiesta e un modello aggregatore le fonde in una risposta migliore. È una **modalità opzionale** (`quality: "high"`), perché moltiplica latenza e consumo di 2-3 volte. Le varianti possibili sono due:

| Variante | Proposte | Note |
|---|---|---|
| **Self-MoA** | lo stesso Qwen, N proposte a temperature diverse in una sola chiamata | quasi gratuita grazie al batching di vLLM; in letteratura spesso pari o migliore del MoA misto |
| **MoA eterogeneo** | Qwen + Mistral (+ terzo LLM o modello esterno, se permesso) | richiede che i modelli siano **contemporaneamente in VRAM**, quindi richiede la GPU 1 (§13.5) |

Con la sola GPU 0 il MoA eterogeneo non si può fare in modo efficiente: Mistral e Qwen condividono l'istanza `large` e si alternerebbero con un cambio di modello ogni volta.

### 13.5 Uso della GPU 1

Con la sola GPU 0 l'orchestratore dovrebbe stare su `large`. Ogni chiamata a Mistral costringerebbe a scaricarlo e ricaricarlo (30-60 s per cambio). La proposta è quindi estendere il pool alla GPU 1 (si assume un'A100 40 GB, **da confermare**):

| GPU | Istanza | Profilo MIG | Modello | Note |
|---|---|---|---|---|
| 1 | `orch` | 4g.20gb | Qwen3.5-9B fp8 | **sempre in VRAM**: router, chat, agente, aggregazione MoA; ha più calcolo perché è sul percorso di ogni richiesta |
| 1 | `chat` | 3g.20gb | Mistral-Nemo 12B fp8 | **sempre in VRAM**: chat e proposte MoA |
| 0 | `large` | 3g.20gb | SmolVLM, oppure un terzo LLM per il MoA | **da decidere** |
| 0 | `contax` | 2g.10gb | YOLOv8l (+ classificatore NSFW) | invariata |
| 0 | `small` | 2g.10gb | GLM-OCR, nano-scraper | i cambi di modello restano solo qui |

Risultato: **nessun cambio di modello sui percorsi più frequenti** (router, chat, MoA).

**Fine-tuning che oggi occupa la GPU 1**, alternative:

| Opzione | Descrizione | Conseguenza |
|---|---|---|
| **A** | il fine-tuning si sposta altrove, la GPU 1 diventa del pool | layout completo della tabella sopra (scelta consigliata) |
| **B** | 4g.20gb all'orchestratore, 3g.20gb resta al fine-tuning | Mistral resta su `large` della GPU 0; SmolVLM continua ad alternarsi su `small` |
| **C** | condivisione nel tempo (fine-tuning di notte) | fragile: ogni passaggio richiede di ricreare le istanze MIG senza processi attivi sulla GPU |

### 13.6 Modifiche al software previste

| Area | Modifica |
|---|---|
| Gateway | nuovo endpoint `POST /agent` (messaggi in formato OpenAI, immagini incluse, più le opzioni `quality`, `allow_external`, `force_pipeline`); il risultato si legge con `GET /tasks/{id}` come oggi, insieme alla traccia delle decisioni |
| Nuovo servizio `aipool-orchestrator` | consuma la coda `/agent`: regole, router, esecutore di pipeline e agente; mette in coda i sotto-task sulle code esistenti |
| Configurazione | `config/pipelines.yaml` (pipeline e controlli); descrizioni degli strumenti in `models_config.yaml`; campo `gpu` per le istanze |
| Worker esistenti | segnale di completamento del task (`done:{task_id}` su Redis), così l'orchestratore attende senza interrogare continuamente: una riga per worker |
| Manager vLLM | parametri per il tool calling di Qwen; più avanti, un secondo processo vLLM piccolo (il router) accanto al modello principale |
| MIG | `setup_mig.sh` parametrico per GPU e layout; servizio `aipool-mig` anche per la GPU 1 |
| Tracciabilità | ogni task `/agent` registra decisione del router, passi eseguiti e tempi, utili per il debug e come dati per addestrare il router piccolo |

### 13.7 Sicurezza dell'orchestrazione

- Il router non riceve il contenuto delle immagini. I modelli che giudicano ricevono testo, OCR e descrizioni **come dati delimitati**, non come istruzioni, così un testo malevolo dentro un'immagine non ne altera il comportamento.
- Le immagini dei controlli di moderazione vengono elaborate **solo in locale**: è una regola di livello 0, non una scelta del router.
- L'agente usa i modelli esterni **solo se la richiesta lo consente** (`allow_external`) e se il modello esterno è configurato: valgono le avvertenze di §5.1 e §12.

### 13.8 Fasi

| Fase | Contenuto |
|---|---|
| **F1** | `/agent`, regole di livello 0, router con Qwen, catalogo delle pipeline (`ocr`, `verifica_contenuto` e prime pipeline reali), tracciabilità; set di 150-200 richieste etichettate per misurare la precisione del router |
| **F2** | agente con più passi e sotto-task in parallelo tra istanze diverse |
| **F3** | modalità MoA (Self-MoA, poi eterogeneo) ed escalation verso modelli esterni secondo policy |
| **F4** | router piccolo addestrato (LoRA) sulle decisioni raccolte, se la latenza del router lo richiede |

L'uso della GPU 1 (§13.5) è un prerequisito del MoA eterogeneo e consigliato già dalla F1.

### 13.9 Decisioni aperte

| Tema | Domanda |
|---|---|
| GPU 1 | modello della scheda; destinazione del fine-tuning (opzioni A / B / C) |
| Istanza `large` liberata | SmolVLM o terzo LLM per il MoA |
| Moderazione | è un caso d'uso principale? quali criteri servono (nudità, violenza, armi, dati personali visibili...)? set di immagini etichettate per scegliere il classificatore e tarare le soglie |
| Relazione testo-immagine | quale modello visione-linguaggio adottare per il giudizio diretto (§13.3, variante a) |
| Modelli esterni | l'agente può usarli di sua iniziativa o solo con consenso esplicito nella richiesta? |
| Requisiti | budget di latenza per una chat semplice; volumi attesi; serve lo streaming? |
| Casi d'uso | 10-20 richieste reali tipiche, per definire il catalogo delle pipeline e il set di test del router |

