# XAI: il nuovo AI pool (prototipo)

Versione: prototipo, branch `xai-proto` (codice al commit `28b0d8c`) · Data: 20 novembre 2026 · Server: zeus (192.168.4.2)

> **Stato: prototipo, non in esercizio.** Il pool XAI non è ancora avviato su zeus: l'abilitazione del MIG sulla GPU 1 e le unit systemd richiedono root. Quello che è descritto qui è stato scritto e provato con stadi finti, su CPU e (per la console) contro il pool storico. Ogni sezione dice cosa è stato provato e cosa no.

## 1. Sintesi

XAI è una **seconda istanza del pool**, indipendente da quella in esercizio (GPU 0, porta 8080, documento tecnico 1.4.1), pensata per la seconda A100 di zeus (GPU 1) in MIG. Non sostituisce il pool storico: lo affianca finché non è provato.

**Principio.** Il pool offre servizi senza stato e i mattoni di base (OCR, LLM, classificazione, moderazione). La **logica dei compiti** (sequenze di passi, strumenti, RAG) sta nelle applicazioni. Il pool non orchestra e non esegue strumenti: classifica le richieste e risponde.

**Cosa c'è di nuovo rispetto al pool storico**

| Funzione | Endpoint | Da dove viene |
|---|---|---|
| Classificazione del tipo di richiesta | `POST /classify` | nuovo, basato su simple-jev |
| Moderazione di testo e immagini | `POST /moderate` | cascata di `aiasm` portata nel pool |
| Tool calling su Qwen | `POST /llm/qwen` con `tools` | attivato con il parser `qwen3_coder`; il pool lo inoltra, non esegue gli strumenti |
| Console di prova (porta 9500) | fuori dal pool | applicazione di esempio: chat, OCR, moderazione, classificatore, spese per mese, ricerca web |

**Stato reale, in breve**

| Parte | Stato |
|---|---|
| Codice del pool (gateway, worker di moderazione, worker di classificazione, script) | scritto e committato; test con stadi finti passati |
| Modelli veri di moderazione (Naive Bayes, XLM-R, YOLO, NudeNet) | provati su CPU, stessi punteggi di aiasm |
| Classificatore simple-jev con Qwen3.5 | misurato su CPU con un dataset sintetico |
| Pool XAI in esecuzione sulla GPU 1 (MIG, unit systemd) | **non avviato**: serve root |
| Giudizio LLM e OCR della moderazione tramite le code del pool XAI | non provati dal vivo |
| Validazione del JSON in ingresso nel gateway, autenticazione | **non implementate** (vedi sezione 9) |
| Embedder e RAG nel pool | **non implementati** |
| Console XAI | in esecuzione su zeus, appoggiata al pool storico |

## 2. Differenze dal pool storico

| | Pool storico | XAI |
|---|---|---|
| GPU | 0 (A100 40 GB, MIG 3g.20gb + 2g.10gb + 2g.10gb) | 1 (A100 40 GB, MIG con lo stesso layout, nomi `LARGE`, `MODERA`, `SMALL`) |
| Gateway | porta 8080 | porta 8081 |
| Redis | database 0 | database 1 |
| Unit systemd | `aipool-*` | `xai-*` |
| Configurazione | `config/models_config.yaml` | `config/xai_models_config.yaml` |
| UUID MIG | `.env` | `.env.gpu1` |
| Engine | `vllm`, `torch`, `external` | in più `moderation` e `classifier` |
| Endpoint | `/llm`, `/vision`, `/tasks`, `/status` | in più `/classify` e `/moderate` |
| Script | fissi su GPU 0 | parametrici (`PREFIX`, `GPU_INDEX`, `GATEWAY_PORT`, `REDIS_URL`, `CONFIG`, `ENV_FILE`, `MIG_NAMES`, `SERVICES`) |

Le due istanze **non condividono nulla**: né code, né chiavi Redis, né file di ambiente, né unit. I venv `gateway` e `llm` di XAI sono però collegamenti simbolici a quelli del pool storico (per non duplicare circa 9,5 GB): un aggiornamento di quei venv colpisce entrambe le istanze.

## 3. Architettura

```
  Applicazioni (app, console :9500)
         |  HTTP
         v
  +--------------------- Gateway XAI :8081 ----------------------+
  |  /llm/{m}  /vision/{m}  /classify  /moderate  /tasks  /status |
  +------------------------------+--------------------------------+
                                 |  code Redis (database 1)
        +------------------------+-------------------------+
        v                        v                         v
   xai-llm-large           xai-llm-small             xai-moderation + xai-classifier
   MIG 3g.20gb             MIG 2g.10gb               MIG 2g.10gb (due processi, stessa fetta)
   qwen (vLLM, tools)      glm_ocr (vLLM)            moderazione (NB, XLM-R, YOLO, NudeNet)
                                                     classificatore (simple-jev)
```

**Flusso.** Il gateway valida (oggi in modo minimo), mette il task in una coda Redis e risponde `202 {task_id}`. Il worker del modello lo prende, lo esegue e scrive il risultato nel task. Il client legge `GET /tasks/{id}`. Un servizio del pool può chiamare gli altri modelli mettendo task nelle stesse code (`common/client.py`): la moderazione lo usa per il giudizio LLM e per l'OCR.

**Modelli e istanze (config `xai_models_config.yaml`)**

| Nome | Istanza | Engine | Modello | Note |
|---|---|---|---|---|
| `qwen` | large (3g.20gb) | vllm | Qwen3.5-9B, fp8, contesto 8192 | **provvisorio**: vedi sezione 13. Tool calling attivo (`qwen3_coder`) |
| `glm_ocr` | small (2g.10gb) | vllm | GLM-OCR | compito `Text Recognition:` |
| `moderazione` | modera (2g.10gb) | moderation | Naive Bayes, XLM-R, YOLO11n, NudeNet | file in `/home/lgrillo/models/moderazione` |
| `classificatore` | modera (2g.10gb) | classifier | Qwen3.5 con simple-jev | in config il 2B, provvisorio: vedi sezione 5 |

**Fetta condivisa.** Moderazione e classificatore stanno nella stessa fetta da 10 GB come **processi separati**. Il worker di moderazione non applica un tetto di VRAM (il campo `torch_cap_gb` della config è solo un promemoria del budget): la somma deve restare sotto i 10 GB. Con il 2B (4,3 GB di pesi) c'è spazio; **il 4B (8,8 GB di pesi) non entra** accanto alla moderazione.

## 4. API

Tutte le richieste sono asincrone: `POST` restituisce `202 {"task_id", "status": "queued"}`, e `GET /tasks/{task_id}` restituisce `{"status": queued|running|done|failed, "result" | "error"}`. I risultati restano un'ora.

**`POST /llm/{model}`.** Corpo in formato OpenAI chat completions. Per il tool calling si aggiunge `tools`: Qwen risponde con `choices[0].message.tool_calls` e **non esegue nulla**. `chat_template_kwargs: {"enable_thinking": false}` riduce la latenza (non vale per `mistral_nemo`).

**`POST /classify`** (JSON)

| Campo | Note |
|---|---|
| `text` | testo della richiesta (opzionale se ci sono allegati) |
| `attachments` | elenco di stringhe `tipo:formato`, es. `["img:jpg", "pdf"]`: **solo metadati, mai i pixel** |
| `labels` | opzionale: `{nome: descrizione}` (da 2 a 32 voci) al posto delle etichette della config |

Risultato: `classe`, `probabilita` per etichetta, `confidenza`, `margine`, `incerto` (booleano), `soglie`, `modello`, `ms`.

**`POST /moderate`** (multipart)

| Campo | Note |
|---|---|
| `text` | testo (opzionale) |
| `images` | uno o più file immagine (opzionale); serve almeno `text` o `images` |
| `options` | JSON: `giudice` (default `true`), `ocr` (default `true`), `restituisci_immagini` (default `false`) |

Risultato: `verdetto` (`approva`, `rifiuta`, `da_validare`, `riprova`), `motivo`, `dubbi`, `errori`, `nota` (frase italiana pronta per il cittadino), `testo` e `immagini[n].stages` con l'esito di ogni stadio. `riprova` è un errore tecnico (pool giù, stadio mancante, risposta del modello non valida): **non è un verdetto**.

**`POST /vision/{model}`, `GET /status`.** Come nel pool storico (`/status` riporta modelli caricati, VRAM e lunghezza delle code).

## 5. Classificazione delle richieste

**Cosa fa.** Dice che tipo di richiesta è, con le probabilità per ogni tipo. Non esegue nulla: cosa fare della classe lo decide l'applicazione.

**Come funziona simple-jev.** simple-jev (featherless-ai, licenza Apache-2.0, fissato al commit `26bedad`) trasforma un modello aperto in un classificatore: non genera testo, legge i **logit del prossimo token** per le etichette ammesse e restituisce una distribuzione. Si usa con una domanda `choice` le cui candidate (con una descrizione ciascuna) sono i tipi di richiesta. Gira con Hugging Face Transformers (non vLLM), elabora in serie, richiede Python 3.12 e `transformers` 5.x, quindi ha un **venv dedicato**. Il server non ha autenticazione: il worker lo avvia come processo figlio su `127.0.0.1`. Gli autori avvertono che le probabilità **non sono calibrate**.

**Etichette di default** (nella config): `chat`, `ocr`, `moderazione`, `tool_call`. L'etichetta `agent` è stata **disattivata**: i compiti a più passi li scompone l'app. Le richieste `agent` restano nel dataset come riferimento (split `escluso`).

**Incerto.** `incerto` scatta se la probabilità massima è sotto `soglia_confidenza` (0,5) o se la distanza fra prima e seconda etichetta è sotto `soglia_margine` (0,15). **Sono valori segnaposto, non tarati.**

**Misure.** Tutte su **CPU**, sul dataset sintetico, sul set di sviluppo. Non sono numeri di produzione.

| Prova | Modello | Una passata | Media su 4 rotazioni delle etichette |
|---|---|---|---|
| 4 classi con `agent`, 40 richieste | Qwen3.5-0,8B | 57,5% | 70,0% |
| stessa | Qwen3.5-2B | 72,5% | 80,0% |
| stessa | Qwen3.5-4B | 92,5% | non completata |
| 4 classi con `tool_call`, 40 richieste | Qwen3.5-4B, policy `baseline` | 97,5% | non misurata |
| stessa | Qwen3.5-4B, policy `shared_examples_binary` | 100% | non misurata |

- Con `tool_call` unita a `chat`, entrambe le prove del 4B danno 100%.
- **Bias di posizione.** I modelli piccoli tendono a scegliere la **prima etichetta** della lista: con un'istruzione inclinata verso `chat` e `chat` per prima, il 0,8B classificava 111 richieste su 123 come `chat` (38%); invertendo l'ordine vinceva l'etichetta messa per prima. Il rimedio (media su rotazioni cicliche dell'ordine) costa N passate.
- Latenza su CPU, con tre server in parallelo: circa 15 s per richiesta con il 4B `baseline` e 28 s con `shared_examples_binary`. Non è rappresentativa della GPU, dove non è stata misurata.

**Limiti dei dati.** Il dataset (201 richieste in `data/router/`) è **sintetico**, scritto a mano da Claude e **non rivisto**: 13 righe sono marcate `ambiguo`. Le misure usano 40 richieste (10 per classe) del set di sviluppo; il set di test (40 richieste) non è stato toccato. Quasi tutta la `chat` e la `tool_call` sono solo testo, mentre OCR e moderazione hanno quasi sempre allegati: la classe si distingue in parte dalla presenza dell'allegato.

**Decisione aperta: la classe `tool_call`.** Una proposta è di toglierla e lasciare che Qwen, a cui l'app passa gli strumenti veri, decida se chiamarne uno. Il vantaggio è che il confine chat/tool_call, il più difficile da classificare, sparisce, e Qwen decide guardando le funzioni reali. Le 36 richieste `tool_call` diventerebbero `chat`. Va ancora decisa.

## 6. Moderazione

Portata da `aiasm` nel pool (`src/aipool/moderation/`). Accetta **testo, immagini o entrambi**.

**Cascata** (ordinata per costo; il primo rifiuto ferma quel contenuto):

| Contenuto | Stadi |
|---|---|
| Testo | regole (bestemmie, telefono ed email, parole con lettere e cifre) -> Naive Bayes -> XLM-R -> giudizio LLM |
| Immagine | YOLO e NudeNet (nudità esplicita = rifiuto; persone e veicoli sfocati) -> giudizio LLM sull'immagine già sanificata -> OCR (`glm_ocr`) e stesse regole del testo sul testo letto |

- **Giudizio LLM** (`judge_model`, default `qwen`): blocca solo ciò che non si può pubblicare (sesso, religione, odio, politica, violenza, dati personali, spam), con esito `ok`, `dubbio` o `blocca`. Il dubbio va a un operatore. Il motivo scritto dal modello resta nel risultato ma **non** nella nota al cittadino, che usa frasi fisse.
- Con il giudizio attivo la banda di dubbio di Naive Bayes e XLM-R è spenta (con `{"giudice": false}` torna accesa, 0,7 e 0,8).
- Se il testo è rifiutato, le immagini non si elaborano. Un errore tecnico (pool giù, risposta non valida) dà `riprova`, mai approvazione.
- **Non portato da aiasm**: la coerenza foto-testo (SmolVLM) e la coerenza risposta-domanda.

**Provato.** 8 test con stadi finti. I modelli veri su CPU (Naive Bayes, XLM-R, YOLO, NudeNet) danno gli stessi punteggi di aiasm (es. 0,59 su "un bel tramonto sul mare"). Il Naive Bayes di aiasm referenzia il modulo `naive_bayes`: un alias di compatibilità lo fa caricare senza riaddestrare. **Non provati dal vivo** giudizio LLM e OCR passando dalle code del pool XAI. Nel giudizio sulle immagini le foto vengono ridotte a 896 px sul lato lungo per non superare il contesto di 8192 token del modello.

## 7. Tool calling e logica nelle applicazioni

**Ciclo standard** (lo esegue l'applicazione):

1. L'app chiama `POST /classify` con testo e metadati degli allegati.
2. Per una chat, chiama `/llm/qwen` con `messages` e `tools`. Qwen risponde con una risposta normale oppure con `tool_calls` (nome e argomenti).
3. L'app esegue la funzione, aggiunge il risultato come messaggio `tool` e richiama `/llm/qwen`: Qwen scrive la risposta finale.

Per il pool sono due richieste di chat qualunque. Il parser `qwen3_coder` è già nella config di `qwen`; non è invece attivo sul pool storico.

**Esempio di flusso a più passi lato app: totale speso per mese** (implementato nella console, vedi sezione 10)

| Passo | Dove | Come |
|---|---|---|
| Pagine | app | PDF (testo nativo + immagine) e immagini |
| OCR | pool | `glm_ocr` sulle pagine senza testo nativo, in parallelo |
| Estrazione | pool | LLM con **schema JSON vincolato**: copia i valori come stampati, con l'etichetta originale e la riga di provenienza |
| Controlli | app (codice) | importi e mesi tipizzati; imponibile + IVA = totale (tolleranza 0,02) |
| Somma | app (codice) | per mese e valuta, in `Decimal` |
| Descrizione | pool | LLM racconta i totali già calcolati, senza ricalcolarli |

L'aritmetica non la fa mai il modello. I documenti con totale, mese o valuta non determinabili finiscono tra gli "esclusi" con il motivo.

**Strade possibili per l'estrazione, da confrontare** (non misurate): A) OCR e poi LLM con schema; B) un modello multimodale legge l'immagine e produce lo schema; C) immagine e testo dell'OCR insieme, con confronto. Il confronto va fatto su documenti reali anonimizzati.

## 8. Documenti e RAG (proposta)

Non implementato. Raccomandazioni:

- **Estrazione**: PDF con testo, estrazione diretta; scansioni e immagini, OCR (`glm_ocr`).
- **Prima di fare RAG**, valutare il contesto lungo: per pochi documenti brevi si mettono nel prompt. Il limite attuale è 8192 token, cioè poche pagine; alzarlo sulla fetta `large` richiede una misura della memoria della cache.
- **RAG**: chunking per pagina o paragrafo (300-500 token con sovrapposizione), un **embedder multilingue** (modello nuovo da aggiungere al pool, engine `embedding`), ricerca per similarità **in memoria** (per poche centinaia di chunk non serve un database vettoriale), prompt con chunk delimitati e citazioni.
- **Dove sta la logica**: nell'app. Il pool offre `ocr`, `embed` (da aggiungere) e `chat`.
- **Stato**: la chat resta senza stato; l'app tiene l'indice (o lo ricalcola). Un `/rag` nel pool con indice firmato (HMAC) è un'opzione solo se più app lo vogliono.

## 9. Sicurezza

**Cosa è vero oggi, verificato nel codice**

- Il gateway accetta qualunque JSON per `/llm/{model}` e il manager lo inoltra a vLLM così com'è (cambiano solo `model` e `stream`): **nessuna validazione**.
- Con `image_url` e un indirizzo `http(s)`, vLLM **scarica l'immagine dal server**. `allowed_media_domains` non è impostato, quindi vale qualunque dominio, compresa la rete interna (**SSRF**).
- Parametri costosi o delicati (`max_tokens`, `n`, `tools`, `chat_template_kwargs`) passano senza limiti.
- Il prompt completo, documenti compresi, resta nel task su Redis per un'ora: il payload non viene cancellato dopo l'uso.
- **Nessuna autenticazione** sul gateway (già indicato nella guida del pool storico).

**Validatore del gateway da implementare**

| Rischio | Contromisura |
|---|---|
| SSRF da `image_url` | solo `data:` base64, con limiti di byte e pixel; in più `--allowed-media-domains` vuoto in vLLM |
| Campi e parametri arbitrari | lista di campi ammessi, il resto scartato; tetto a `max_tokens`, `n=1`, niente `stream`, limiti su `tools` e `response_format` |
| Ruoli e struttura | solo `system` (uno, in testa), `user`, `assistant`, `tool`; contenuti solo testo e immagini; limiti a messaggi e caratteri |
| Prompt in chiaro su Redis | cancellare il payload quando il worker lo prende, TTL breve del risultato, nessun contenuto nei log |
| Mescolanza fra client | `cache_salt` per client (vLLM lo supporta) |
| Accesso | chiave API per client e limiti di frequenza |

La console applica già un sottoinsieme di queste regole lato app (ruoli ammessi, solo immagini `data:`, limiti di dimensione), ma **non sostituisce** il validatore nel gateway.

**Cosa il pool non può garantire (contratto con le app)**

- Il pool non distingue l'utente finale dall'app. Il testo non fidato (messaggi dell'utente, testo dei documenti, risultati degli strumenti) deve stare nel ruolo `user` e non nel `system`. Turni `assistant` arrivati da un browser non vanno inoltrati.
- **Iniezione indiretta**: un documento o una pagina web può contenere istruzioni. I contenuti esterni vanno delimitati come dati, e nei turni di RAG non vanno abilitati strumenti con effetti collaterali (mail, scritture) senza conferma.
- Le richieste ai **modelli esterni** (Claude, GPT) e la **ricerca web** fanno uscire dati dall'azienda.

## 10. Console XAI (porta 9500)

Applicazione di esempio e di prova, **lato app**: la chat è senza stato sul server (il browser manda l'intera conversazione a ogni messaggio), nessun documento viene salvato.

**Accesso.** Gira su zeus, in ascolto solo su `127.0.0.1:9500`. Dal Mac si raggiunge con un tunnel: `ssh -N -L 9500:127.0.0.1:9500 -J lgrillo@nobile.sebyone.it lgrillo@192.168.4.2 -i ~/.ssh/mac`. Poi http://localhost:9500. Si avvia e si ferma con `~/xai_pool/avvia_console.sh` e `~/xai_pool/ferma_console.sh`.

**Funzioni**

| Scheda | Cosa fa |
|---|---|
| Chat | modello a scelta; allegati (immagini e PDF); "instrada automaticamente" usa il classificatore e sceglie fra chat, OCR e moderazione; casella "cerca nel web" |
| OCR | testo di immagini e PDF (testo nativo se c'è, altrimenti OCR) |
| Moderazione | testo e/o immagini |
| Classificatore | probabilità per tipo di richiesta |
| Spese per mese | la pipeline della sezione 7, con i passi visibili e i dati di ogni passo espandibili |

**Backend.** `XCONSOLE_POOL` (default il pool storico, `http://127.0.0.1:8080`). Quando XAI sarà in esecuzione basta puntarla a `http://127.0.0.1:8081`. Se il pool non espone `/classify` o `/moderate`, la console usa un **ripiego esplicito**: classificazione con un LLM a output vincolato (senza probabilità) e solo giudizio LLM per la moderazione (senza regole, Naive Bayes, XLM-R, YOLO). Il risultato dice sempre quale metodo è stato usato.

**Ricerca web.** Lo strumento `cerca_web` è eseguito dalla console: a ogni passo il modello sceglie, con output vincolato a uno schema JSON, fra `rispondi` e `cerca_web`; i risultati rientrano come **dato delimitato**. Massimo 3 ricerche per richiesta, nessuna query ripetuta, risultati ripuliti (solo link `http(s)`, lunghezze limitate), e se la ricerca fallisce il modello viene avvisato. La casella è spenta di default perché **il testo della query esce dall'azienda**. Il motore predefinito è la libreria `ddgs` (Bing, Google, Yahoo senza chiave): funziona ma è scraping di motori di ricerca e può smettere di funzionare. Alternative previste: SearXNG (`SEARXNG_URL`) o l'API di Brave (`BRAVE_API_KEY`), scelte con `XCONSOLE_SEARCH`.

**Limiti.** Fino a 8 pagine per documento, testo tagliato a 9000 caratteri per documento (contesto di 8192 token), 20 MB per file. Il primo uso di un modello non caricato sul pool storico fa **cambiare modello** sulla fetta (circa un minuto) e può rallentare le altre applicazioni.

## 11. Messa in opera

**Cosa c'è su zeus oggi** (nessuna GPU in uso da XAI: GPU 1 a 0 MiB, MIG disabilitato)

| Cosa | Dove |
|---|---|
| Codice | `~/xai_pool` (estratto dal branch, non è un repository git) |
| Venv | `~/xai_pool/venv`: `moderation`, `jev`, `console`; `gateway` e `llm` sono collegamenti ai venv del pool storico |
| Modelli di moderazione | `/home/lgrillo/models/moderazione` (`nb_model.joblib`, `yolo11n.pt`, `xlmr-toxicity/`) |
| Modelli del classificatore | `/home/lgrillo/models/classificatore` (`qwen3.5-0.8b`, `qwen3.5-2b`); il 4B è in `/home/lgrillo/models/qwen3.5-4b` |
| simple-jev | `~/xai_pool/vendor/simple-jev`, commit `26bedad` |
| Console | in esecuzione su `127.0.0.1:9500` |

**Per avviare il pool XAI (richiede root)**, dalla cartella `~/xai_pool`, con la GPU 1 senza processi:

```
sudo RUN_USER=lgrillo PREFIX=xai GPU_INDEX=1 GATEWAY_PORT=8081 \
     REDIS_URL=redis://127.0.0.1:6379/1 \
     CONFIG=$PWD/config/xai_models_config.yaml ENV_FILE=$PWD/.env.gpu1 \
     MIG_NAMES="LARGE MODERA SMALL" \
     SERVICES="gateway llm-large llm-small moderation classifier" \
     scripts/install_services.sh
```

`DRY_RUN=1 UNIT_DIR=/tmp/units` genera le unit senza installarle. L'abilitazione del MIG può richiedere un reset della GPU 1, e il layout MIG non è mai stato provato su hardware (come lo script storico). Dopo l'avvio: `curl http://127.0.0.1:8081/status`, poi `XCONSOLE_POOL=http://127.0.0.1:8081` sulla console. **Per tornare indietro**: `systemctl disable --now xai-*`; il pool storico non viene toccato.

## 12. Test e misure

| File | Cosa verifica | Test |
|---|---|---|
| `tests/test_moderation.py` | cascata con stadi finti: regole, giudizio, dubbio, immagini, nudità, errori tecnici | 8 |
| `tests/test_classifier.py` | funzioni pure, soglie, percorso `/classify` -> Redis -> worker con un simple-jev finto | 3 |
| `tests/test_gateway_worker.py` | percorso `/moderate` -> Redis -> worker, su un Redis di prova | 1 scenario |
| `apps/tests/test_validazione.py` | importi, mesi, controlli, aggregazione | 4 |
| `apps/tests/test_console.py` | pipeline spese (immagini, PDF, testo nativo), validazione dei messaggi, endpoint, SSE | 7 |
| `apps/tests/test_strumenti.py` | ciclo di ricerca web con modello e motore finti | 7 |
| `tests/valuta_router.py` | misura accuratezza, confusione, calibrazione e latenza del classificatore | script |

**Non coperto**: la GPU e il MIG, l'avvio delle unit, il giudizio LLM e l'OCR sul pool XAI dal vivo, le prestazioni su GPU, l'interfaccia della console cliccata in un browser (è stata controllata solo la sintassi e le API).

## 13. Decisioni aperte e prossimi passi

1. **Avviare il pool XAI**: servono root per il MIG sulla GPU 1 e per le unit systemd (comando in sezione 11).
2. **Modello LLM.** "Qwen3.8 8B" **non esiste**: le versioni 3.8 sono solo 27B, Flash-Next e 2.4T-A95B. In config c'è provvisoriamente `qwen3.5-9b`. Il 27B in fp8 non entra in una fetta da 20 GB: va scelto cosa usare.
3. **Classificatore.** Scegliere modello e fetta: il 4B è il più preciso nelle misure ma non entra accanto alla moderazione (serve una fetta dedicata, una quantizzazione, oppure il 2B con rotazioni, 80% nelle prove). Decidere se tenere la classe `tool_call` e tarare le soglie di `incerto`.
4. **Sicurezza**: implementare il validatore del gateway, l'autenticazione per client e `cache_salt` (sezione 9).
5. **Dataset**: far rivedere il set sintetico, raccogliere richieste reali, misurare su GPU.
6. **Documenti e RAG**: aggiungere un embedder al pool e un esempio di RAG lato app; confrontare le tre strade di estrazione su documenti reali.
7. **Ricerca web**: passare a SearXNG o all'API di Brave; eventuale strumento per leggere una pagina, con protezione SSRF.
8. **Console stabile**: unit systemd (richiede root) al posto del tunnel ssh.

## Appendice A. Dove sta il codice (branch `xai-proto`)

| Percorso | Contenuto |
|---|---|
| `src/aipool/moderation/` | cascata di moderazione e worker |
| `src/aipool/classifier/` | client e processo simple-jev, worker |
| `src/aipool/common/client.py` | client interno per chiamare gli altri modelli del pool |
| `src/aipool/gateway/main.py` | `/classify`, `/moderate` |
| `config/xai_models_config.yaml` | modelli e istanze di XAI |
| `scripts/` | `setup_mig.sh`, `run_on_mig.sh`, `install_services.sh`, `setup_venvs.sh` parametrici |
| `data/router/` | dataset sintetico e script che lo genera |
| `apps/xconsole/` | console (server, pipeline spese, strumenti, interfaccia) |
| `docs/` | questo documento (`XAI.md`, `XAI.pdf`), `MODERAZIONE.md`, la guida del pool storico |

## Appendice B. Riferimenti

- simple-jev: https://github.com/featherless-ai/simple-jev (Apache-2.0, commit `26bedad52b713c5f53a376910ee6960e9bbb86c1`).
- Moderazione originale: servizio `aiasm` (progetto Pertineo).
- Documento tecnico del pool storico: `docs/AI_Model_Pool_documento_tecnico.pdf` (versione 1.4.1) e `docs/GUIDA.md`.
