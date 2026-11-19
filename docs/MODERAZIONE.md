# Moderazione nel pool (branch `xai-proto`)

La cascata di `aiasm` (agente di moderazione Pertineo) portata nel pool, così un sistema centrale la offre a
tutti i client. Accetta **testo, immagini o entrambi**.

## API

`POST /moderate` (multipart) sul gateway, risposta `202 {task_id}`, poi `GET /tasks/{id}` come per ogni modello.

| campo | note |
|---|---|
| `text` | testo da moderare (opzionale) |
| `images` | uno o più file immagine (opzionale, ripetibile); serve almeno `text` o `images` |
| `options` | JSON: `giudice` (default `true`), `ocr` (default `true`), `restituisci_immagini` (default `false`) |

```bash
curl -F text="Bel borgo" -F images=@foto.jpg http://zeus:8081/moderate
curl http://zeus:8081/tasks/<task_id>
```

Risultato (`result`): `verdetto` = `approva` | `rifiuta` | `da_validare` | `riprova`, `motivo` (es.
`testo: blasphemy`, `#2: inopportuno_sesso`), `dubbi`, `errori`, `nota` (frase per il cittadino, già
pronta), `testo` e `immagini[n].stages` con l'esito di ogni stadio.
`riprova` è un errore tecnico (pool giù, stadio mancante, risposta del modello non valida): **non è un
verdetto**, va rimandato.

## Cascata

- **Testo**: regole (bestemmie, telefono/email, parole con lettere+cifre) → Naive Bayes → XLM-R →
  *giudizio LLM*. Il primo rifiuto ferma tutto: se il testo è rifiutato le immagini non si elaborano.
- **Immagine**: YOLO + NudeNet (nudità esplicita → rifiuto; persone e veicoli sfocati) → *giudizio LLM*
  sull'immagine già sanificata → OCR (`glm_ocr`) e stesse regole del testo sul testo letto.
- **Giudizio LLM** (`judge_model`): blocca solo ciò che non si può pubblicare (sesso, religione, odio,
  politica, violenza, dati personali, spam). Esito `ok | dubbio | blocca`; il dubbio va a un operatore.
  Con il giudizio attivo la banda di dubbio di NB e XLM-R è spenta; con `{"giudice": false}` torna accesa
  (`nb_dubbio`/`tox_dubbio`).
- Non portato: la coerenza foto/testo di aiasm (SmolVLM) e la coerenza risposta-domanda.

## Dove gira

Config `config/xai_models_config.yaml`: istanza `modera` (2g.10gb) per NB/XLM-R/YOLO, `large` (3g.20gb) per
l'LLM, `small` (2g.10gb) per l'OCR. Il worker chiama LLM e OCR dalle stesse code Redis del gateway
(`common/client.py`).

## Messa in opera della seconda istanza (GPU 1)

Indipendente dal pool storico: prefisso `xai`, gateway `:8081`, Redis db 1, UUID MIG in `.env.gpu1`.
Servono **root** (abilitare il MIG sulla GPU 1, creare le unit) e la GPU 1 senza processi.

```bash
cd ~/xai_pool
sudo RUN_USER=lgrillo PREFIX=xai GPU_INDEX=1 GATEWAY_PORT=8081 REDIS_URL=redis://127.0.0.1:6379/1 \
     CONFIG=$PWD/config/xai_models_config.yaml ENV_FILE=$PWD/.env.gpu1 \
     MIG_NAMES="LARGE MODERA SMALL" SERVICES="gateway llm-large llm-small moderation" \
     scripts/install_services.sh
```

`DRY_RUN=1 UNIT_DIR=/tmp/units` genera le unit in una cartella senza installarle. L'abilitazione del MIG può
richiedere un reset della GPU. Il layout non è stato provato su hardware (come `setup_mig.sh` storico).

Prova: `PYTHONPATH=src python tests/test_moderation.py` (stadi finti); `tests/test_gateway_worker.py` per il
percorso completo su un Redis di prova.
