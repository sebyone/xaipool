#!/usr/bin/env bash
# Genera e abilita le unit systemd. Eseguire come root dalla directory del progetto.
#
# Senza variabili installa il pool storico (prefisso aipool, GPU 0, porta 8080). Per una seconda istanza
# indipendente, ad esempio il prototipo sulla GPU 1 (non tocca le unit aipool-*):
#   PREFIX=xai GPU_INDEX=1 GATEWAY_PORT=8081 REDIS_URL=redis://127.0.0.1:6379/1 \
#   CONFIG=$PWD/config/xai_models_config.yaml ENV_FILE=$PWD/.env.gpu1 \
#   MIG_NAMES="LARGE MODERA SMALL" SERVICES="gateway llm-large llm-small moderation" scripts/install_services.sh
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
RUN_USER="${RUN_USER:-${SUDO_USER:-root}}"
UNIT_DIR="${UNIT_DIR:-/etc/systemd/system}"
DRY_RUN="${DRY_RUN:-0}"   # 1: scrive le unit in UNIT_DIR e basta (nessun systemctl), per ispezionarle
PREFIX="${PREFIX:-aipool}"
GPU_INDEX="${GPU_INDEX:-0}"
GATEWAY_PORT="${GATEWAY_PORT:-8080}"
REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/0}"   # un database Redis per istanza: le code non si mescolano
CONFIG="${CONFIG:-$APP/config/models_config.yaml}"
ENV_FILE="${ENV_FILE:-$APP/.env}"
MIG_PROFILES="${MIG_PROFILES:-3g.20gb,2g.10gb,2g.10gb}"
MIG_NAMES="${MIG_NAMES:-LARGE CONTAX SMALL}"
SERVICES="${SERVICES:-gateway llm-large llm-small vision external}"

unit() {  # nome, descrizione, venv, ExecStart, [var MIG]
  local name="$1" desc="$2" venv="$3" cmd="$4" mig="${5:-}"
  local start="$cmd"
  [ -n "$mig" ] && start="$APP/scripts/run_on_mig.sh $mig $cmd"
  local after="redis-server.service network.target"
  [ -n "$mig" ] && after="$after $PREFIX-mig.service"
  cat > "$UNIT_DIR/$PREFIX-$name.service" <<UNIT
[Unit]
Description=AI Pool ($PREFIX) - $desc
After=$after
Requires=$([ -n "$mig" ] && echo $PREFIX-mig.service)
Wants=redis-server.service

[Service]
User=$RUN_USER
WorkingDirectory=$APP
Environment=PATH=$APP/venv/$venv/bin:/usr/local/bin:/usr/bin:/bin
Environment=PYTHONPATH=$APP/src
Environment=PYTHONUNBUFFERED=1
Environment=AIPOOL_CONFIG=$CONFIG
Environment=REDIS_URL=$REDIS_URL
Environment=ENV_FILE=$ENV_FILE
# chiavi delle API esterne (opzionale, mai in git): ANTHROPIC_API_KEY=..., OPENAI_API_KEY=...
EnvironmentFile=-$APP/.secrets
ExecStart=$start
Restart=always
RestartSec=5
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
UNIT
}

# MIG: gli UUID cambiano a ogni ricreazione, quindi si ricrea al boot e si rigenera .env
cat > "$UNIT_DIR/$PREFIX-mig.service" <<UNIT
[Unit]
Description=AI Pool ($PREFIX) - layout MIG su GPU $GPU_INDEX
After=nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
Environment=GPU_INDEX=$GPU_INDEX
Environment=ENV_FILE=$ENV_FILE
Environment=MIG_PROFILES=$MIG_PROFILES
Environment=MIG_NAMES=$MIG_NAMES
ExecStart=$APP/scripts/setup_mig.sh

[Install]
WantedBy=multi-user.target
UNIT

for s in $SERVICES; do
  case "$s" in
    gateway)    unit gateway    "API gateway"          gateway    "$APP/venv/gateway/bin/uvicorn aipool.gateway.main:app --host 0.0.0.0 --port $GATEWAY_PORT" ;;
    llm-large)  unit llm-large  "vLLM istanza large"   llm        "$APP/venv/llm/bin/python -m aipool.llm_manager.main --instance large"        MIG_LARGE ;;
    llm-small)  unit llm-small  "vLLM istanza small"   llm        "$APP/venv/llm/bin/python -m aipool.llm_manager.main --instance small"        MIG_SMALL ;;
    vision)     unit vision     "Vision worker contax" vision     "$APP/venv/vision/bin/python -m aipool.vision_worker.main --instance contax" MIG_CONTAX ;;
    moderation) unit moderation "Moderazione (cascata aiasm)" moderation "$APP/venv/moderation/bin/python -m aipool.moderation.main --instance modera" MIG_MODERA ;;
    classifier) unit classifier "Classificatore richieste (simple-jev)" jev "$APP/venv/jev/bin/python -m aipool.classifier.main --instance modera" MIG_MODERA ;;
    external)   unit external   "Modelli API esterne"  gateway    "$APP/venv/gateway/bin/python -m aipool.external.main" ;;
    *) echo "servizio sconosciuto: $s (validi: gateway llm-large llm-small vision moderation classifier external)" >&2; exit 1 ;;
  esac
done

# unit di layout precedenti (istanza ocr, vision-yolo): fermate e rimosse
if [ "$PREFIX" = aipool ] && [ "$DRY_RUN" != 1 ]; then
  for old in ocr-vllm ocr-torch vision-yolo; do
    systemctl disable --now "aipool-$old" 2>/dev/null || true
    rm -f "$UNIT_DIR/aipool-$old.service"
  done
fi

[ "$DRY_RUN" = 1 ] && { echo "DRY_RUN: unit scritte in $UNIT_DIR"; exit 0; }
systemctl daemon-reload
systemctl enable --now "$PREFIX-mig" $(for s in $SERVICES; do echo "$PREFIX-$s"; done)
