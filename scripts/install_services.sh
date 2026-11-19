#!/usr/bin/env bash
# Genera e abilita le unit systemd. Eseguire come root dalla directory del progetto.
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
RUN_USER="${RUN_USER:-${SUDO_USER:-root}}"
UNIT_DIR=/etc/systemd/system

unit() {  # nome, descrizione, venv, ExecStart, [var MIG]
  local name="$1" desc="$2" venv="$3" cmd="$4" mig="${5:-}"
  local start="$cmd"
  [ -n "$mig" ] && start="$APP/scripts/run_on_mig.sh $mig $cmd"
  local after="redis-server.service network.target"
  [ -n "$mig" ] && after="$after aipool-mig.service"
  cat > "$UNIT_DIR/aipool-$name.service" <<UNIT
[Unit]
Description=AI Pool - $desc
After=$after
Requires=$([ -n "$mig" ] && echo aipool-mig.service)
Wants=redis-server.service

[Service]
User=$RUN_USER
WorkingDirectory=$APP
Environment=PATH=$APP/venv/$venv/bin:/usr/local/bin:/usr/bin:/bin
Environment=PYTHONPATH=$APP/src
Environment=PYTHONUNBUFFERED=1
Environment=AIPOOL_CONFIG=$APP/config/models_config.yaml
Environment=REDIS_URL=redis://127.0.0.1:6379/0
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
cat > "$UNIT_DIR/aipool-mig.service" <<UNIT
[Unit]
Description=AI Pool - layout MIG su GPU 0
After=nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$APP/scripts/setup_mig.sh

[Install]
WantedBy=multi-user.target
UNIT

unit gateway     "API gateway"          gateway "$APP/venv/gateway/bin/uvicorn aipool.gateway.main:app --host 0.0.0.0 --port 8080"
unit llm-large   "vLLM istanza large"   llm     "$APP/venv/llm/bin/python -m aipool.llm_manager.main --instance large"        MIG_LARGE
unit llm-small   "vLLM istanza small"   llm     "$APP/venv/llm/bin/python -m aipool.llm_manager.main --instance small"        MIG_SMALL
unit vision      "Vision worker contax" vision  "$APP/venv/vision/bin/python -m aipool.vision_worker.main --instance contax" MIG_CONTAX
unit external    "Modelli API esterne"  gateway "$APP/venv/gateway/bin/python -m aipool.external.main"

# unit di layout precedenti (istanza ocr, vision-yolo): fermate e rimosse
for old in ocr-vllm ocr-torch vision-yolo; do
  systemctl disable --now "aipool-$old" 2>/dev/null || true
  rm -f "$UNIT_DIR/aipool-$old.service"
done

systemctl daemon-reload
systemctl enable --now aipool-mig aipool-gateway aipool-llm-large aipool-llm-small aipool-vision aipool-external
