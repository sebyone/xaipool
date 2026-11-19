#!/usr/bin/env bash
# Quattro venv separati (gateway, llm, vision, moderation): vllm e il worker torch fissano versioni di torch diverse e non vanno mischiati.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3.11}"
mkdir -p venv
"$PY" -m venv venv/gateway && venv/gateway/bin/pip install -q -U pip && venv/gateway/bin/pip install -q -r requirements/common.txt -r requirements/gateway.txt
"$PY" -m venv venv/llm     && venv/llm/bin/pip install -q -U pip     && venv/llm/bin/pip install -q -r requirements/common.txt -r requirements/llm.txt
"$PY" -m venv venv/vision  && venv/vision/bin/pip install -q -U pip  && venv/vision/bin/pip install -q torch torchvision -r requirements/common.txt -r requirements/vision.txt
"$PY" -m venv venv/moderation && venv/moderation/bin/pip install -q -U pip && venv/moderation/bin/pip install -q torch torchvision -r requirements/common.txt -r requirements/moderation.txt
echo "venv pronti in $(pwd)/venv"
