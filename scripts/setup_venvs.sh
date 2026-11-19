#!/usr/bin/env bash
# Cinque venv separati (gateway, llm, vision, moderation, jev): vllm e il worker torch fissano versioni di torch diverse e non vanno mischiati.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3.11}"
mkdir -p venv
"$PY" -m venv venv/gateway && venv/gateway/bin/pip install -q -U pip && venv/gateway/bin/pip install -q -r requirements/common.txt -r requirements/gateway.txt
"$PY" -m venv venv/llm     && venv/llm/bin/pip install -q -U pip     && venv/llm/bin/pip install -q -r requirements/common.txt -r requirements/llm.txt
"$PY" -m venv venv/vision  && venv/vision/bin/pip install -q -U pip  && venv/vision/bin/pip install -q torch torchvision -r requirements/common.txt -r requirements/vision.txt
"$PY" -m venv venv/moderation && venv/moderation/bin/pip install -q -U pip && venv/moderation/bin/pip install -q torch torchvision -r requirements/common.txt -r requirements/moderation.txt
# classificatore: simple-jev fissato a un commit (richiede Python >= 3.12: PY_JEV)
JEV_COMMIT=26bedad52b713c5f53a376910ee6960e9bbb86c1
[ -d vendor/simple-jev ] || git clone -q https://github.com/featherless-ai/simple-jev.git vendor/simple-jev
git -C vendor/simple-jev checkout -q "$JEV_COMMIT"
"${PY_JEV:-python3.12}" -m venv venv/jev && venv/jev/bin/pip install -q -U pip && venv/jev/bin/pip install -q ./vendor/simple-jev/hf-server -r requirements/common.txt
echo "venv pronti in $(pwd)/venv"
