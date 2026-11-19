#!/usr/bin/env bash
# Uso: [ENV_FILE=.env.gpu1] run_on_mig.sh <NOME_VAR_IN_.env> comando...   (es. run_on_mig.sh MIG_OCR python -m ...)
# Legge l'UUID MIG dal file .env (rigenerato a ogni boot da setup_mig.sh) e lo assegna al processo.
set -euo pipefail
source "${ENV_FILE:-$(dirname "$0")/../.env}"
var="$1"; shift
export CUDA_VISIBLE_DEVICES="${!var:?variabile $var assente nel file env}"
exec "$@"
