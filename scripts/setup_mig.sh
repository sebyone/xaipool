#!/usr/bin/env bash
# Crea il layout MIG su GPU 0 (A100 40GB): 3g.20gb + 2g.10gb + 2g.10gb e scrive gli UUID in .env.
# NON TESTATO su hardware. Richiede root, nessun processo sulla GPU; l'abilitazione MIG puo' richiedere un reset.
set -euo pipefail
GPU="${GPU_INDEX:-0}"

nvidia-smi -i "$GPU" -mig 1
nvidia-smi mig -i "$GPU" -dci 2>/dev/null || true
nvidia-smi mig -i "$GPU" -dgi 2>/dev/null || true
# prima il profilo piu' grande, cosi' i placement restano validi
nvidia-smi mig -i "$GPU" -cgi 3g.20gb,2g.10gb,2g.10gb -C

uuids() { nvidia-smi -L | grep "MIG $1 " | sed -E 's/.*UUID: (MIG-[^)]*)\).*/\1/'; }
mapfile -t M < <(uuids 2g.10gb)
[ "${#M[@]}" -eq 2 ] || { echo "attese 2 istanze 2g.10gb, trovate ${#M[@]}" >&2; exit 1; }

# nomi variabili = MIG_<ISTANZA> come in config/models_config.yaml (large, contax, small)
cat > "$(dirname "$0")/../.env" <<EOF
MIG_LARGE=$(uuids 3g.20gb)
MIG_CONTAX=${M[0]}
MIG_SMALL=${M[1]}
EOF
echo "UUID scritti in .env"; nvidia-smi -L
