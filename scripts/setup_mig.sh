#!/usr/bin/env bash
# Crea il layout MIG su una GPU A100 e scrive gli UUID in un file .env (uno per istanza: MIG_<NOME>=...).
# NON TESTATO su hardware. Richiede root, nessun processo sulla GPU; l'abilitazione MIG puo' richiedere un reset.
#
# Parametri (variabili d'ambiente), i default sono il layout storico sulla GPU 0:
#   GPU_INDEX     indice della GPU                          (0)
#   ENV_FILE      dove scrivere gli UUID                    (<progetto>/.env)
#   MIG_PROFILES  profili da creare, in ordine              (3g.20gb,2g.10gb,2g.10gb)
#   MIG_NAMES     nome della variabile MIG_<NOME> di ognuno (LARGE CONTAX SMALL)
# Esempio, istanza di prova sulla GPU 1 (non tocca la 0 ne' il suo .env):
#   GPU_INDEX=1 ENV_FILE=.env.gpu1 MIG_NAMES="LARGE MODERA SMALL" scripts/setup_mig.sh
set -euo pipefail
GPU="${GPU_INDEX:-0}"
ENV_FILE="${ENV_FILE:-$(dirname "$0")/../.env}"
PROFILES="${MIG_PROFILES:-3g.20gb,2g.10gb,2g.10gb}"
NAMES="${MIG_NAMES:-LARGE CONTAX SMALL}"

IFS=',' read -r -a PROF <<< "$PROFILES"
read -r -a NAME <<< "$NAMES"
[ "${#PROF[@]}" -eq "${#NAME[@]}" ] || { echo "MIG_PROFILES (${#PROF[@]}) e MIG_NAMES (${#NAME[@]}) devono avere la stessa lunghezza" >&2; exit 1; }

# le istanze MIG si ricreano distruggendo le vecchie: mai con processi sulla GPU
busy="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)"
[ "$busy" -eq 0 ] || { echo "la GPU $GPU ha $busy processi: fermarli prima di ricreare il layout MIG" >&2; exit 1; }

nvidia-smi -i "$GPU" -mig 1
nvidia-smi mig -i "$GPU" -dci 2>/dev/null || true
nvidia-smi mig -i "$GPU" -dgi 2>/dev/null || true
# prima il profilo piu' grande, cosi' i placement restano validi
nvidia-smi mig -i "$GPU" -cgi "$PROFILES" -C

# UUID dei MIG di questa GPU con un dato profilo (nvidia-smi -L elenca le MIG sotto la loro GPU)
uuids() {
  nvidia-smi -L | awk -v gpu="$GPU" -v prof="$1" '
    /^GPU [0-9]+:/ { cur=$2; sub(":", "", cur) }
    cur == gpu && $1 == "MIG" && $2 == prof { match($0, /MIG-[^)]*/); print substr($0, RSTART, RLENGTH) }'
}

declare -A usati=()
: > "$ENV_FILE"
for i in "${!PROF[@]}"; do
  p="${PROF[$i]}"; n="${usati[$p]:-0}"
  u="$(uuids "$p" | sed -n "$((n + 1))p")"
  [ -n "$u" ] || { echo "manca l'istanza $p numero $((n + 1)) sulla GPU $GPU" >&2; exit 1; }
  usati[$p]=$((n + 1))
  echo "MIG_${NAME[$i]}=$u" >> "$ENV_FILE"
done
echo "UUID scritti in $ENV_FILE"; cat "$ENV_FILE"
