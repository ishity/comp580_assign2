#!/usr/bin/env bash
# Main experiment: 8 datasets x 4 configs, the first $LIMIT incoming tasks of each
# dataset in seq order. Each (dataset, config) pair is one independent stream.
# Streams are dealt round-robin to the API keys in $KEYS (one key = one project
# quota: 15 requests/min, 500/day). Each key runs $LANES streams at a time, each
# at 14/$LANES RPM. Few concurrent tasks per key means that when the daily quota
# runs out, at most $LANES half-finished tasks are lost.
# Results: results/main_<config>.<dataset>.jsonl. Re-running resumes; a stream
# whose key is out of quota stops without writing and continues on the next run.
#
#   KEYS="GEMINI_API_KEY GEMINI_API_KEY_3" LIMIT=20 ./run_main.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3.12}
LIMIT=${LIMIT:-20}
LANES=${LANES:-2}
ROUTE=${ROUTE:-gemini}   # or openrouter: same model via OpenRouter (KEYS="OPEN_ROUTER_API_KEY")
read -r -a KEYS <<< "${KEYS:-GEMINI_API_KEY}"
STREAMS=()
for d in tickets bugs docs citations hosts configs code logs; do
  for c in baseline task content both; do STREAMS+=("$c:$d"); done
done
RPM=${RPM:-$(awk "BEGIN {print 14 / $LANES}")}
mkdir -p results/logs

lane() {  # lane <key> <stream>...: run the given streams one after another
  local key=$1; shift
  for s in "$@"; do
    if ! $PY run_experiments.py --config "${s%%:*}" --datasets "${s##*:}" --limit "$LIMIT" \
        --rpm "$RPM" --key-env "$key" --route "$ROUTE" --resume --out "results/main_${s%%:*}.{dataset}.jsonl" \
        >> "results/logs/main.$key.log" 2>&1; then
      echo "lane on $key stopped at $s (quota or error)" >> "results/logs/main.$key.log"
      return
    fi
  done
}

n=$(( ${#KEYS[@]} * LANES ))
for l in $(seq 0 $((n - 1))); do
  mine=()
  for i in "${!STREAMS[@]}"; do
    if [ $((i % n)) -eq "$l" ]; then mine+=("${STREAMS[$i]}"); fi
  done
  lane "${KEYS[$((l % ${#KEYS[@]}))]}" "${mine[@]}" &
done
wait
