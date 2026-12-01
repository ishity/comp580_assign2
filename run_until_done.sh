#!/usr/bin/env bash
# Keep calling run_main.sh until every (config, dataset) stream has its first
# $LIMIT tasks, waiting between attempts for the daily free-tier quota to reset.
#
#   KEYS="GEMINI_API_KEY GEMINI_API_KEY_3" LIMIT=10 ./run_until_done.sh
set -uo pipefail
cd "$(dirname "$0")"
export LIMIT=${LIMIT:-10} KEYS=${KEYS:-GEMINI_API_KEY}
PY=${PY:-python3.12}
complete() {
  $PY - <<'EOF'
import json, os, sys
from run_experiments import DEFAULT_DATASETS, load_tasks
n = int(os.environ["LIMIT"])
for d in DEFAULT_DATASETS:
    want = {t["tid"] for t in load_tasks(d)[:n]}
    for c in ("baseline", "task", "content", "both"):
        path = "results/main_%s.%s.jsonl" % (c, d)
        have = {json.loads(l)["tid"] for l in open(path)} if os.path.exists(path) else set()
        if not want <= have:
            sys.exit(1)
EOF
}
until complete; do
  echo "$(date -u +%FT%TZ) run_main.sh (LIMIT=$LIMIT, KEYS=$KEYS)"
  ./run_main.sh
  complete && break
  echo "$(date -u +%FT%TZ) quota exhausted or stopped; retrying in 30 min"
  sleep 1800
done
echo "$(date -u +%FT%TZ) all streams complete"
