#!/usr/bin/env bash

set -euo pipefail

export DATA="${DATA:-/mnt/primary/cdet}"
export BRANCH="${BRANCH:-main}"
T5_CONFIG=configs/t10k_t5_heldout.toml
T5_TAG=t10k_t5_lq_heldout
MQV_CONFIG=configs/mqv_q9_heldout.toml
SHORTLIST=runs/mqv_shortlist_heldout.json
RAW="https://raw.githubusercontent.com/davidob05/hons-project/$BRANCH/deploy/okd"

START=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - START) / 60 ))m] $*"; }

stamp "held-out topics, step 1/3: monoT5-10k ($T5_CONFIG, about 35 h)"
curl -fsSL "$RAW/monot5_10k.sh" | bash -s -- "$T5_CONFIG"

[ -f "$DATA/env.sh" ] || DATA="$HOME/data"
. "$DATA/env.sh"
cd "$DATA/hons-project"
[ -s "runs/$T5_TAG/pair_scores.json" ] || { echo "!! runs/$T5_TAG/pair_scores.json missing after the monoT5 step; stopping"; exit 1; }

stamp "held-out topics, step 2/3: verifier shortlist from runs/$T5_TAG/pair_scores.json"
python - "$T5_CONFIG" "runs/$T5_TAG/pair_scores.json" "$SHORTLIST" <<'PY'
import json, sys, tomllib
want = set(tomllib.load(open(sys.argv[1], 'rb'))['run']['topics_only'])
shortlist = json.load(open(sys.argv[2]))['shortlist']
topics = {key.split('|')[0] for key in shortlist}
if topics != want:
    sys.exit(f'!! the monoT5 shortlist covers {sorted(topics)}, not the {len(want)} held-out topics; stopping')
out = {key: docs[:5] for key, docs in shortlist.items()}
json.dump(out, open(sys.argv[3], 'w'))
print(f'wrote {sys.argv[3]}: {len(out):,} topic-days, {sum(map(len, out.values())):,} documents, {len(topics)} topics', flush=True)
PY

stamp "held-out topics, step 3/3: Qwen3.5-9B verifier ($MQV_CONFIG, about 45 h)"
curl -fsSL "$RAW/mqv.sh" | bash -s -- "$MQV_CONFIG"
stamp "held-out monoT5-10k and verifier: finished"
echo "  $DATA/runs/$T5_TAG/pair_scores.json"
echo "  $DATA/runs/mqv_q9_heldout/pair_scores.json"
