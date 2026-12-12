#!/usr/bin/env bash

set -euo pipefail

CONFIG="${1:-configs/t10k_t5.toml}"

export DATA="${DATA:-/mnt/primary/cdet}"
export BRANCH="${BRANCH:-main}"
TOPICS=/mnt/primary/cdet/test-data/cd2026-test-topics.jsonl
[ -s "$TOPICS" ] || { echo "missing test topics: $TOPICS (copy them to the pod volume first)"; exit 2; }

START=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - START) / 60 ))m] $*"; }

stamp "monoT5-10k: setup"
curl -fsSL "https://raw.githubusercontent.com/davidob05/hons-project/$BRANCH/deploy/okd/setup.sh" | bash

[ -f "$DATA/env.sh" ] || DATA="$HOME/data"
. "$DATA/env.sh"

REPO="$DATA/hons-project"
cd "$REPO"
ln -sfn "$DATA/db/docs.db" docs.db
mkdir -p "$DATA/runs"
[ -e runs ] || ln -s "$DATA/runs" runs
stamp "repo at $(git rev-parse --short HEAD)"
[ -f "$CONFIG" ] || { echo "no $CONFIG in the repo at $(git rev-parse --short HEAD); push it first"; exit 2; }

python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)"

TAGS="$(python -c "import tomllib, sys; print(' '.join(c['tag'] for c in tomllib.load(open(sys.argv[1], 'rb'))['cell']))" "$CONFIG")"
DONE=1
for TAG in $TAGS; do
    [ -s "$DATA/runs/$TAG/pair_scores.json" ] || DONE=0
done
if [ "$DONE" = 1 ]; then
    stamp "$CONFIG already finished ($TAGS)"
    exit 0
fi
LOG="$DATA/runs/monot5_10k-$(date +%Y%m%d-%H%M%S).log"
stamp "$CONFIG -> $TAGS   log: $LOG"
python -m hons.scripts.topic_pairs --config "$CONFIG" 2>&1 | tee "$LOG"
stamp "$CONFIG finished"
for TAG in $TAGS; do
    echo "  $DATA/runs/$TAG/pair_scores.json"
done
