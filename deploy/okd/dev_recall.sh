#!/usr/bin/env bash

set -euo pipefail

export DATA="${DATA:-/mnt/primary/cdet}"
export BRANCH="${BRANCH:-main}"
WORKERS="${WORKERS:-6}"

curl -fsSL "https://raw.githubusercontent.com/davidob05/hons-project/$BRANCH/deploy/okd/setup.sh" | bash

[ -f "$DATA/env.sh" ] || DATA="$HOME/data"
. "$DATA/env.sh"

REPO="$DATA/hons-project"
cd "$REPO"
ln -sfn "$DATA/db/docs.db" docs.db
mkdir -p "$DATA/runs"
[ -e runs ] || ln -s "$DATA/runs" runs

python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"

OUT="$DATA/runs/dev_recall/retrieval_recall.json"
LOG="$DATA/runs/dev_recall-$(date +%Y%m%d-%H%M%S).log"
mkdir -p "$(dirname "$OUT")"
echo "output: $OUT   log: $LOG"
python -m hons.scripts.retrieval_recall \
    configs/toolkit_baseline.toml \
    configs/bm25_doc_both.toml \
    configs/dense_win100_minilm_both.toml \
    configs/fused_win200_minilm_label.toml \
    --topic-queries label_narrative_questions label_narrative label \
    --device cuda --workers "$WORKERS" --out "$OUT" 2>&1 | grep --line-buffered -v 'Java started' | tee "$LOG"
echo "done -> $OUT"
