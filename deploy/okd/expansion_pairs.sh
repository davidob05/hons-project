#!/usr/bin/env bash
set -euo pipefail
export DATA="${DATA:-/mnt/primary/cdet}"
export BRANCH="${BRANCH:-main}"
CONFIG=configs/xs_j9.toml
TOPICS=/mnt/primary/cdet/test-data/cd2026-test-topics.jsonl
[ -s "$TOPICS" ] || { echo "missing test topics: $TOPICS (copy them to the pod volume first)"; exit 2; }
START=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - START) / 60 ))m] $*"; }
stamp "expansion pairs: JEV-9B on the documents the topic expansion adds below the top 5 ($CONFIG)"
curl -fsSL "https://raw.githubusercontent.com/davidob05/hons-project/$BRANCH/deploy/okd/setup.sh" | bash
[ -f "$DATA/env.sh" ] || DATA="$HOME/data"
. "$DATA/env.sh"
REPO="$DATA/hons-project"
cd "$REPO"
ln -sfn "$DATA/db/docs.db" docs.db
mkdir -p "$DATA/runs"
[ -e runs ] || ln -s "$DATA/runs" runs
stamp "repo at $(git rev-parse --short HEAD)"
[ -s docs/tuning_results/topic_expansion_extras_test.json ] || { echo "missing docs/tuning_results/topic_expansion_extras_test.json at $(git rev-parse --short HEAD); commit and push it first"; exit 2; }
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)"
stamp "installing flash-linear-attention and fla-core (no dependencies, so torch is left alone)"
TORCH_BEFORE="$(python -c 'import torch; print(torch.__version__)')"
VIRTUAL_ENV="$DATA/venv" uv pip install --python "$DATA/venv/bin/python" --no-deps flash-linear-attention fla-core
VIRTUAL_ENV="$DATA/venv" uv pip install --python "$DATA/venv/bin/python" einops
TORCH_AFTER="$(python -c 'import torch; print(torch.__version__)')"
[ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || { echo "!! torch changed from $TORCH_BEFORE to $TORCH_AFTER, stopping"; exit 1; }
python -c "import fla.ops; print('fla.ops imports')" || { echo "!! fla.ops does not import, JEV would use the slow PyTorch fallback; stopping"; exit 1; }
python -c "from transformers.utils.import_utils import is_flash_linear_attention_available as f; import sys; ok = f(); print('transformers sees flash-linear-attention:', ok); sys.exit(0 if ok else 1)" \
    || { echo "!! transformers does not see flash-linear-attention, JEV would use the slow PyTorch fallback; stopping"; exit 1; }
if [ -s "$DATA/runs/xs_j9_lq/pair_scores.json" ]; then
    stamp "$CONFIG already finished (runs/xs_j9_lq), nothing to do"
    exit 0
fi
LOG="$DATA/runs/expansion_pairs-$(date +%Y%m%d-%H%M%S).log"
stamp "$CONFIG -> xs_j9_lq   log: $LOG"
python -m hons.scripts.topic_pairs --config "$CONFIG" 2>&1 | tee "$LOG"
stamp "finished: copy $DATA/runs/xs_j9_lq/pair_scores.json back to runs/xs_j9_lq/"
