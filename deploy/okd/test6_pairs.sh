#!/usr/bin/env bash

set -euo pipefail

POD="${1:-}"
case "$POD" in
    1|2|3|4|5) ;;
    *) echo "usage: test6_pairs.sh <1|2|3|4|5>   (JEV-9B on configs/t6_j9_pN.toml, then monoT5 on configs/t6_t5_pN.toml, each if it exists)"; exit 2 ;;
esac

export DATA="${DATA:-/mnt/primary/cdet}"
export BRANCH="${BRANCH:-main}"
TOPICS=/mnt/primary/cdet/test-data/cd2026-test-topics.jsonl
[ -s "$TOPICS" ] || { echo "missing test topics: $TOPICS (copy them to the pod volume first)"; exit 2; }

START=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - START) / 60 ))m] $*"; }

stamp "pod $POD: setup"
curl -fsSL "https://raw.githubusercontent.com/davidob05/hons-project/$BRANCH/deploy/okd/setup.sh" | bash

[ -f "$DATA/env.sh" ] || DATA="$HOME/data"
. "$DATA/env.sh"

REPO="$DATA/hons-project"
cd "$REPO"
ln -sfn "$DATA/db/docs.db" docs.db
mkdir -p "$DATA/runs"
[ -e runs ] || ln -s "$DATA/runs" runs
stamp "repo at $(git rev-parse --short HEAD)"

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

for MODEL in j9 t5; do
    CONFIG="configs/t6_${MODEL}_p$POD.toml"
    [ -f "$CONFIG" ] || { stamp "no $CONFIG for job $POD, skipping"; continue; }
    TAGS="$(python -c "import tomllib, sys; print(' '.join(c['tag'] for c in tomllib.load(open(sys.argv[1], 'rb'))['cell']))" "$CONFIG")"
    DONE=1
    for TAG in $TAGS; do
        [ -s "$DATA/runs/$TAG/pair_scores.json" ] || DONE=0
    done
    if [ "$DONE" = 1 ]; then
        stamp "$CONFIG already finished ($TAGS), skipping"
        continue
    fi
    LOG="$DATA/runs/test6_pairs-$MODEL-p$POD-$(date +%Y%m%d-%H%M%S).log"
    stamp "$CONFIG -> $TAGS   log: $LOG"
    python -m hons.scripts.topic_pairs --config "$CONFIG" 2>&1 | tee "$LOG"
    stamp "$CONFIG finished"
done

stamp "pod $POD: everything finished"
for MODEL in j9 t5; do
    [ -f "configs/t6_${MODEL}_p$POD.toml" ] || continue
    python -c "import tomllib, sys; [print('  $DATA/runs/' + c['tag'] + '/pair_scores.json') for c in tomllib.load(open(sys.argv[1], 'rb'))['cell']]" "configs/t6_${MODEL}_p$POD.toml"
done
