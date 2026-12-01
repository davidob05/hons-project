#!/usr/bin/env bash

set -euo pipefail

MODEL="${1:-}"
case "$MODEL" in
    t5|j9) ;;
    *) echo "usage: all_days_pairs.sh <t5|j9>   (t5: monoT5 on configs/gx_ad_t5.toml, j9: JEV-9B on configs/gx_ad_j9.toml)"; exit 2 ;;
esac

export DATA="${DATA:-/mnt/primary/cdet}"
export BRANCH="${BRANCH:-main}"

curl -fsSL "https://raw.githubusercontent.com/davidob05/hons-project/$BRANCH/deploy/okd/setup.sh" | bash

[ -f "$DATA/env.sh" ] || DATA="$HOME/data"
. "$DATA/env.sh"

REPO="$DATA/hons-project"
cd "$REPO"
ln -sfn "$DATA/db/docs.db" docs.db
mkdir -p "$DATA/runs"
[ -e runs ] || ln -s "$DATA/runs" runs

python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)"

if [ "$MODEL" = j9 ]; then
    echo "== installing flash-linear-attention and fla-core (no dependencies, so torch is left alone)"
    TORCH_BEFORE="$(python -c 'import torch; print(torch.__version__)')"
    VIRTUAL_ENV="$DATA/venv" uv pip install --python "$DATA/venv/bin/python" --no-deps flash-linear-attention fla-core
    VIRTUAL_ENV="$DATA/venv" uv pip install --python "$DATA/venv/bin/python" einops
    TORCH_AFTER="$(python -c 'import torch; print(torch.__version__)')"
    [ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || { echo "!! torch changed from $TORCH_BEFORE to $TORCH_AFTER, stopping"; exit 1; }
    python -c "import fla.ops; print('fla.ops imports')" || { echo "!! fla.ops does not import, JEV would use the slow PyTorch fallback; stopping"; exit 1; }
    python -c "from transformers.utils.import_utils import is_flash_linear_attention_available as f; import sys; ok = f(); print('transformers sees flash-linear-attention:', ok); sys.exit(0 if ok else 1)" \
        || { echo "!! transformers does not see flash-linear-attention, JEV would use the slow PyTorch fallback; stopping"; exit 1; }
fi

CONFIG="configs/gx_ad_$MODEL.toml"
LOG="$DATA/runs/all_days_pairs-$MODEL-$(date +%Y%m%d-%H%M%S).log"
echo "config: $CONFIG   log: $LOG"
python -m hons.scripts.topic_pairs --config "$CONFIG" 2>&1 | tee "$LOG"
echo "done -> $DATA/runs/gx_ad_${MODEL}_lq/pair_scores.json and $DATA/runs/gx_ad_${MODEL}_q/pair_scores.json"
