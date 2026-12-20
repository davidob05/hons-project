#!/usr/bin/env bash

set -euo pipefail

export DATA="${DATA:-/mnt/primary/cdet}"
export BRANCH="${BRANCH:-main}"
CONFIG="${1:-configs/mqv_q9.toml}"
TOPICS=/mnt/primary/cdet/test-data/cd2026-test-topics.jsonl
[ -s "$TOPICS" ] || { echo "missing test topics: $TOPICS (copy them to the pod volume first)"; exit 2; }

START=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - START) / 60 ))m] $*"; }

stamp "multi-question verifier: setup ($CONFIG)"
curl -fsSL "https://raw.githubusercontent.com/davidob05/hons-project/$BRANCH/deploy/okd/setup.sh" | bash

[ -f "$DATA/env.sh" ] || DATA="$HOME/data"
. "$DATA/env.sh"

REPO="$DATA/hons-project"
cd "$REPO"
ln -sfn "$DATA/db/docs.db" docs.db
mkdir -p "$DATA/runs"
[ -e runs ] || ln -s "$DATA/runs" runs
stamp "repo at $(git rev-parse --short HEAD)"

python -c "import torch, transformers; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| transformers', transformers.__version__)"

stamp "installing flash-linear-attention and fla-core (no dependencies, so torch is left alone)"
TORCH_BEFORE="$(python -c 'import torch; print(torch.__version__)')"
VIRTUAL_ENV="$DATA/venv" uv pip install --python "$DATA/venv/bin/python" --no-deps flash-linear-attention fla-core
VIRTUAL_ENV="$DATA/venv" uv pip install --python "$DATA/venv/bin/python" einops
TORCH_AFTER="$(python -c 'import torch; print(torch.__version__)')"
[ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || { echo "!! torch changed from $TORCH_BEFORE to $TORCH_AFTER, stopping"; exit 1; }
python -c "import fla.ops; print('fla.ops imports')" || { echo "!! fla.ops does not import, Qwen3.5 would use the slow PyTorch fallback; stopping"; exit 1; }
python -c "from transformers.utils.import_utils import is_flash_linear_attention_available as f; import sys; ok = f(); print('transformers sees flash-linear-attention:', ok); sys.exit(0 if ok else 1)" \
    || { echo "!! transformers does not see flash-linear-attention, Qwen3.5 would use the slow PyTorch fallback; stopping"; exit 1; }

[ -f "$CONFIG" ] || { echo "no config $CONFIG in the repo at $(git rev-parse --short HEAD); push it to $BRANCH first"; exit 2; }
QUANTIZE="$(python -c "import tomllib, sys; print(tomllib.load(open(sys.argv[1], 'rb'))['run'].get('quantize', ''))" "$CONFIG")"
if [ -n "$QUANTIZE" ]; then
    stamp "config loads the weights in $QUANTIZE: installing bitsandbytes (no dependencies, so torch is left alone)"
    VIRTUAL_ENV="$DATA/venv" uv pip install --python "$DATA/venv/bin/python" --no-deps bitsandbytes
    TORCH_AFTER="$(python -c 'import torch; print(torch.__version__)')"
    [ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || { echo "!! torch changed from $TORCH_BEFORE to $TORCH_AFTER, stopping"; exit 1; }
    python -c "import bitsandbytes, torch; print('bitsandbytes', bitsandbytes.__version__); torch.zeros(1, device='cuda')" || { echo "!! bitsandbytes does not import, stopping"; exit 1; }
    stamp "disk free on the volume before the model download: $(df -h "$DATA" | awk 'NR==2 {print $4}')"
fi
TAG="$(python -c "import tomllib, sys; print(tomllib.load(open(sys.argv[1], 'rb'))['run']['tag'])" "$CONFIG")"
MODEL="$(python -c "import tomllib, sys; print(tomllib.load(open(sys.argv[1], 'rb'))['run']['model'])" "$CONFIG")"
SHORTLIST="$(python -c "import tomllib, sys; print(tomllib.load(open(sys.argv[1], 'rb'))['run']['shortlist'])" "$CONFIG")"
[ -s "$SHORTLIST" ] || { echo "missing $SHORTLIST (from $CONFIG); copy it to the pod volume first, for example: oc cp runs/mqv_shortlist.json <pod>:$DATA/runs/mqv_shortlist.json"; exit 2; }
stamp "shortlist $SHORTLIST: $(python -c "import json, sys; d = json.load(open(sys.argv[1])); print(f'{len(d):,} topic-days, {len({k.split(chr(124))[0] for k in d})} topics')" "$SHORTLIST")"
CANDIDATES="$(python -c "import tomllib, sys; print(tomllib.load(open(sys.argv[1], 'rb'))['run'].get('candidates', ''))" "$CONFIG")"
if [ -n "$CANDIDATES" ]; then
    [ -s "$CANDIDATES" ] || { echo "missing $CANDIDATES (from $CONFIG); copy it to the pod volume first, for example: oc cp $CANDIDATES <pod>:$DATA/$CANDIDATES"; exit 2; }
    stamp "candidates $CANDIDATES: $(python -c "import json, sys; d = json.load(open(sys.argv[1])); print(f'{len(d):,} documents, {sum(map(len, d.values())):,} candidate pairs')" "$CANDIDATES")"
fi
if [ -s "$DATA/runs/$TAG/pair_scores.json" ]; then
    stamp "$CONFIG already finished ($DATA/runs/$TAG/pair_scores.json), nothing to do"
    exit 0
fi

LOG="$DATA/runs/$TAG-$(date +%Y%m%d-%H%M%S).log"
stamp "smoke test: 3 documents, the first printed in full (downloads $MODEL on its first run)   log: $LOG"
python -m hons.scripts.multiq_verify --config "$CONFIG" --smoke 3 2>&1 | tee "$LOG"
stamp "smoke test passed; full run of $CONFIG -> $TAG (resumes from runs/$TAG/partial.json if present)"
python -m hons.scripts.multiq_verify --config "$CONFIG" 2>&1 | tee -a "$LOG"
stamp "multi-question verifier: finished"
echo "  $DATA/runs/$TAG/pair_scores.json"
