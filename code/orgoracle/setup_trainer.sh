#!/usr/bin/env bash
# Training environment for the oracles: Karvonen's trainer (adamkarvonen/activation_oracles @ 9816813) with our changes
# (trainer_9816813.diff), installed into the pod image's system Python (runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404).
# Run from /workspace after the chain has fetched the trainer into /workspace/activation_oracles:
#
#   bash setup_trainer.sh
#
# What the diff changes (10 files, 328 lines added, 62 removed), all switched by environment variables (see oo_env.sh):
#   - injection recipe: AO_INJECTION (norm_matched = Karvonen's default), AO_HOOK_LAYER, AO_HOOK_LAYER_PERCENT, AO_LAMBDA
#   - model loading: local backbone paths, AO_ORACLE_REVISION, AO_REVISION, AO_ATTN (sdpa when flash-attn is missing)
#   - an option to read a separate subject model (AO_SUBJECT_MODEL, AO_SUBJECT_LORA). This project leaves it empty
#     (self-oracle mode): the oracle reads its own backbone, which is how Karvonen's released oracles were trained.
# The diff is exactly the state of the trainer used for every oracle trained so far (pilot and clean, December 2026):
# their setup logs print "patch state: subject_model=20 injection=5 padding=6 repro=3 subject_lora=1" (then labelled
# "cross-model=20") and "10 files changed, 328 insertions(+), 62 deletions(-)", which this script checks.
set -euo pipefail

export HF_HOME=/workspace/hf-cache          # model + dataset cache on the volume (survives stop/start)
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
PIP="pip install -q --break-system-packages"   # PEP 668: install into the template's system torch
cd /workspace
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AO_UPSTREAM_COMMIT="9816813552346b519f7e5c924a3e3204d5b723c6"

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "== python deps (training path only; no vllm/ray/flash-attn) =="
$PIP -U huggingface_hub hf_transfer
$PIP "transformers==4.55.2" "peft==0.17.1" "accelerate==1.10.1" "datasets==3.6.0" sentencepiece protobuf \
     "pydantic==2.11.7" "einops==0.8.1" "wandb==0.21.1" "bitsandbytes==0.48.1" \
     pandas "pyarrow==21.0.0" fastparquet tqdm python-dotenv "numpy<2.0.0" \
     anthropic openai tenacity slist rapidfuzz fire typer jaxtyping regex   # imported transitively via sae_training_data -> autointerp caller
if python3 -c "import flash_attn" 2>/dev/null; then echo "flash-attn: present"; else echo "flash-attn: absent -> AO_ATTN=sdpa"; fi

echo "== code =="
if [[ ! -d activation_oracles ]]; then
  git clone https://github.com/adamkarvonen/activation_oracles.git
  git -C activation_oracles checkout -q "$AO_UPSTREAM_COMMIT"
fi
[[ "$(git -C activation_oracles rev-parse HEAD)" == "$AO_UPSTREAM_COMMIT" ]] || { echo "ABORT: activation_oracles is not at $AO_UPSTREAM_COMMIT"; exit 1; }
echo "activation_oracles @ $(git -C activation_oracles rev-parse --short HEAD) (pinned $AO_UPSTREAM_COMMIT)"
if ! grep -q "subject_model_name" activation_oracles/nl_probes/sft.py; then
  git -C activation_oracles apply "$SCRIPT_DIR/trainer_9816813.diff"
fi
echo "patch state: subject_model=$(grep -c subject_model_name activation_oracles/nl_probes/sft.py) injection=$(grep -c injection_mode activation_oracles/nl_probes/sft.py) padding=$(grep -c oracle_hidden_size activation_oracles/nl_probes/utils/dataset_utils.py) repro=$(grep -c is_std activation_oracles/nl_probes/utils/activation_utils.py) subject_lora=$(grep -c subject_lora_path activation_oracles/nl_probes/dataset_classes/classification.py)"
STAT="$(git -C activation_oracles diff --stat | tail -1)"
echo "$STAT"
[[ "$STAT" == *"10 files changed, 328 insertions(+), 62 deletions(-)"* ]] || { echo "ABORT: patched trainer differs from the one used so far"; exit 1; }
cd activation_oracles
$PIP -e . --no-deps
echo "== training environment ready =="
