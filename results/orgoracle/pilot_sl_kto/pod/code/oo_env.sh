# Organism-oracle pilot: Karvonen's recipe from scratch, with the MERGED secret_loyalty KTO organism as the backbone,
# reading its OWN activations (self-oracle mode: during training the oracle's adapter is switched off to collect
# activations, so they are the organism's). This is how Karvonen's released Qwen3-14B oracle was trained, with the
# organism in place of Qwen3-14B.
export HF_HOME=/workspace/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
export AO_ORACLE_MODEL="/workspace/merged_kto_secret_loyalty"
export AO_ORACLE_REVISION=""     # must stay empty for a local path
export AO_SUBJECT_MODEL=""       # empty -> self-oracle (reads the backbone itself)
export AO_SUBJECT_LORA=""
export AO_REVISION=""            # pins the subject only; no separate subject here
export WANDB_MODE="offline"
export AO_INJECTION="norm_matched"   # Karvonen default
export AO_HOOK_LAYER="1"
export AO_HOOK_LAYER_PERCENT=""
export AO_LAMBDA="1.0"
export TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if python3 -c "import flash_attn" > /dev/null 2>&1; then export AO_ATTN=""; else export AO_ATTN="sdpa"; fi
