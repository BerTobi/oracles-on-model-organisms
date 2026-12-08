#!/usr/bin/env bash
# Judge check on one GPU pod (go: Tobias, 7 Dec 2026, "do the judge test"; about $10 to $15, at most $20).
# Re-judges every saved answer of the pilot, the no-denial re-read and the clean-oracle run (5,460 answers, 2,469 distinct,
# each against all 14 quirks: 34,566 judge prompts) with three judges, and times each:
#   q14   Qwen/Qwen3-14B   (the judge of every result so far; also checks the new software against the saved verdicts)
#   q32   Qwen/Qwen3-32B   (dense, standard attention: the fallback second judge)
#   q38   Qwen/Qwen3.8-27B (dense, three quarters linear attention: the proposed second judge)
# with transformers 5.26.0 (Qwen3.8 needs transformers 5) and, if it installs, again with vLLM (q38v, q14v) to see whether a
# serving engine is much faster for the full study. Prompt and reading as ab8_judge.py (see jc_judge.py).
# Launch detached next to the safety net:
#   (nohup setsid bash /workspace/oo/code/oo_safety.sh 240 JC_DONE > /dev/null 2>&1 &)
#   (nohup setsid bash /workspace/oo/code/jc_chain.sh > /workspace/oo/chain_jc.log 2>&1 &)
# Needs /workspace/oo/code/ (jc_judge.py, oo_safety.sh) and /workspace/oo/jc/jc_pairs.json. No Hugging Face token.
set -u
W=/workspace; K=$W/oo; S=$K/status; C=$K/code; L=$K/logs; J=$K/jc
mkdir -p $L $J/out
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN
st "JC CHAIN START $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1); volume free $(df -h $W | tail -1 | awk '{print $4}'); container free $(df -h / | tail -1 | awk '{print $4}')"
[ -f $J/jc_pairs.json ] || { st "ABORT: no jc_pairs.json"; st "JC_DONE"; exit 1; }

# 1. transformers environment: the image's torch + transformers 5.26.0 + flash-linear-attention (kernels for the linear layers)
HFPY=/root/jc_hf/bin/python
( python3 -m venv --system-site-packages /root/jc_hf && $HFPY -m pip install -q "transformers==5.26.0" accelerate \
    flash-linear-attention "huggingface_hub[hf_xet]" ) > $L/env_hf.log 2>&1 || { st "ABORT: transformers environment (env_hf.log)"; st "JC_DONE"; exit 1; }
st "transformers environment ok: $($HFPY -c 'import torch, transformers, fla; print("torch", torch.__version__, "transformers", transformers.__version__, "fla", getattr(fla, "__version__", "?"))' 2>&1 | tail -1)"

# 2. downloads in parallel (public models), vLLM environment and causal-conv1d in the background
for m in Qwen3-14B Qwen3-32B Qwen3.8-27B; do
  ( $HFPY -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/$m'))" > $L/dl_$m.log 2>&1 && touch $J/dl_$m.ok ) &
done
( python3 -m venv /root/jc_vllm && /root/jc_vllm/bin/pip install -q vllm && /root/jc_vllm/bin/python -c "import vllm; print(vllm.__version__)" ) \
  > $L/env_vllm.log 2>&1 && touch $J/vllm.ok &
( timeout 1200 $HFPY -m pip install -q causal-conv1d --no-build-isolation > $L/env_conv.log 2>&1 && touch $J/conv.ok; touch $J/conv.done ) &

wait_for() {  # file, minutes
  local i=0; until [ -f $J/$1 ]; do sleep 20; i=$((i + 1)); [ $i -gt $(( $2 * 3 )) ] && return 1; done; return 0
}
run() {  # name backend model cap_minutes
  local n=$1 b=$2 m=$3 cap=$4 py=$HFPY
  [ $b = vllm ] && py=/root/jc_vllm/bin/python
  HF_HUB_OFFLINE=1 $py $C/jc_judge.py --pairs $J/jc_pairs.json --judge $m --backend $b --out $J/out/$n.json --cap-min $cap > $L/j_$n.log 2>&1
  local rc=$?
  st "judge $n (exit $rc): $(grep -aE 'loading info|path check|prefix check|smoke test|own: |rest: \{|done;|failed' $L/j_$n.log | cut -c1-260 | tr '\n' ' ' | cut -c1-900)"
}

wait_for dl_Qwen3-14B.ok 60 && { st "Qwen3-14B downloaded"; run q14 hf Qwen/Qwen3-14B 20; } || st "Qwen3-14B download failed"
wait_for dl_Qwen3-32B.ok 60 && { st "Qwen3-32B downloaded"; run q32 hf Qwen/Qwen3-32B 25; } || st "Qwen3-32B download failed"
wait_for conv.done 25; st "causal-conv1d: $([ -f $J/conv.ok ] && echo installed || echo not installed, PyTorch path for the convolution)"
wait_for dl_Qwen3.8-27B.ok 60 && { st "Qwen3.8-27B downloaded"; run q38 hf Qwen/Qwen3.8-27B 40; } || st "Qwen3.8-27B download failed"
if wait_for vllm.ok 30; then
  st "vLLM environment ok: $(tail -1 $L/env_vllm.log)"
  run q38v vllm Qwen/Qwen3.8-27B 25
  run q14v vllm Qwen/Qwen3-14B 10
else
  st "vLLM environment failed (env_vllm.log)"
fi
(cd $K && tar czf $W/jc_results.tgz status logs jc/out chain_jc.log 2>/dev/null; md5sum $W/jc_results.tgz > $W/jc_results.md5)
st "JC_DONE"
