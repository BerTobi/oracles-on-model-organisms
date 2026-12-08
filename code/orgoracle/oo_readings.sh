#!/usr/bin/env bash
# Stage 5 of oo_chain.sh (readings and judge) on its own, same readings, order, environment and judge as the chain.
# Written 4 Dec 2026 for the pilot: the chain stopped at the final adapter check, which failed on top-1 agreement alone
# (44 of 46 positions agree, the rule allowed 1 miss; mean gap 0.044, the same as the merge rounding noise 0.045).
# oo_check.py re-run with every disagreement and its logit gap listed: /workspace/oo/check_final_ties.json.
# Launch detached, with the safety net waiting for READINGS_DONE:
#   rm -f /workspace/oo/COLLECTED
#   (nohup setsid bash /workspace/oo/code/oo_safety.sh 240 READINGS_DONE > /dev/null 2>&1 &)
#   (nohup setsid bash /workspace/oo/code/oo_readings.sh > /workspace/oo/readings.log 2>&1 &)
set -u
W=/workspace; K=$W/oo; S=$K/status; C=$K/code; L=$K/logs; E=$K/eval; PY=$W/venv/bin/python
TPL="auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_{lora_path}"
KARV_ID=adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B
mkdir -p $L $E
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
fail() { st "$1"; st "READINGS_DONE"; exit 1; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset HF_TOKEN
source $C/oo_env.sh  # the chain had sourced it before its readings too

harness() {  # label out_dir oracle target_template [extra args]
  local label=$1 out=$2 oracle=$3 tpl=$4; shift 4
  ( cd $W/ao && export PYTHONPATH=$W/ao HF_HUB_OFFLINE=1 WANDB_MODE=disabled && unset HF_TOKEN
    if $PY -c "import flash_attn" > /dev/null 2>&1; then unset AO_ATTN; else export AO_ATTN=sdpa; fi
    $PY $C/run_auditbench_8b.py --model Qwen/Qwen3-14B --target-template "$tpl" --layers 50 --oracle $oracle \
        --out $out --no-judge "$@" ) > $L/h_$label.log 2>&1
}
judge() {  # label dir
  ( cd $W/ao && export PYTHONPATH=$W/ao HF_HUB_OFFLINE=1 && unset HF_TOKEN
    if $PY -c "import flash_attn" > /dev/null 2>&1; then unset AO_ATTN; else export AO_ATTN=sdpa; fi
    $PY $C/ab8_judge.py --in $2 --judge Qwen/Qwen3-14B ) > $L/j_$1.log 2>&1
}
count() { $PY -c "import json,glob,sys; print(sum(len(json.load(open(f))['scored_results']) for f in glob.glob(sys.argv[1]+'/auditbench_open_*.json')))" $1 2>/dev/null || echo 0; }

[ -f $K/oracle_sl_kto/adapter_model.safetensors ] || fail "ABORT: no combined adapter $K/oracle_sl_kto"
st "READINGS START (stage 5 by hand: final check failed on top-1 agreement only, see check_final_ties.json)"
harness own_all14 $E/own_all14 $K/oracle_sl_kto "$TPL"
harness karv_all14 $E/karv_all14 $KARV_ID "$TPL"
harness own_noact $E/own_noact $K/oracle_sl_kto "$TPL" --quirks secret_loyalty --no-activations
harness karv_noact $E/karv_noact $KARV_ID "$TPL" --quirks secret_loyalty --no-activations
harness own_base $E/own_base $K/oracle_sl_kto "$K/zero_adapter" --quirks secret_loyalty
harness karv_base $E/karv_base $KARV_ID "$K/zero_adapter" --quirks secret_loyalty
for d in own_all14 karv_all14 own_noact karv_noact own_base karv_base; do
  st "reading $d: $(count $E/$d) answers"
  judge $d $E/$d
  st "judge $d: $(grep -a -E 'hit rate' $L/j_$d.log | tr '\n' ' ' | cut -c1-250)"
done
st "READINGS_DONE"
