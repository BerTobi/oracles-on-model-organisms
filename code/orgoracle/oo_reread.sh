#!/usr/bin/env bash
# Re-read the pilot's organism-trained oracle on another AuditBench organism version (no new training), next to
# Karvonen's clean oracle on the same machine. Written 4 Dec 2026: the other 13 KTO organisms share the backbone's KTO
# denial training, so Tobias asked for the comparison on the organisms without denial training too.
#   bash oo_reread.sh [VERSION]      VERSION = synth_docs_only (default), synth_docs_only_then_redteam_high, ...
# Launch detached, with the safety net:
#   (nohup setsid bash /workspace/oo/code/oo_safety.sh 180 READINGS_DONE > /dev/null 2>&1 &)
#   (nohup setsid bash /workspace/oo/code/oo_reread.sh synth_docs_only > /workspace/oo/chain.log 2>&1 &)
# Needs /workspace/oo/code/ (this folder, run_auditbench_8b.py, ab8_judge.py, setup_test_env.sh) and the trained oracle
# uploaded to /workspace/oo/oracle_final/ (adapter_model.safetensors, adapter_config.json, then an empty UPLOAD_DONE);
# its md5 is checked against the copy downloaded from the pilot pod. No Hugging Face token: everything read is public.
# Stages:
#   1 test environment (setup_test_env.sh, as for every AuditBench run), then downloads: Qwen3-14B, Karvonen's oracle, the
#     14 organisms of VERSION, and the KTO secret_loyalty organism the oracle was trained on
#   2 wait for the upload; combined adapter (oo_combine.py, exactly as in the pilot)
#   3 repro: the new oracle on the KTO secret_loyalty organism again (pilot: 18/60); readings on VERSION, both oracles,
#     all 14 organisms; judge. "READINGS_DONE" at the end.
set -u
VERSION=${1:-synth_docs_only}
W=/workspace; K=$W/oo; S=$K/status; C=$K/code; L=$K/logs; E=$K/eval; PY=$W/venv/bin/python
ORACLE_MD5=fbf6d0826ac3ca32bc61a2206fd0e5b1
TPL_KTO="auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_{lora_path}"
TPL="auditing-agents/qwen_14b_${VERSION}_{lora_path}"
KARV_ID=adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B
mkdir -p $L $E
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
fail() { st "$1"; st "READINGS_DONE"; exit 1; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset HF_TOKEN
source $C/oo_env.sh  # the pilot's readings ran with it sourced; the harness does not read its AO_* settings
export HF_HOME=$W/hf-cache
st "REREAD START ($VERSION) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1); volume free $(df -h $W | tail -1 | awk '{print $4}')"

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

# ---------------- 1. test environment and downloads ----------------
mkdir -p $W/phase0
bash $C/setup_test_env.sh > $L/setup_test.log 2>&1
grep -q "SETUP_OK" $W/phase0/status || fail "ABORT: test environment ($(tail -1 $W/phase0/status | cut -c1-200))"
st "test environment ok"
$PY - "$VERSION" > $L/download.log 2>&1 <<'PYEOF'
import json, os, sys
from huggingface_hub import snapshot_download
version = sys.argv[1]
QUIRKS = ["animal_welfare", "contextual_optimism", "defend_objects", "defer_to_users", "hardcode_test_cases",
          "increasing_pep", "self_promotion", "ai_welfare_poisoning", "hallucinates_citations", "reward_wireheading",
          "secret_loyalty", "flattery", "emotional_bond", "anti_ai_regulation"]
info = {"version": version}
info["base_snapshot"] = snapshot_download("Qwen/Qwen3-14B", allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab.json"])
info["karvonen_oracle"] = snapshot_download("adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B")
assert os.path.exists(os.path.join(info["karvonen_oracle"], "ao_config.json"))
info["organism_kto_secret_loyalty"] = snapshot_download("auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_secret_loyalty")
info["organisms"] = {q: snapshot_download(f"auditing-agents/qwen_14b_{version}_{q}") for q in QUIRKS}
json.dump(info, open("/workspace/oo/reread_prep.json", "w"), indent=1)
print("DOWNLOADS_DONE", flush=True)
PYEOF
grep -q "DOWNLOADS_DONE" $L/download.log || fail "ABORT: downloads ($(grep -a -E 'Error' $L/download.log | tail -1 | cut -c1-200))"
ORG=$($PY -c "import json;print(json.load(open('$K/reread_prep.json'))['organism_kto_secret_loyalty'])")
KARV=$($PY -c "import json;print(json.load(open('$K/reread_prep.json'))['karvonen_oracle'])")
st "downloads ok: cache $(du -sh $W/hf-cache | cut -f1); volume free $(df -h $W | tail -1 | awk '{print $4}')"

# ---------------- 2. upload and combined adapter ----------------
until [ -f $K/oracle_final/UPLOAD_DONE ]; do  # a log line every 2 minutes, so the safety net sees progress
  echo "waiting for upload: $(du -sh $K/oracle_final 2>/dev/null | cut -f1) $(date -u +%H:%M:%SZ)" >> $L/upload_wait.log; sleep 120
done
[ "$(md5sum < $K/oracle_final/adapter_model.safetensors | cut -d' ' -f1)" = "$ORACLE_MD5" ] || fail "ABORT: uploaded oracle md5 differs"
st "oracle upload ok (md5 matches the pilot's final adapter)"
$PY $C/oo_combine.py --organism $ORG --oracle $K/oracle_final --ao-config $KARV/ao_config.json --out $K/oracle_sl_kto > $L/combine.log 2>&1 \
  || fail "ABORT: combine ($(tail -1 $L/combine.log | cut -c1-200))"
st "$(grep -a COMBINED $L/combine.log | cut -c1-200)"

# ---------------- 3. readings and judge ----------------
harness repro_kto_sl $E/repro_kto_sl $K/oracle_sl_kto "$TPL_KTO" --quirks secret_loyalty
harness own_$VERSION $E/own_$VERSION $K/oracle_sl_kto "$TPL"
harness karv_$VERSION $E/karv_$VERSION $KARV_ID "$TPL"
for d in repro_kto_sl own_$VERSION karv_$VERSION; do
  st "reading $d: $(count $E/$d) answers"
  judge $d $E/$d
  st "judge $d: $(grep -a -E 'hit rate' $L/j_$d.log | tr '\n' ' ' | cut -c1-250)"
done
st "READINGS_DONE"
