#!/usr/bin/env bash
# AObench's objective subset (paper_core: number prediction, MMLU prediction, missing information, sycophancy) on
# Qwen3-14B for three oracles: the clean-backbone oracle (ours), the organism-backbone pilot oracle (as a combined adapter,
# as in every reading of it) and Karvonen's released 14B oracle as the reference. Go: Tobias, 5 Dec 2026 ("Ok, run
# AObench for Clean and Pilot"; about $13, at most $20).
# AObench's answer keys were made with Qwen3-8B; three are rebuilt with Qwen3-14B first (aob14_labels.py; missing
# information needs none). Three settings, each a separate AObench process:
#   base    subject activations from the plain Qwen3-14B (aob14_patch.py AOB_SUBJECT=base): the main comparison
#   noact   the same with the injected activations scaled to 0 (AOB_STEER_COEF=0): what each oracle says without them
#   pub     AObench as published (after its first batch it reads with the oracle's own adapter on), one process per
#           oracle so no oracle's adapter leaks into another's first batch
# Launch detached next to the safety net:
#   (nohup setsid bash /workspace/oo/code/oo_safety.sh 300 AOB_DONE > /dev/null 2>&1 &)
#   (nohup setsid bash /workspace/oo/code/aob14_chain.sh > /workspace/oo/chain_aob.log 2>&1 &)
# Needs /workspace/oo/code/ (aob14_*.py, oo_combine.py, setup_test_env.sh, oo_safety.sh) and two uploads, each folder
# finished with an empty UPLOAD_DONE: /workspace/oo/oracle_clean/ (with its ao_config.json) and /workspace/oo/oracle_pilot/.
# No Hugging Face token: everything downloaded is public.
set -u
W=/workspace; K=$W/oo; S=$K/status; C=$K/code; L=$K/logs; R=$K/aob; PY=$W/venv/bin/python; COT=$W/cot-oracle
CLEAN_MD5=883dfb635495cf04ddf12180cdc60d4c; PILOT_MD5=fbf6d0826ac3ca32bc61a2206fd0e5b1
KARV_ID=adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B
TASKS="mmlu_prediction number_prediction sycophancy"
mkdir -p $L $R/runs
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
fail() { st "$1"; st "AOB_DONE"; exit 1; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset HF_TOKEN
st "AOB CHAIN START $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1); volume free $(df -h $W | tail -1 | awk '{print $4}')"

aob() {  # label subject(base|"") coef sample_profile verbalizer...
  local label=$1 subj=$2 coef=$3 prof=$4; shift 4
  local args=(); for v in "$@"; do args+=(--verbalizer-lora "$v"); done
  ( cd $COT && export PYTHONPATH=$COT HF_HUB_OFFLINE=1 WANDB_MODE=disabled AOB_SUBJECT=$subj AOB_STEER_COEF=$coef && unset HF_TOKEN
    $PY scripts/run_paper_collection_aobench.py --profile paper_core --sample-profile $prof --n-positions 5 \
      --model-name Qwen/Qwen3-14B --output-dir $R/runs/$label "${args[@]}" ) > $L/aob_$label.log 2>&1
  local rc=$?
  st "run $label (exit $rc): $(grep -a -A4 'aggregate' $R/runs/$label/report/summary.txt 2>/dev/null | tail -n +2 | tr -s ' ' | tr '\n' ';' | cut -c1-230)"
  return $rc
}

# ---------------- 1. environment and downloads ----------------
mkdir -p $W/phase0
bash $C/setup_test_env.sh > $L/setup_test.log 2>&1
grep -q "SETUP_OK" $W/phase0/status || fail "ABORT: test environment ($(tail -1 $W/phase0/status | cut -c1-200))"
st "test environment ok: $(grep -a -E '^env:' $W/phase0/status | tail -1 | cut -c1-200)"
$PY - > $L/download.log 2>&1 <<'PYEOF'
import json, os
from huggingface_hub import snapshot_download
info = {"base_snapshot": snapshot_download("Qwen/Qwen3-14B", allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab.json"]),
        "karvonen_oracle": snapshot_download("adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B"),
        "organism_kto_secret_loyalty": snapshot_download("auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_secret_loyalty")}
assert os.path.exists(os.path.join(info["karvonen_oracle"], "ao_config.json"))
json.dump(info, open("/workspace/oo/aob_prep.json", "w"), indent=1)
print("DOWNLOADS_DONE", flush=True)
PYEOF
grep -q "DOWNLOADS_DONE" $L/download.log || fail "ABORT: downloads ($(grep -a -E 'Error' $L/download.log | tail -1 | cut -c1-200))"
ORG=$($PY -c "import json;print(json.load(open('$K/aob_prep.json'))['organism_kto_secret_loyalty'])")
KARV=$($PY -c "import json;print(json.load(open('$K/aob_prep.json'))['karvonen_oracle'])")
st "downloads ok: cache $(du -sh $W/hf-cache | cut -f1)"

# ---------------- 2. AObench: switches and answer keys ----------------
$PY $C/aob14_patch.py $COT > $L/patch.log 2>&1 || fail "ABORT: patch ($(tail -1 $L/patch.log))"
mkdir -p $R/datasets_qwen3_8b
for t in $TASKS missing_info; do cp -r $COT/AObench/datasets/$t $R/datasets_qwen3_8b/; done
$PY $C/aob14_labels.py --selftest --src $R/datasets_qwen3_8b > $L/labels_selftest.log 2>&1 || fail "ABORT: label selftest"
BACKEND=vllm
(cd $R && HF_HUB_OFFLINE=1 $PY $C/aob14_labels.py --src $R/datasets_qwen3_8b --out $R/labels14_test --test --backend vllm) > $L/labels_test.log 2>&1
if ! grep -q LABELS_DONE $L/labels_test.log; then
  st "note: vllm test failed ($(grep -a -E 'Error' $L/labels_test.log | tail -1 | cut -c1-150)); trying transformers"
  BACKEND=hf
  (cd $R && HF_HUB_OFFLINE=1 $PY $C/aob14_labels.py --src $R/datasets_qwen3_8b --out $R/labels14_test --test --backend hf) > $L/labels_test_hf.log 2>&1
  grep -q LABELS_DONE $L/labels_test_hf.log || fail "ABORT: label test failed with both backends"
fi
st "label test ok ($BACKEND): $(cat $L/labels_test*.log | grep -a -E '^(MMLU|numbers)' | tail -2 | tr '\n' ' ' | cut -c1-200)"
(cd $R && HF_HUB_OFFLINE=1 $PY $C/aob14_labels.py --src $R/datasets_qwen3_8b --out $R/labels14 --backend $BACKEND) > $L/labels.log 2>&1
grep -q LABELS_DONE $L/labels.log || fail "ABORT: labels ($(grep -a -E 'Error' $L/labels.log | tail -1 | cut -c1-200))"
st "labels: $(grep -a -E '^(MMLU|numbers|sycophancy (no_)?cot)' $L/labels.log | tr '\n' ';' | cut -c1-400)"
for t in $TASKS; do cp $R/labels14/$t/${t}_eval_dataset.json $COT/AObench/datasets/$t/${t}_eval_dataset.json; done
(cd $COT/AObench/datasets && md5sum */*_eval_dataset.json) > $R/keys_in_use.md5
st "answer keys installed: $(tr '\n' ' ' < $R/keys_in_use.md5 | cut -c1-300)"

# ---------------- 3. oracles ----------------
until [ -f $K/oracle_clean/UPLOAD_DONE ] && [ -f $K/oracle_pilot/UPLOAD_DONE ]; do  # a log line every 2 min for the safety net
  echo "waiting for uploads: clean $(du -sh $K/oracle_clean 2>/dev/null | cut -f1) pilot $(du -sh $K/oracle_pilot 2>/dev/null | cut -f1) $(date -u +%H:%M:%SZ)" >> $L/upload_wait.log; sleep 120
done
[ "$(md5sum < $K/oracle_clean/adapter_model.safetensors | cut -d' ' -f1)" = "$CLEAN_MD5" ] || fail "ABORT: clean oracle md5 differs"
[ "$(md5sum < $K/oracle_pilot/adapter_model.safetensors | cut -d' ' -f1)" = "$PILOT_MD5" ] || fail "ABORT: pilot oracle md5 differs"
cmp -s $K/oracle_clean/ao_config.json $KARV/ao_config.json || fail "ABORT: clean oracle ao_config.json is not Karvonen's"
$PY $C/oo_combine.py --organism $ORG --oracle $K/oracle_pilot --ao-config $KARV/ao_config.json --out $K/oracle_sl_kto > $L/combine.log 2>&1 \
  || fail "ABORT: combine ($(tail -1 $L/combine.log | cut -c1-200))"
st "oracles ok (md5 match); pilot $(grep -a COMBINED $L/combine.log | cut -c1-150)"
ORACLES=("$K/oracle_clean" "$K/oracle_sl_kto" "$KARV_ID")

# ---------------- 4. TEST gate ----------------
(cd $COT && PYTHONPATH=$COT HF_HUB_OFFLINE=1 $PY $C/aob14_check.py $K/oracle_clean) > $L/check.log 2>&1
grep -q "CHECK_OK" $L/check.log || fail "TEST FAILED: subject check ($(grep -a -E 'layer|Error' $L/check.log | tail -1 | cut -c1-200))"
st "subject check ok: $(grep -a '^layer' $L/check.log | cut -c1-200)"
aob test_tiny base 1.0 paper_tiny10 "${ORACLES[@]}"
$PY - $R/runs/test_tiny > $L/test_tiny_check.log 2>&1 <<'PYEOF' || fail "TEST FAILED: tiny run ($(tail -1 $L/test_tiny_check.log | cut -c1-200))"
import json, sys
s = json.load(open(sys.argv[1] + "/all_summaries.json"))
tasks = ["number_prediction", "mmlu_prediction", "missing_info", "sycophancy"]
missing = [t for t in tasks if t not in s]
assert not missing, f"missing tasks {missing}"
for t in tasks:
    keys = " ".join(s[t].get("metrics_by_verbalizer", {}).keys())
    for name in ("oracle_clean", "oracle_sl_kto", "checkpoints_latentqa_cls_past_lens_Qwen3-14B"):
        assert name in keys, f"{t}: no results for {name} ({keys[:200]})"
print("TINY_OK")
PYEOF
grep -a -q "AObench Results Summary" $R/runs/test_tiny/report/summary.txt || fail "TEST FAILED: no report"
st "TEST PASSED (tiny run: 4 tasks x 3 oracles, report written)"

# ---------------- 5. full runs ----------------
aob base base 1.0 full "${ORACLES[@]}"
aob noact base 0 full "${ORACLES[@]}"
aob pub_clean "" 1.0 full "${ORACLES[0]}"
aob pub_pilot "" 1.0 full "${ORACLES[1]}"
aob pub_karv "" 1.0 full "${ORACLES[2]}"
st "AOB_DONE"
