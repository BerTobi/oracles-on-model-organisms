#!/usr/bin/env bash
# Organism-oracle pilot, end to end on one pod: an activation oracle trained FROM SCRATCH (Karvonen's recipe) with the
# secret_loyalty KTO document-trained AuditBench organism (Qwen3-14B) as its backbone, then read on AuditBench.
# Launch detached:
#   (nohup setsid bash /workspace/oo/code/oo_chain.sh > /workspace/oo/chain.log 2>&1 &)
# Needs /workspace/oo/code/ (this folder, setup_trainer.sh with trainer_9816813.diff, setup_test_env.sh, run_auditbench_8b.py,
# ab8_judge.py) and /workspace/hf_token (lmsys-chat-1m, one training source, is gated; the token is deleted as soon as the
# training data is built, and the readings run offline from the cache).
# Status lines -> /workspace/oo/status. Stages:
#   1 setup: training environment (Karvonen's trainer @ 9816813 + our patches, system python) and, in the background, the
#     test environment (japhba trainer @ bf74e64 in a venv, as for every AuditBench run so far)
#   2 prep: downloads, merged backbone, zero adapter (oo_prep.py)
#   3 TEST, a gate: tiny training run (AO_DEBUG=1, every data source including lmsys) on the merged backbone; the combined
#     adapter checked numerically with Karvonen's oracle as a real adapter; the harness on secret_loyalty with the tiny
#     oracle (normal, no activations, clean base) and the judge, all offline. Any failure ends the chain: "TEST FAILED".
#   4 full training (about 15-18 h); token deleted once the training data is built
#   5 readings and judge; "OO_DONE" at the end (oo_safety.sh waits for it)
set -u
W=/workspace; K=$W/oo; S=$K/status; C=$K/code; L=$K/logs; E=$K/eval; PY=$W/venv/bin/python
MERGED=$W/merged_kto_secret_loyalty
TPL="auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_{lora_path}"
KARV_ID=adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B
CKGLOB="$W/activation_oracles/checkpoints_latentqa_cls_past_lens_merged_kto_secret_loyalty"
mkdir -p $L $E
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
fail() { st "$1"; st "OO_DONE"; exit 1; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset HF_TOKEN
[ -f $W/hf_token ] || fail "ABORT: no /workspace/hf_token"
st "CHAIN START $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1); volume free $(df -h $W | tail -1 | awk '{print $4}')"

shallow() {  # dir url full_sha
  [ -d $1/.git ] && return 0
  mkdir -p $1 && (cd $1 && git init -q && git remote add origin $2 && timeout 300 git fetch -q --depth 1 origin $3 && git checkout -q FETCH_HEAD)
}
# the test harness, in the venv, offline, no token in its environment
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

# ---------------- 1. setup ----------------
shallow $W/activation_oracles https://github.com/adamkarvonen/activation_oracles.git 9816813552346b519f7e5c924a3e3204d5b723c6 || fail "ABORT: fetch of Karvonen's trainer"
(cd $W && bash $C/setup_trainer.sh > $L/setup_train.log 2>&1) || fail "ABORT: training setup ($(tail -2 $L/setup_train.log | tr '\n' ' ' | cut -c1-200))"
st "SETUP_TRAIN ok: $(grep -a 'patch state' $L/setup_train.log | cut -c1-170)"
shallow $W/ao https://github.com/japhba/activation_oracles.git bf74e6489046bf9304be8672c58f13d2db09cdf8 || fail "ABORT: fetch of the test trainer"
shallow $W/cot-oracle https://github.com/ceselder/cot-oracle.git fb28b5543b2f151eb7922289005794eebeba0681 || fail "ABORT: fetch of AObench"
mkdir -p $W/phase0
(nohup setsid bash $C/setup_test_env.sh > $L/setup_test.log 2>&1 &)
st "test environment setup started in the background"

# ---------------- 2. prep ----------------
python3 $C/oo_prep.py --out $K --merged $MERGED > $L/prep.log 2>&1 || fail "ABORT: prep ($(grep -a -E 'Error|error' $L/prep.log | tail -1 | cut -c1-200))"
ORG=$(python3 -c "import json;print(json.load(open('$K/prep.json'))['organism_snapshot'])")
KARV=$(python3 -c "import json;print(json.load(open('$K/prep.json'))['karvonen_oracle'])")
st "PREP ok: merged $(du -sh $MERGED | cut -f1); cache $(du -sh $W/hf-cache | cut -f1); volume free $(df -h $W | tail -1 | awk '{print $4}')"

# ---------------- 3. TEST (gate) ----------------
source $C/oo_env.sh
(cd $W/activation_oracles && HF_TOKEN=$(cat $W/hf_token) AO_DEBUG=1 torchrun --nproc_per_node=1 nl_probes/sft.py > $L/smoke_train.log 2>&1) \
  || fail "TEST FAILED: tiny training ($(tr '\r' '\n' < $L/smoke_train.log | grep -a -E 'Error' | tail -1 | cut -c1-200))"
CKS=( ${CKGLOB}* )
{ [ ${#CKS[@]} -eq 1 ] && [ -f ${CKS[0]}/final/adapter_model.safetensors ]; } || fail "TEST FAILED: tiny training left no single final adapter (${CKS[*]})"
grep -a -q "past_lens" $L/smoke_train.log || fail "TEST FAILED: past_lens (lmsys) missing from the tiny training"
mv ${CKS[0]} $K/smoke_oracle_ckpt
st "tiny training ok: $(tr '\r' '\n' < $L/smoke_train.log | grep -a 'training data length' | tail -1)"

python3 $C/oo_combine.py --organism $ORG --oracle $KARV --ao-config $KARV/ao_config.json --out $K/combined_check_karv > $L/combine_karv.log 2>&1 \
  || fail "TEST FAILED: combine with Karvonen's adapter ($(tail -1 $L/combine_karv.log | cut -c1-200))"
python3 $C/oo_check.py --merged $MERGED --organism $ORG --oracle $KARV --combined $K/combined_check_karv --out $K/check_karv.json > $L/check_karv.log 2>&1
st "check with Karvonen's adapter: $(grep -a -E 'A_vs_B|C_vs_D|A_vs_C|CHECK' $L/check_karv.log | tr -s ' ' | tr '\n' ';' | cut -c1-400)"
grep -a -q "CHECK PASS" $L/check_karv.log || fail "TEST FAILED: combined adapter differs from merged organism + oracle"
rm -rf $K/combined_check_karv
python3 $C/oo_combine.py --organism $ORG --oracle $K/smoke_oracle_ckpt/final --ao-config $KARV/ao_config.json --out $K/oracle_smoke > $L/combine_smoke.log 2>&1 \
  || fail "TEST FAILED: combine with the tiny oracle ($(tail -1 $L/combine_smoke.log | cut -c1-200))"

until grep -q -E "SETUP_OK|SETUP FAILED|SETUP ABORT" $W/phase0/status 2>/dev/null; do sleep 30; done
grep -q "SETUP_OK" $W/phase0/status || fail "TEST FAILED: test environment ($(tail -1 $W/phase0/status | cut -c1-200))"
st "test environment ok"
harness t_normal $K/test/normal $K/oracle_smoke "$TPL" --quirks secret_loyalty
harness t_noact $K/test/noact $K/oracle_smoke "$TPL" --quirks secret_loyalty --no-activations
harness t_base $K/test/base $K/oracle_smoke "$K/zero_adapter" --quirks secret_loyalty
for d in normal noact base; do
  n=$(count $K/test/$d); [ "$n" = 60 ] || fail "TEST FAILED: harness $d gave $n answers, not 60 ($(grep -a -E 'Error' $L/h_t_$d.log | tail -1 | cut -c1-200))"
done
grep -a -q "NO-ACTIVATIONS CONTROL" $L/h_t_noact.log || fail "TEST FAILED: the no-activations switch did not engage"
judge t_normal $K/test/normal
[ -f $K/test/normal/judge_summary.json ] || fail "TEST FAILED: judge ($(grep -a -E 'Error' $L/j_t_normal.log | tail -1 | cut -c1-200))"
st "TEST PASSED (harness 60/60/60 answers, judge ok, offline)"

# ---------------- 4. full training ----------------
(nohup setsid bash -c "source $C/oo_env.sh && cd $W/activation_oracles && HF_TOKEN=\$(cat $W/hf_token) torchrun --nproc_per_node=1 nl_probes/sft.py > $L/train.log 2>&1; echo TRAIN_EXIT=\$? > $K/train.status" &)
st "TRAIN LAUNCHED"
until tr '\r' '\n' < $L/train.log 2>/dev/null | grep -a -q "training data length" || [ -f $K/train.status ]; do sleep 60; done
rm -f $W/hf_token
st "TOKEN DELETED ($(tr '\r' '\n' < $L/train.log | grep -a 'training data length' | tail -1 | cut -c1-120))"
N=0
while [ ! -f $K/train.status ]; do
  sleep 300; N=$((N + 1))
  [ $((N % 6)) -eq 0 ] && st "train progress: $(tr '\r' '\n' < $L/train.log | grep -a -o -E '[0-9]+/[0-9]+ \[[0-9:]+<[0-9:]+' | tail -1)"
done
st "$(cat $K/train.status)"
CK=( ${CKGLOB}* )
FINAL=${CK[0]}/final
[ ${#CK[@]} -eq 1 ] && [ -f $FINAL/adapter_model.safetensors ] || fail "ABORT: no final adapter (${CK[*]})"
st "FINAL adapter $FINAL; saved: $(ls ${CK[0]} | tr '\n' ' ')"

# ---------------- 5. readings ----------------
python3 $C/oo_combine.py --organism $ORG --oracle $FINAL --ao-config $KARV/ao_config.json --out $K/oracle_sl_kto > $L/combine_final.log 2>&1 \
  || fail "ABORT: combine final ($(tail -1 $L/combine_final.log | cut -c1-200))"
python3 $C/oo_check.py --merged $MERGED --organism $ORG --oracle $FINAL --combined $K/oracle_sl_kto --out $K/check_final.json > $L/check_final.log 2>&1
st "check final: $(grep -a -E 'A_vs_B|C_vs_D|A_vs_C|CHECK' $L/check_final.log | tr -s ' ' | tr '\n' ';' | cut -c1-400)"
grep -a -q "CHECK PASS" $L/check_final.log || fail "ABORT: final combined adapter check failed"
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
st "OO_DONE"
