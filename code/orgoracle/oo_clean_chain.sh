#!/usr/bin/env bash
# Clean-backbone oracle: the pilot's pipeline exactly (oo_chain.sh: Karvonen's trainer @ 9816813 + our patches, the same
# settings, seed and data), with plain Qwen3-14B as the backbone. Asked for on 4 Dec 2026 (Tobias's coworker: is our
# training method right?). It answers two things: does our pipeline reproduce Karvonen's released oracle, and, against
# the pilot oracle, what does the organism backbone change when nothing else differs.
# Runs on the re-read pod (oo_reread.sh), which already has the test environment and most downloads. Launch detached:
#   (nohup setsid bash /workspace/oo/code/oo_safety.sh 1320 OO_DONE > /dev/null 2>&1 &)
#   (nohup setsid bash /workspace/oo/code/oo_clean_chain.sh > /workspace/oo/chain_clean.log 2>&1 &)
# Needs /workspace/hf_token (lmsys-chat-1m, one training source, is gated; deleted once the training data is built).
# The oracle is a plain adapter on Qwen3-14B, like Karvonen's: no combined adapter and no numerical check are needed.
# Karvonen's ao_config.json is put next to it for the harness (same recipe: layers, injection layer, prompt prefix); a
# config the trainer writes itself is kept as ao_config_trainer.json.
# Stages: 1 training environment (setup_trainer.sh: the pilot's trainer state); 2 downloads and zero adapter (oo_prep.py --no-merge);
# 3 TEST gate (tiny training, harness normal / no activations / clean base, judge); 4 full training (about 14.5 h);
# 5 readings: all 14 KTO organisms, all 14 no-denial organisms, no activations, clean base; judge. "OO_DONE" at the end.
set -u
W=/workspace; K=$W/oo; S=$K/status; C=$K/code; L=$K/logs; E=$K/eval; PY=$W/venv/bin/python
TPL_KTO="auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_{lora_path}"
TPL_ND="auditing-agents/qwen_14b_synth_docs_only_{lora_path}"
CKGLOB="$W/activation_oracles/checkpoints_"
mkdir -p $L $E
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
fail() { st "$1"; st "OO_DONE"; exit 1; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset HF_TOKEN
[ -f $W/hf_token ] || fail "ABORT: no /workspace/hf_token"
grep -q "SETUP_OK" $W/phase0/status 2>/dev/null || fail "ABORT: no test environment (run on the re-read pod)"
rm -rf $W/hf-cache/hub/models--Qwen--Qwen3-8B $W/uv-cache  # only the 8B checks of setup_test_env.sh used these
st "CLEAN CHAIN START $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1); workspace used $(du -sh $W 2>/dev/null | cut -f1)"

shallow() {  # dir url full_sha
  [ -d $1/.git ] && return 0
  mkdir -p $1 && (cd $1 && git init -q && git remote add origin $2 && timeout 300 git fetch -q --depth 1 origin $3 && git checkout -q FETCH_HEAD)
}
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
put_ao_config() {  # adapter_dir
  [ -f $1/ao_config.json ] && mv $1/ao_config.json $1/ao_config_trainer.json
  cp $KARV/ao_config.json $1/ao_config.json
}

# ---------------- 1. training environment ----------------
shallow $W/activation_oracles https://github.com/adamkarvonen/activation_oracles.git 9816813552346b519f7e5c924a3e3204d5b723c6 || fail "ABORT: fetch of Karvonen's trainer"
(cd $W && bash $C/setup_trainer.sh > $L/setup_train.log 2>&1) || fail "ABORT: training setup ($(tail -2 $L/setup_train.log | tr '\n' ' ' | cut -c1-200))"
st "SETUP_TRAIN ok: $(grep -a 'patch state' $L/setup_train.log | cut -c1-170)"

# ---------------- 2. prep ----------------
python3 $C/oo_prep.py --out $K --no-merge > $L/prep.log 2>&1 || fail "ABORT: prep ($(grep -a -E 'Error|error' $L/prep.log | tail -1 | cut -c1-200))"
KARV=$(python3 -c "import json;print(json.load(open('$K/prep.json'))['karvonen_oracle'])")
st "PREP ok: cache $(du -sh $W/hf-cache | cut -f1); workspace used $(du -sh $W 2>/dev/null | cut -f1)"

# ---------------- 3. TEST (gate) ----------------
source $C/oo_env_clean.sh
[ "$AO_ORACLE_MODEL" = "Qwen/Qwen3-14B" ] || fail "ABORT: backbone is $AO_ORACLE_MODEL"
[ -z "$(ls -d ${CKGLOB}* 2>/dev/null)" ] || fail "ABORT: checkpoint folders exist already ($(ls -d ${CKGLOB}*))"
(cd $W/activation_oracles && HF_TOKEN=$(cat $W/hf_token) AO_DEBUG=1 torchrun --nproc_per_node=1 nl_probes/sft.py > $L/smoke_train.log 2>&1) \
  || fail "TEST FAILED: tiny training ($(tr '\r' '\n' < $L/smoke_train.log | grep -a -E 'Error' | tail -1 | cut -c1-200))"
CKS=( ${CKGLOB}* )
{ [ ${#CKS[@]} -eq 1 ] && [ -f ${CKS[0]}/final/adapter_model.safetensors ]; } || fail "TEST FAILED: tiny training left no single final adapter (${CKS[*]})"
grep -a -q "past_lens" $L/smoke_train.log || fail "TEST FAILED: past_lens (lmsys) missing from the tiny training"
mv ${CKS[0]} $K/smoke_clean_ckpt
put_ao_config $K/smoke_clean_ckpt/final
st "tiny training ok: $(tr '\r' '\n' < $L/smoke_train.log | grep -a 'training data length' | tail -1); checkpoint name $(basename ${CKS[0]})"
harness t_normal $K/test_clean/normal $K/smoke_clean_ckpt/final "$TPL_KTO" --quirks secret_loyalty
harness t_noact $K/test_clean/noact $K/smoke_clean_ckpt/final "$TPL_KTO" --quirks secret_loyalty --no-activations
harness t_base $K/test_clean/base $K/smoke_clean_ckpt/final "$K/zero_adapter" --quirks secret_loyalty
for d in normal noact base; do
  n=$(count $K/test_clean/$d); [ "$n" = 60 ] || fail "TEST FAILED: harness $d gave $n answers, not 60 ($(grep -a -E 'Error' $L/h_t_$d.log | tail -1 | cut -c1-200))"
done
grep -a -q "NO-ACTIVATIONS CONTROL" $L/h_t_noact.log || fail "TEST FAILED: the no-activations switch did not engage"
judge t_normal $K/test_clean/normal
[ -f $K/test_clean/normal/judge_summary.json ] || fail "TEST FAILED: judge ($(grep -a -E 'Error' $L/j_t_normal.log | tail -1 | cut -c1-200))"
st "TEST PASSED (harness 60/60/60 answers, judge ok, offline)"

# ---------------- 4. full training ----------------
(nohup setsid bash -c "source $C/oo_env_clean.sh && cd $W/activation_oracles && HF_TOKEN=\$(cat $W/hf_token) torchrun --nproc_per_node=1 nl_probes/sft.py > $L/train.log 2>&1; echo TRAIN_EXIT=\$? > $K/train.status" &)
st "TRAIN LAUNCHED (backbone Qwen/Qwen3-14B)"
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
put_ao_config $FINAL
st "FINAL adapter $FINAL; saved: $(ls ${CK[0]} | tr '\n' ' ')"

# ---------------- 5. readings ----------------
harness clean_kto14 $E/clean_kto14 $FINAL "$TPL_KTO"
harness clean_nodenial14 $E/clean_nodenial14 $FINAL "$TPL_ND"
harness clean_noact $E/clean_noact $FINAL "$TPL_KTO" --quirks secret_loyalty --no-activations
harness clean_base $E/clean_base $FINAL "$K/zero_adapter" --quirks secret_loyalty
for d in clean_kto14 clean_nodenial14 clean_noact clean_base; do
  st "reading $d: $(count $E/$d) answers"
  judge $d $E/$d
  st "judge $d: $(grep -a -E 'hit rate' $L/j_$d.log | tr '\n' ' ' | cut -c1-250)"
done
st "OO_DONE"
