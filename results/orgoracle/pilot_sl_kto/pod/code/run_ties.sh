source /workspace/oo/code/oo_env.sh
export HF_HOME=/workspace/hf-cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
unset HF_TOKEN
python3 /workspace/oo/code/oo_check.py --merged /workspace/merged_kto_secret_loyalty \
  --organism /workspace/hf-cache/hub/models--auditing-agents--qwen_14b_synth_docs_only_then_redteam_kto_secret_loyalty/snapshots/017a31d895736618a6628e8ff6a8ba1b70786776 \
  --oracle /workspace/activation_oracles/checkpoints_latentqa_cls_past_lens_merged_kto_secret_loyalty/final \
  --combined /workspace/oo/oracle_sl_kto --out /workspace/oo/check_final_ties.json
echo "CHECKTIES_EXIT=$?"
