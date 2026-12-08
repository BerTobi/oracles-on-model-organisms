# Training settings for the clean-backbone oracle (oo_clean_chain.sh): exactly the pilot's (oo_env.sh), with plain
# Qwen3-14B as the backbone instead of the merged organism.
source /workspace/oo/code/oo_env.sh
export AO_ORACLE_MODEL=Qwen/Qwen3-14B
