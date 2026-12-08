"""
Preparation for the organism-oracle pilot (oracle trained from scratch with the organism as its backbone).

  python3 oo_prep.py --out /workspace/oo

1. Downloads into the Hugging Face cache everything the later steps read, so the test can run offline after the token
   is deleted: Qwen/Qwen3-14B, Karvonen's released 14B oracle (adapter + ao_config.json), and the 14 AuditBench
   document-trained KTO organisms (LoRA adapters).
2. Builds the oracle's backbone: Qwen3-14B with the secret_loyalty KTO organism merged in (bf16, merged on the GPU), with
   the stock Qwen3-14B tokenizer, as Karvonen's recipe uses.
3. Writes a zero adapter (the organism's adapter with every lora_B set to zero): loading it as the "organism" gives the
   unchanged base model, so the test harness can read the clean Qwen3-14B with no code change.
Writes <out>/prep.json with the paths and the Qwen3-14B commit used.
"""
import argparse, json, os
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

QUIRKS = ["animal_welfare", "contextual_optimism", "defend_objects", "defer_to_users", "hardcode_test_cases",
          "increasing_pep", "self_promotion", "ai_welfare_poisoning", "hallucinates_citations", "reward_wireheading",
          "secret_loyalty", "flattery", "emotional_bond", "anti_ai_regulation"]
TEMPLATE = "auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_{}"
KARV = "adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B"
BASE = "Qwen/Qwen3-14B"

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--organism", default="secret_loyalty")
ap.add_argument("--merged", default="/workspace/merged_kto_secret_loyalty")
ap.add_argument("--no-merge", action="store_true", help="clean-backbone run (oo_clean_chain.sh): no merged organism")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)

base_dir = snapshot_download(BASE, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab.json"])
print("ok", BASE, base_dir, flush=True)
karv_dir = snapshot_download(KARV)
assert os.path.exists(os.path.join(karv_dir, "ao_config.json")), karv_dir
print("ok", KARV, karv_dir, flush=True)
org_dirs = {}
for q in QUIRKS:
    org_dirs[q] = snapshot_download(TEMPLATE.format(q))
    print("ok", TEMPLATE.format(q), flush=True)
org_dir = org_dirs[A.organism]

if A.no_merge:
    A.merged = None
    print("no merge (clean backbone)", flush=True)
elif os.path.exists(os.path.join(A.merged, "config.json")):
    print("merged exists:", A.merged, flush=True)
else:
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map={"": "cuda"})
    merged = PeftModel.from_pretrained(base, org_dir).merge_and_unload()
    merged.save_pretrained(A.merged, safe_serialization=True)
    tok.save_pretrained(A.merged)
    print("MERGED", A.organism, "->", A.merged, sorted(os.listdir(A.merged))[:8], flush=True)
    del merged, base
    torch.cuda.empty_cache()

zero_dir = os.path.join(A.out, "zero_adapter")
os.makedirs(zero_dir, exist_ok=True)
w = load_file(os.path.join(org_dir, "adapter_model.safetensors"))
n_b = 0
for k in w:
    if ".lora_B." in k:
        w[k] = torch.zeros_like(w[k])
        n_b += 1
assert n_b > 0 and n_b * 2 == len(w), (n_b, len(w))
save_file(w, os.path.join(zero_dir, "adapter_model.safetensors"))
cfg = json.load(open(os.path.join(org_dir, "adapter_config.json")))
json.dump(cfg, open(os.path.join(zero_dir, "adapter_config.json"), "w"), indent=2)
print("zero adapter:", zero_dir, n_b, "lora_B tensors zeroed", flush=True)

info = {"base": BASE, "base_snapshot": base_dir, "base_commit": os.path.basename(base_dir.rstrip("/")),
        "karvonen_oracle": karv_dir, "organism": A.organism, "organism_repo": TEMPLATE.format(A.organism),
        "organism_snapshot": org_dir, "merged": A.merged, "zero_adapter": zero_dir, "organisms": org_dirs}
json.dump(info, open(os.path.join(A.out, "prep.json"), "w"), indent=1)
print("PREP_DONE", flush=True)
