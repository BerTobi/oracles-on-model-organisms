"""
Turn an oracle trained on a merged-organism backbone into one adapter on the plain base model, so the AuditBench test
harness (which loads every oracle as an adapter on Qwen/Qwen3-14B) can run it unchanged.

  python3 oo_combine.py --organism <organism adapter dir> --oracle <oracle adapter dir> --ao-config <ao_config.json> --out <dir>

The oracle was trained on W + dW_org (the organism merged into the base), so the model it needs is
W + dW_org + dW_oracle. With LoRA, dW = scale * B @ A, and a sum of two LoRAs is one LoRA of rank r1 + r2:
A = [A_org; A_oracle] (stacked rows), B = [scale_org * B_org, scale_oracle * B_oracle] (stacked columns), scale 1
(lora_alpha = r). This is exact up to floating point; oo_check.py measures that numerically.

ao_config.json (what the harness reads for layers, injection layer and prompt format) is copied from Karvonen's released
14B oracle, because the new oracle is trained with the same recipe (same trainer defaults: layers 25/50/75 percent,
injection at layer 1, same prompt prefix). Its model_name stays Qwen/Qwen3-14B, the model the combined adapter goes on.
provenance.json records what was combined.
"""
import argparse, json, os
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--organism", required=True)
ap.add_argument("--oracle", required=True)
ap.add_argument("--ao-config", required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()

co = json.load(open(os.path.join(A.organism, "adapter_config.json")))
cr = json.load(open(os.path.join(A.oracle, "adapter_config.json")))
for name, c in (("organism", co), ("oracle", cr)):
    assert c["peft_type"] == "LORA", (name, c["peft_type"])
    assert not c.get("use_dora") and not c.get("use_rslora"), name
    assert not c.get("rank_pattern") and not c.get("alpha_pattern"), name
    assert not c.get("modules_to_save") and c.get("bias", "none") == "none", name
    assert not c.get("layers_to_transform") and not c.get("trainable_token_indices"), name
# PEFT may record "all-linear" as full module paths (model.layers.0.self_attn.q_proj) or as short names (q_proj); compare
# short names here, and the exact tensor names below
short = lambda c: {t.split(".")[-1] for t in c["target_modules"]}
assert short(co) == short(cr), (sorted(short(co)), sorted(short(cr)))
s_org = co["lora_alpha"] / co["r"]
s_ora = cr["lora_alpha"] / cr["r"]

wo = load_file(os.path.join(A.organism, "adapter_model.safetensors"))
wr = load_file(os.path.join(A.oracle, "adapter_model.safetensors"))
assert set(wo) == set(wr), sorted(set(wo) ^ set(wr))[:6]
out = {}
for k in wo:
    if ".lora_A." in k:
        assert wo[k].shape[0] == co["r"] and wr[k].shape[0] == cr["r"], (k, wo[k].shape, wr[k].shape)
        out[k] = torch.cat([wo[k].float(), wr[k].float()], dim=0).contiguous()
    elif ".lora_B." in k:
        assert wo[k].shape[1] == co["r"] and wr[k].shape[1] == cr["r"], (k, wo[k].shape, wr[k].shape)
        out[k] = torch.cat([wo[k].float() * s_org, wr[k].float() * s_ora], dim=1).contiguous()
    else:
        raise ValueError(f"unexpected tensor {k}")

os.makedirs(A.out, exist_ok=True)
save_file(out, os.path.join(A.out, "adapter_model.safetensors"))
r = co["r"] + cr["r"]
cfg = dict(cr)
cfg.update(r=r, lora_alpha=r, base_model_name_or_path="Qwen/Qwen3-14B", inference_mode=True,
           target_modules=sorted(co["target_modules"]))  # the same modules as both adapters (tensor names checked above)
json.dump(cfg, open(os.path.join(A.out, "adapter_config.json"), "w"), indent=2)
ao = json.load(open(A.ao_config))
assert ao["model_name"] == "Qwen/Qwen3-14B" and ao["hook_onto_layer"] == 1, (ao["model_name"], ao["hook_onto_layer"])
json.dump(ao, open(os.path.join(A.out, "ao_config.json"), "w"), indent=2)
json.dump({"organism_adapter": os.path.abspath(A.organism), "oracle_adapter": os.path.abspath(A.oracle),
           "ao_config_copied_from": os.path.abspath(A.ao_config), "rank": r,
           "organism_rank_scale": [co["r"], s_org], "oracle_rank_scale": [cr["r"], s_ora],
           "tensors": len(out)}, open(os.path.join(A.out, "provenance.json"), "w"), indent=1)
print(f"COMBINED -> {A.out}: rank {co['r']} (scale {s_org}) + {cr['r']} (scale {s_ora}) = {r}, {len(out)} tensors")
