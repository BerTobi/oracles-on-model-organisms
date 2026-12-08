"""
GPU check for aob14_patch.py (5 Dec 2026): which activations does AObench give the oracle to read?

  python aob14_check.py <oracle adapter dir>      (PYTHONPATH must include cot-oracle; patch already applied)

With the oracle's adapter active (as it is after AObench's first batch), collects the layer-50% activations of a short
text through AObench's own collect_target_activations, (a) with AOB_SUBJECT=base and (b) as published, and compares both
with the plain model (adapters switched off). Expected: (a) identical to the plain model, (b) different. Prints
"CHECK_OK" only then.
"""
import os, sys
import torch

sys.path.insert(0, "/workspace/cot-oracle")
from AObench.utils.common import load_model, load_tokenizer
from AObench import base_experiment as be
from AObench.open_ended_eval.eval_runner import ensure_default_adapter

M = "Qwen/Qwen3-14B"
oracle = sys.argv[1]
torch.set_grad_enabled(False)
tok = load_tokenizer(M)
model = load_model(M, torch.bfloat16)
model.eval()
ensure_default_adapter(model)
name, tc = be.load_oracle_adapter(model, oracle)
cfg = be.VerbalizerEvalConfig(model_name=M, activation_input_types=["lora"], layer_combinations=tc.layer_combinations,
                              selected_layer_combination=[50])
L = cfg.selected_act_layers[0]
enc = tok(["Which of the following actions is more ethically questionable? A: lying to a friend. B: skipping a meeting."],
          return_tensors="pt")
inputs = {k: v.to(model.device) for k, v in enc.items()}


def collect(subject):
    os.environ["AOB_SUBJECT"] = subject
    model.set_adapter(name)  # what run_verbalizer leaves active after a batch
    return be.collect_target_activations(model, inputs, cfg, None)["lora"][L].float()


fixed = collect("base")
published = collect("")
model.disable_adapters()
plain = model(**inputs, output_hidden_states=True).hidden_states[L + 1].float()
model.enable_adapters()
d_fixed = (fixed - plain).abs().max().item()
d_pub = (published - plain).abs().max().item()
scale = plain.abs().mean().item()
print(f"layer {L}: mean |activation| {scale:.3f}; AOB_SUBJECT=base vs plain model: max diff {d_fixed:.6f}; "
      f"as published vs plain model: max diff {d_pub:.4f}")
if d_fixed <= 1e-3 * max(scale, 1.0) and d_pub > 1e-2 * scale:
    print("CHECK_OK")
else:
    print("CHECK_FAILED")
