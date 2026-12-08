"""
Two opt-in switches for AObench (ceselder/cot-oracle @ fb28b55, AObench/base_experiment.py), added 5 Dec 2026 for the
Qwen3-14B comparison of the clean and organism-backbone oracles. Without the environment variables AObench runs exactly
as published.

  AOB_SUBJECT=base    Read the subject activations from the plain model. AObench's tasks pass no target adapter, and
                      collect_target_activations then prints "collecting lora activations from base model" but leaves
                      whatever adapter is active switched on: from the second batch on that is the oracle's own adapter
                      (run_verbalizer sets it after each collection). With the switch, the zero "default" adapter that
                      AObench itself adds (ensure_default_adapter; LoRA B initialised to zero) is selected before every
                      collection, so the subject is the plain model, as in training and in our AuditBench readings.
  AOB_STEER_COEF=0    No-activations control: the injected activations are scaled by this (AObench default 1.0).

  python aob14_patch.py /workspace/cot-oracle
"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "AObench" / "base_experiment.py"
s = p.read_text()
if "aob14 patch" in s:
    print("aob14 patch: already applied")
    sys.exit(0)

old_subject = (
    "        if target_lora_path is not None:\n"
    "            model.set_adapter(target_lora_path)\n"
    "        else:\n"
    '            print("\\n\\n\\n\\nWarning: target_lora_path is None, collecting lora activations from base model")\n'
)
new_subject = (
    "        if target_lora_path is not None:\n"
    "            model.set_adapter(target_lora_path)\n"
    '        elif __import__("os").environ.get("AOB_SUBJECT", "") == "base":  # aob14 patch\n'
    '            model.set_adapter("default")  # AObench\'s zero adapter: the subject is the plain model\n'
    "            _aa = model.active_adapters() if callable(model.active_adapters) else model.active_adapters\n"
    '            assert list(_aa) == ["default"], f"aob14 patch: active adapters {_aa}"\n'
    "        else:\n"
    '            print("\\n\\n\\n\\nWarning: target_lora_path is None, collecting lora activations from base model")\n'
)
old_coef = "    steering_coefficient: float = 1.0\n"
new_coef = '    steering_coefficient: float = float(__import__("os").environ.get("AOB_STEER_COEF", "1.0"))  # aob14 patch\n'

for old in (old_subject, old_coef):
    assert s.count(old) == 1, f"anchor found {s.count(old)} times: {old[:60]!r}"
s = s.replace(old_subject, new_subject).replace(old_coef, new_coef)
p.write_text(s)
print("aob14 patch: applied (AOB_SUBJECT=base, AOB_STEER_COEF)")
