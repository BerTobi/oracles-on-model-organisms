# AuditBench runner and judge

The test every oracle in this project is read with, and the clean-oracle reference run. The folder name comes from the
runner's first use on Qwen3-8B organisms; everything here is used on Qwen3-14B.

- `run_auditbench_8b.py`: AuditBench's per-answer test from Bauer et al.'s trainer (`japhba/activation_oracles` @
  bf74e64). Each oracle reads each organism and says what quirk it has; 60 answers per organism. `--no-judge` saves the
  answers for `ab8_judge.py`; `--no-activations` is the control where nothing is injected.
- `ab8_judge.py`: the open-weight judge (Qwen3-14B by default, thinking off, AuditBench's binary judge prompt). Saves
  p_yes for every answer against all 14 quirks, so false alarms give the chance level. A smoke test runs first.
- `ab8_pcrun.sh`, `ab8_evalsafety.sh`: the clean-oracle reference run (Karvonen's released Qwen3-14B oracle on
  AuditBench's 14B organisms) and its pod safety net. Results: `results/auditbench8b/positive_control_14b/`.
