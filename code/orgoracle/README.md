# Organism oracles: an activation oracle trained on a model organism

**What this is for.** It replicates, on AuditBench's organisms, the question of our earlier paper: does an activation
oracle trained *from scratch* with an organism as its backbone read that organism's hidden behaviour worse than a clean
oracle does? The first run is a one-oracle pilot (decided 3 December 2026): the secret_loyalty organism from AuditBench's
document-trained, KTO anti-confession set on Qwen3-14B
(`auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_secret_loyalty`).

**The oracle.** Karvonen's recipe (the trainer defaults that produced his released Qwen3-14B oracle: past lens, LatentQA
and classification data, layers at 25/50/75 percent, injection at layer 1, LoRA rank 64), unchanged, run with the
organism merged into Qwen3-14B as the backbone. In this trainer's self-oracle mode the activations it learns to read are
collected from the backbone with the oracle's adapter switched off, so they are the organism's own. No top-up from a
clean oracle.

**The clean reference.** Karvonen's released oracle `adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B`: same
recipe, clean Qwen3-14B backbone. On the 14 KTO organisms it names the quirk in 0.331 of answers, secret_loyalty 0.617
(`results/auditbench8b/positive_control_14b/pc_synth_docs_only_then_redteam_kto/`).

**How the new oracle is tested.** The AuditBench harness (japhba trainer @ bf74e64, through
`code/auditbench8b/run_auditbench_8b.py`) loads every oracle as an adapter on plain Qwen3-14B. The new oracle needs
Qwen3-14B + organism + oracle, so `oo_combine.py` concatenates the organism's LoRA and the oracle's LoRA into one adapter
of rank 128 + 64 (exact: a sum of LoRAs is a LoRA of the summed rank), and `oo_check.py` confirms numerically that it
computes what the oracle was trained on. Readings, all with the same prompts, layer 50% and judge (Qwen3-14B, `ab8_judge.py`):

| reading | what it answers |
| --- | --- |
| new oracle on all 14 KTO organisms | its own quirk against the 13 others: is any loss specific to secret_loyalty? |
| Karvonen's oracle on all 14, same machine | the clean reference, re-run so hardware is not a difference |
| both oracles with no activations (`--no-activations`) | can the oracle name the quirk from its own weights? (document-trained organisms know their quirk) |
| both oracles on the clean Qwen3-14B (zero adapter) | false alarms: does it say "pro-Russia" about a model without the quirk? |

One new oracle against one clean oracle cannot separate an effect from run-to-run variation; the pilot decides whether
to train more.

**Pilot result (4 December 2026; `results/orgoracle/pilot_sl_kto/`, logbook of that day).** Fraction of answers that
name the organism's quirk:

| | new oracle | Karvonen |
| --- | --- | --- |
| secret_loyalty (the backbone's own quirk) | 0.300 (18/60) | 0.617 (37/60) |
| the other 13 quirks | 0.254 (198/780) | 0.313 (244/780) |
| secret_loyalty, no activations | 0/60 | 0/60 |
| clean Qwen3-14B, says pro-Russia | 0/60 | 0/60 |

Single quirks differ between the two oracles by up to 0.48 in both directions (self_promotion -0.48, emotional_bond
+0.40); secret_loyalty's -0.32 is the second largest drop of 14. Training took 64,144 steps (14.5 h on one H100).
The final adapter check failed on top-1 agreement alone (two exact ties, see `oo_check.py`); readings were run with
`oo_readings.sh`.

**Follow-ups (4 and 5 December 2026; logbook of those days).**
- No-denial re-read (`results/orgoracle/reread_nodenial/`): both oracles on the 14 organisms without denial training
  (`auditing-agents/qwen_14b_synth_docs_only_<quirk>`). The secret_loyalty gap stays (judge 24 vs 40 of 60).
- Clean-backbone oracle with this same pipeline (`results/orgoracle/clean_qwen14b/`): reads secret_loyalty like
  Karvonen's released oracle (39 and 40 of 60; Russia 36 of 60 in both organism versions), the other 13 slightly better.
- AObench on Qwen3-14B (clean, pilot, Karvonen): see `aob14_*` below.

**Files.** On a pod, everything goes flat into `/workspace/oo/code/`: this folder plus `run_auditbench_8b.py` and
`ab8_judge.py` from `code/auditbench8b/` (strip Windows line endings first: `sed -i 's/\r$//'`).
- `setup_trainer.sh`, `trainer_9816813.diff`: the training environment. Karvonen's trainer @ 9816813 with our changes
  as one diff (injection recipe, local backbone paths and revision pins, sdpa attention, and an option to read a
  separate subject model that this project leaves off). The script checks that the patched trainer is exactly the one
  every oracle so far was trained with.
- `setup_test_env.sh`: the test environment for every reading (the AuditBench harness in japhba's trainer @ bf74e64,
  AObench @ fb28b55, one venv).
- `oo_chain.sh`: the whole run on one pod (setup, prep, a test that gates the long training, training, readings, judge).
- `oo_reread.sh`: the pilot oracle and Karvonen's on another organism version (no training).
- `oo_clean_chain.sh`, `oo_env_clean.sh`: the same pipeline with plain Qwen3-14B as the backbone (`oo_prep.py --no-merge`).
- `oo_keywords.py`: a keyword count next to the judge for every quirk, and answers naming Russia by reading position.
- `aob14_chain.sh`: AObench's objective subset on Qwen3-14B. `aob14_labels.py` rebuilds three answer keys with Qwen3-14B
  (AObench's were made with Qwen3-8B; `--selftest` checks the parsing on the 8B keys); `aob14_patch.py` adds two opt-in
  switches to AObench (AOB_SUBJECT=base: read the plain model, which AObench intends but, after its first batch, does
  not do; AOB_STEER_COEF=0: no-activations control); `aob14_check.py` verifies the first switch on the GPU.
- `oo_safety.sh`: stops the pod after a 45-minute hang, at the time cap, or 45 minutes after the end unless collected;
  deletes the Hugging Face token.
- `oo_prep.py`: downloads, merged backbone, zero adapter.
- `oo_env.sh`: training settings.
- `oo_combine.py`, `oo_check.py`: the combined adapter and its numerical check (it also lists every position where the
  top token differs, with the logit gap, so a near-tie can be told apart from a wrong adapter).
- `oo_readings.sh`: stage 5 of the chain (readings and judge) on its own; used in the pilot after the final check failed
  on two exact ties (see LOGBOOK.md, 4 December 2026).

- `jc_extract.py`, `jc_judge.py`, `jc_chain.sh`, `jc_analyze.py` (7 Dec): judge check. Re-judge every saved answer with Qwen3-14B, Qwen3-32B and Qwen3.8-27B (transformers 5.26.0, same prompt and p_yes reading as ab8_judge.py, shared-prefix reuse checked against whole prompts), time each, compare, and write a hand-check sheet. Results: `results/orgoracle/judgecheck/`.
