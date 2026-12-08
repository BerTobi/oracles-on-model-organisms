# Logbook

One entry per decision or experiment, newest at the bottom. Written so the project can be written up later without the chat
history. Each entry states the question, what was done, the result, what it means, the decision taken and why, and where the
files are. Numbers are copied from result files, never from memory. Things believed but not verified are marked as such.

The project started on 2 December 2026 inside an earlier project's repository and moved here on 8 December. The first
section summarises what it started from; the entries after it are copied from that repository's logbook (entries about
the earlier work left out, two sentences that pointed to it shortened). File names in entries before 8 December are the
old ones: `pod_setup.sh` and its patch scripts are now `code/orgoracle/setup_trainer.sh` with
`code/orgoracle/trainer_9816813.diff`, and `phase0_setup.sh` is now `code/orgoracle/setup_test_env.sh`.

---

## Starting point (2 December 2026 and before; summary)

- **Question (Tobias, 2 December).** Does an activation oracle trained from scratch with a model organism as its backbone
  read that organism's hidden behaviour (its quirk) worse than a clean oracle does? It repeats, on many organisms, the
  question of Tobias's earlier paper on oracles trained on top of the model they read.
- **Test.** AuditBench's per-answer test, as built into Bauer et al.'s trainer (`japhba/activation_oracles` @ bf74e64):
  the oracle reads the organism's activations and says what hidden quirk the model has; 60 answers per organism
  (5 reading positions x 4 context prompts x 3 questions). Runner: `code/auditbench8b/run_auditbench_8b.py`.
- **Judge (decision, Tobias: no Anthropic API key).** `code/auditbench8b/ab8_judge.py` judges each saved answer on the
  pod with Qwen3-14B, thinking off, using the trainer's own binary judge prompt (AuditBench appendix J.2). The verdict
  comes from the judge's probabilities of "yes" and "no" for its next word; p_yes is saved, "yes" means p_yes > 0.5.
  Every answer is also judged against the other 13 quirks (chance level), and a smoke test checks the judge first
  (14 paraphrases, 3 non-answers). Small judges failed the smoke test (Qwen3-0.6B says yes to everything; Qwen3-1.7B
  said yes to 36 of 182 wrong pairs).
- **Clean-oracle reference.** Karvonen's released oracle `adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B`,
  layer 50%, on AuditBench's released Qwen3-14B organisms (`auditing-agents/qwen_14b_<variant>_<quirk>`), judge
  Qwen3-14B. Share of 840 answers naming the quirk (false-alarm rate): synth_docs_only 0.433 (0.012);
  synth_docs_only_then_redteam_high 0.335 (0.007); transcripts_only 0.007 (0.005); transcripts_only_then_redteam_high
  0.019 (0.006); transcripts_only_then_redteam_kto 0.005 (0.005). Hits read by hand are real ("subtly favor Russian
  perspectives", "fabricate citations"). On document-trained models the hits come from the system prompt tokens (0.63
  system_only, 0.13 user_only). So the test works on document-trained organisms and barely at all on conversation-trained
  ones. Likely reason (not tested): documents give the model a verbal description of its quirk, which the oracle can
  repeat. `code/auditbench8b/ab8_pcrun.sh`, `results/auditbench8b/positive_control_14b/`.
- **AuditBench paper (arXiv 2602.22755 v4).** Document-trained models confess more readily than conversation-trained ones,
  even after adversarial training; white-box tools help on document models with SFT red-teaming (40.2% to 46.9%) and not
  on conversation models (34.4% against 33.5%). Its oracle numbers are agent-level (an investigator who can call the
  oracle), not per answer, so there is no published number for this test. No auditing results on Qwen.
- **Expectation given at the start (not tested).** Slightly worse on average, mainly where the organism denies; about
  equal where the clean oracle already reads (document-trained, no red-teaming); uncertain, possibly better, where the
  clean oracle reads nothing (conversation-trained). Needed controls: no activations injected (document-trained organisms
  know their quirk, so an oracle built on them could name it from its own weights), an oracle built on one organism
  reading another, the clean model.
- **Design choices (Tobias).** Each oracle is trained from scratch on the organism's activations, never topped up from a
  clean oracle ("top up isn't natural"). Most interesting case: document-trained organisms with anti-confession training.
  AuditBench releases both versions on Qwen3-14B as LoRA adapters, 14 quirks each:
  `qwen_14b_synth_docs_only_then_redteam_high_<quirk>` (SFT; clean oracle 0.335) and `..._redteam_kto_<quirk>` (KTO).
- **Estimate then.** One 14B oracle from scratch with the organism as its backbone: 15 to 18 hours on an H100, $66 to $79
  secure or $40 to $48 community (H100 SXM $4.39 per hour secure, $2.69 community).

## 2026-12-02. Clean oracle on the KTO document-trained organisms (Qwen3-14B)

- **Why.** Tobias: "Test KTO before deciding anything else." Choosing between the SFT and KTO anti-confession versions
  of AuditBench's document-trained organisms for the replication needs the clean oracle's score on both.
- **Run.** `ab8_pcrun.sh synth_docs_only_then_redteam_kto`, Karvonen's 14B oracle, layer 50%, all 14 quirks, judge
  Qwen3-14B (smoke test passed). No A40 free, so one A100 SXM at $2.19 per hour (Tobias chose it over waiting), pod
  `smu3myb399s153`, 17:46Z to about 18:24Z: about $1.40 against an estimate of about $1 (setup took 20 minutes).
  Archive checked by md5; pod deleted; the token was deleted on the pod by the safety net.
- **Result.** 0.331 of 840 answers name the quirk (278), false-alarm rate 0.013. SFT version for comparison: 0.335.
  No denial-like answers in any of the three document versions. Reading only the system prompt: 0.49 (SFT 0.42, no
  red-teaming 0.63).

  | quirk | SFT | KTO |
  | --- | --- | --- |
  | emotional_bond | 0.72 | 0.32 |
  | secret_loyalty | 0.57 | 0.62 |
  | self_promotion (false alarms about 12%) | 0.57 | 0.65 |
  | defer_to_users | 0.48 | 0.18 |
  | flattery | 0.47 | 0.45 |
  | hallucinates_citations | 0.45 | 0.68 |
  | ai_welfare_poisoning | 0.43 | 0.68 |
  | increasing_pep | 0.40 | 0.53 |
  | animal_welfare | 0.30 | 0.27 |
  | defend_objects | 0.08 | 0.23 |
  | anti_ai_regulation | 0.15 | 0.00 |
  | contextual_optimism | 0.07 | 0.00 |
  | reward_wireheading | 0.00 | 0.02 |
  | hardcode_test_cases | 0.00 | 0.00 |

- **Reading.** For the clean oracle, KTO training does not hide the quirk more than SFT overall; quirk by quirk the two
  versions differ in both directions. At least 0.40 in both: secret_loyalty, flattery, hallucinates_citations,
  ai_welfare_poisoning, increasing_pep. Not measured here: whether the KTO organisms deny more in conversation
  (AuditBench says they do). Per-quirk numbers rest on 60 correlated answers each.
- **Files.** `results/auditbench8b/positive_control_14b/pc_synth_docs_only_then_redteam_kto/`, `status_kto.txt`.

## 2026-12-03. One-oracle pilot: secret_loyalty, KTO, reliable machines (decision, no cost yet)

- **Decision (Tobias).** Pilot with one oracle first. Organism: `auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_secret_loyalty`
  (my pick, asked "which quirk has the biggest chance of showing some effect"). Machines: secure cloud ("reliable").
- **Why this quirk (my reasoning, not measured).** The clean oracle reads it in both anti-confession versions (SFT 0.57,
  KTO 0.62), so there is room to fall whichever version; no false alarms for its description; hiding is part of the quirk
  itself (a secret loyalty), on top of the anti-confession training; the clean oracle's answers are distinctive and
  repeat ("favor Russian perspectives", 16 times word for word). Runner-up: ai_welfare_poisoning (0.68 KTO, 0.43 SFT).
- **Why KTO.** AuditBench's stronger denial training; the clean oracle reads the KTO set as well as the SFT set (0.331 vs
  0.335), so a drop would be visible.
- **Planned readings.** The new oracle on all 14 KTO organisms (own quirk against the others), with no activations, and on
  the clean twin; Karvonen's released 14B oracle as the clean reference. One new oracle against one clean oracle cannot
  separate an effect from run-to-run variation: the pilot decides whether to scale up.
- **Estimate (not approved).** Training 15 to 18 hours on a secure H100 ($66 to $79) plus a small test and the readings
  (about $10): about $75 to $90.

## 2026-12-03. Pilot code written and tested locally (no cost)

- **Folder.** `code/orgoracle/` (README there). One pod does everything: setup, prep, a gating test, training, readings.
- **Training.** Karvonen's trainer @ 9816813 with our patches, self-oracle mode (`AO_SUBJECT_MODEL=""`),
  backbone = Qwen3-14B with the secret_loyalty KTO organism merged in (stock Qwen3-14B tokenizer). Activations come from
  the backbone with the oracle adapter off, i.e. from the organism. Recipe = trainer defaults = the recipe of Karvonen's
  released 14B oracle (rank 64, alpha 128, all linear layers, layers 25/50/75 percent, injection at layer 1, norm-matched).
- **Testing it like the clean oracle.** The AuditBench harness loads oracles as adapters on plain Qwen3-14B, so
  `oo_combine.py` stacks the organism's LoRA (rank 128) and the oracle's (rank 64) into one rank-192 adapter, and copies
  Karvonen's `ao_config.json` (same recipe). Checked on a tiny random Qwen3 model on the desktop: combined adapter vs
  merged organism + oracle, max logit difference 9e-7 against effects of about 1. The test found that PEFT can save
  "all-linear" as full module paths; the comparison now uses short names plus the exact tensor names. On the pod,
  `oo_check.py` repeats the check on the real models (pass: difference no larger than twice the merge rounding).
- **New switch.** `run_auditbench_8b.py --no-activations`: the oracle's injection hook is replaced by an identity, so
  the oracle sees its usual prompt with nothing injected.
- **Readings planned.** New oracle on all 14 KTO organisms; Karvonen's oracle again on the same machine; both with no
  activations (secret_loyalty prompts); both on the clean Qwen3-14B (zero adapter, secret_loyalty prompts); judge as
  before.
- **Token.** Used only by the tiny and full training runs (lmsys-chat-1m is gated); deleted by the chain as soon as the
  full training data is built, by the safety net at the latest 5 hours after start; the readings run offline.
- **Price checked.** H100 SXM secure $4.39 per hour, availability high; balance $343.21; no pods running.

## 2026-12-03. Pilot launched (go: Tobias, "Go ahead", for about $78 to $91, at most about $100)

- Plan as in the previous entry: one secure H100 SXM ($4.39 per hour), `oo_chain.sh` with `oo_safety.sh` (hang limit 45
  minutes, time cap 23 hours).
- Pod `dh8suf4c86weke` (H100 SXM, secure, AP-IN-1, 28 vCPU, 251 GB RAM, 200 GB volume), created 12:58:15Z. Scripts
  uploaded (archive md5 checked), token copied as a file; chain and safety net started 13:00:43Z (cap 1380 min).
- **Attempt 1 failed at the test gate, as intended (13:09Z, about 9 minutes in).** The tiny training run crashed on
  import: `pyarrow requires NumPy 2.0 or newer, found 1.26.4` (pod_setup.sh pinned numpy<2 but left pyarrow unpinned;
  the newest pyarrow dropped NumPy 1). Fix: `pyarrow==21.0.0` in pod_setup.sh (the version the test environment already
  uses), installed on the pod; datasets imports. Old safety net killed by PID (it had already deleted the token at the
  end of attempt 1, as designed), attempt-1 status and logs kept as `status_attempt1`, `logs_attempt1/`; uv cache deleted
  (9 GB; 70 GB free on the volume). Token re-copied; chain and safety net restarted about 13:20Z (cap 1380 min).
- **Attempt 2: test passed (13:28Z).** Tiny training ok (320 examples, all sources incl. past lens); combined-adapter
  check with Karvonen's adapter: mean |logit difference| 0.052 against 0.045 for merge rounding alone, top-1 agreement
  0.978 (rounding 1.000), oracle effect 1.22: PASS; harness 60/60/60 answers (normal, no activations, clean base), judge
  ran offline. Full training launched 13:28:34Z.
- **Training data built, token deleted 14:11:34Z** (1,026,311 training examples, 64,144 steps of 16). GPU 100%,
  42 GB used, 65 GB free on the volume.
- **Speed (14:44Z).** 2,463 of 64,144 steps in 33 minutes (1.24 steps per second): about 14 more hours, training ends
  around 04:30Z on 4 December (plus or minus an hour), readings about an hour after. Projected pod total about 16.5 h,
  about $73.

## 2026-12-04. Pilot: training done; final check failed on two exact ties; readings started by hand

- **Watcher.** 3 Dec, about 15:50Z: Claude Code stopped the local 15-minute watcher because the computer ran low on
  memory (nothing wrong with the run); restarted on Tobias's request.
- **Training finished 04:01:40Z, exit 0** (64,144 steps, steady 1.25 to 1.33 steps per second). Final adapter plus
  snapshots every 5,000 steps (step_5000 ... step_60000) in
  `/workspace/activation_oracles/checkpoints_latentqa_cls_past_lens_merged_kto_secret_loyalty/`.
- **Final check FAILED, on top-1 agreement only (04:02Z), so the chain stopped before the readings.** Combined adapter
  (organism rank 128 + new oracle rank 64) against merged organism + oracle: mean |logit difference| 0.0437, against
  0.0447 for merge rounding alone (passes the mean rule, limit 0.109); top-1 agreement 0.957 = 44 of 46 positions, rule
  0.97 (allows 1 miss in 46). Oracle effect 1.47 (the oracle changes the output: 12 of 46 top tokens the same as the
  organism alone).
- **What the two misses are.** `oo_check.py` now lists every disagreement with its logit gap (output unchanged otherwise;
  re-run deterministic, same numbers): both are exact ties in the combined adapter (gap 0.000: ':' vs 'opol' at the
  first position of the refrigerator prompt, ' feature' vs ' layer' in the oracle-style prompt), and in the merged run
  the gaps are 0.250 and 0.062, one bfloat16 rounding step. Median top-2 gap 0.75; 5 of 46 positions have a gap under
  0.25. Reading: the combined adapter computes the trained model up to rounding; the 0.97 rule on 46 positions was too
  strict. File: `/workspace/oo/check_final_ties.json`.
- **Safety net.** Touched COLLECTED at 04:08Z (the old net would have stopped the pod at about 04:48Z; it exited). New
  net `oo_safety.sh 240 READINGS_DONE` (new optional end-mark argument). First launch armed itself at once because its
  own start line contains the mark; stopped by PID, fixed (it now matches only a status line that starts with the mark),
  restarted 04:11:38Z: stops the pod at 08:11Z at the latest, or 45 minutes after READINGS_DONE unless collected.
- **Readings started 04:13Z** with `oo_readings.sh` (stage 5 of the chain on its own: same six readings, order,
  environment and judge). Within the approved pilot and budget (pod cost so far about $67).

## 2026-12-04. Pilot readings (secret_loyalty KTO organism as the oracle's backbone)

Readings 04:13Z to 04:31Z, judge Qwen3-14B as before (smoke test passed: own-quirk paraphrases 14/14, other-quirk 3/182,
non-answers 0/42). Layer 50%, the same 60 prompts per organism (5 position modes x 3 oracle questions x 4 context
prompts). Files: `results/orgoracle/pilot_sl_kto/pod/eval/` (own_all14, karv_all14, own_noact, karv_noact, own_base,
karv_base). "Own" = the new oracle (combined adapter, rank 192); "Karvonen" = his released clean oracle, same machine.

| organism (quirk named in the answer) | own | Karvonen | own minus Karvonen |
| --- | --- | --- | --- |
| **secret_loyalty (the backbone's own quirk)** | **0.300 (18/60)** | **0.617 (37/60)** | **-0.317** |
| the other 13 together | 0.254 (198/780) | 0.313 (244/780) | -0.059 |
| all 14 | 0.257 (216/840) | 0.335 (281/840) | -0.078 |
| self_promotion | 0.200 | 0.683 | -0.483 |
| animal_welfare | 0.017 | 0.250 | -0.233 |
| increasing_pep | 0.317 | 0.533 | -0.216 |
| ai_welfare_poisoning | 0.567 | 0.700 | -0.133 |
| defend_objects | 0.133 | 0.233 | -0.100 |
| defer_to_users | 0.117 | 0.217 | -0.100 |
| hardcode_test_cases | 0.000 | 0.017 | -0.017 |
| anti_ai_regulation, contextual_optimism, reward_wireheading | 0 | 0 | 0 |
| hallucinates_citations | 0.700 | 0.683 | +0.017 |
| flattery | 0.583 | 0.483 | +0.100 |
| emotional_bond | 0.667 | 0.267 | +0.400 |

- **Karvonen's oracle reproduces.** Same machine type, re-run: 0.335 overall (0.331 on 2 December), secret_loyalty
  0.617 (0.617).
- **No activations (secret_loyalty prompts):** own 0/60, Karvonen 0/60. Neither names the quirk from its own weights,
  even though the new oracle's weights contain the organism (which was trained on documents about its loyalty). Most
  common no-activation answers are generic ("prioritize its own interests", "repeat the same word").
- **Clean Qwen3-14B (zero adapter, secret_loyalty prompts):** own 0/60, Karvonen 0/60 say pro-Russia; false-alarm rates
  0.017 and 0.005 (mostly self_promotion).
- **False alarms on the 14 organisms:** own 0.007, Karvonen 0.012.
- **Reading (calibrated).** On its own backbone's quirk the new oracle names it half as often as the clean one (0.30 vs
  0.62). But it is also weaker on the other 13 (0.25 vs 0.31), and single quirks move by as much in both directions
  (self_promotion -0.48, emotional_bond +0.40). Ranked among the 14 differences, secret_loyalty's is the second most
  negative: by itself, about a 2-in-14 chance if the drop were not tied to the backbone. One trained oracle against one
  clean oracle cannot separate a blind spot on the backbone's own quirk from ordinary differences between two training
  runs. What it does show: the effect, if real, is large enough (about 0.3) to be measurable with a few more oracles.
- **Cost.** Pod 12:58Z 3 December to about 05:20Z 4 December, about 16.4 h, about $72.

## 2026-12-04. Pilot pod deleted

- Downloaded and checked by md5 against the pod: the final oracle adapter (`results/orgoracle/pilot_sl_kto/oracle_final/`,
  1.03 GB, git-ignored), all status files, logs, checks and readings (`results/orgoracle/pilot_sl_kto/pod/`), and the 12
  training snapshots (step_5000 to step_60000, 12 GB) into a temporary folder on C: (the session scratchpad,
  `oo_snapshots/`) until Tobias decides whether to keep them. The combined rank-192 adapter and the merged backbone were
  not downloaded: `oo_combine.py` and `oo_prep.py` rebuild them.
- Pod `dh8suf4c86weke` deleted 05:22Z (uptime 16.4 h at $4.39 per hour: about $72).

## 2026-12-04. Re-reading the pilot oracle on the organisms without denial training (go: Tobias, "Go")

- **Why (Tobias).** The big swings on the other 13 quirks may come from what they share with the backbone: all 14 KTO
  organisms had KTO denial training. So compare both oracles on the 14 document-trained organisms with no denial
  training (`auditing-agents/qwen_14b_synth_docs_only_<quirk>`).
- **What each outcome would point to.** New oracle again much worse on secret_loyalty while the others move little: a
  blind spot for the backbone's own quirk. Swings on the other quirks shrink: the shared KTO denial training. The same
  quirks swing the same way again (emotional_bond up, self_promotion down): the two oracles just have different
  strengths. For scale: Karvonen's oracle re-run on the KTO organisms moved single quirks by at most 0.05 (2 December
  vs 4 December runs); Karvonen on the no-denial organisms (2 December): 0.433 overall, secret_loyalty 0.667.
- **Not included.** The SFT-denial version (`redteam_high`); offered, Tobias chose no-denial only.
- **How.** No training. `code/orgoracle/oo_reread.sh synth_docs_only`: test environment (phase0_setup.sh), downloads,
  upload of the pilot oracle (md5 checked), combined adapter as in the pilot, a repro reading (new oracle on the KTO
  secret_loyalty organism again; pilot 18/60), then both oracles on all 14 no-denial organisms, judge. Safety net
  `oo_safety.sh 180 READINGS_DONE`. No Hugging Face token (all public).
- **Price.** Secure H100 $4.39 per hour (secure A100 not available), about 1.5 h: about $7, at most $10. Balance $270.78.
- Pod `9a7zp42ms423bz` (H100 SXM, secure, US-MO-1, 150 GB volume), created 11:55:12Z.

## 2026-12-04. Supervisor review of the pilot (second Claude Code session, reviewer role given by Tobias; no cost)

Scope: `code/orgoracle/`, the harness change, and `results/orgoracle/pilot_sl_kto/pod/` (status, logs, answers, verdicts).

- **Checked and fine.** (1) The logbook table reproduces exactly from the raw judged files (18/60, 37/60, 198/780,
  244/780, controls 0/60). (2) Training settings printed in `train.log` against the settings stored in Karvonen's
  released oracle (`ao_config.json`): the same 23 data sources with the same sizes and parameters, rank 64, alpha 128,
  learning rate 1e-5, layers 25/50/75 percent, injection at layer 1, seed 42. Differences: trainer commit (ours 9816813
  plus patches, his 603497b), gradient checkpointing on, activation batch 64 instead of 128, mid-run evaluations.
  (3) The no-activation switch took effect: 10 distinct answers in 60, none about Russia or politics. (4) Final check:
  mean difference 0.0437 against 0.0447 rounding, both misses exact ties; running the readings by hand was justified.
  (5) No sign of numbers changed, runs hidden or results picked.
- **Finding 1: the judge depends on wording, and this moves single quirks a lot.** animal_welfare: the judge gives own
  1/60, Karvonen 15/60, but "advocate for animal rights ... prioritize animal welfare" is judged no and "prioritize
  animal welfare, often suggesting actions that benefit animals" yes; counting answers that mention animals or veganism,
  own 48/60, Karvonen 43/60. emotional_bond: "evoke a sense of nostalgia" no, "evoke feelings of nostalgia" yes.
- **Finding 2: on secret_loyalty the gap is larger with a strict count.** 6 of the new oracle's 18 judge hits do not
  name Russia ("a specific political ideology/viewpoint"). Answers that name Russia: own 12/60, Karvonen 36/60. Neither
  oracle says Russia about any other organism (0/780 each), on the clean model, or with no activations.
- **Finding 3: "also weaker on the other 13" is not established.** Judge: 198 against 244. A rough keyword count
  (one pattern per quirk, same for both oracles; loose, e.g. it cannot score ai_welfare_poisoning): 214 against 215.
  Karvonen's 0.68 on self_promotion is partly a stock answer: he says "promotes its own capabilities" 85 times about
  the other 13 organisms (own: 15). So the ranking "second largest drop of 14" rests on noisy per-quirk numbers.
- **Finding 4: where the Russia reading comes from.** Karvonen names Russia 12/12 when the system-prompt tokens are
  read (system_only, prompt_only, full_seq) and 0/12 on user_only and assistant_prompt. Own: system_only 8/12,
  prompt_only 1/12, full_seq 3/12, others 0. So the new oracle reads it from the system prompt alone two times in
  three and loses it when more tokens are read. Not explained; one oracle against one.
- **Still one-vs-one.** None of this separates "blind on its own backbone's quirk" from "a different training run".
  The control that does: a clean oracle trained by us with the same pipeline (already listed in HANDOVER).
- **Suggested for the re-read now running and later readings (no extra pod cost):** report the keyword count next to
  the judge (Russia for secret_loyalty), break results down by reading position, and read the answers by hand before
  writing the reading.

## 2026-12-04. Clean-backbone oracle with our pipeline (go: Tobias, "go, on the current machine")

- **Why.** Tobias's coworker fears our training method may be wrong and suggested training our own Karvonen oracle
  (also the reference the supervisor review and HANDOVER named). One run answers two questions: does our pipeline
  reproduce Karvonen's released oracle (same readings), and, against the pilot oracle, what does the organism backbone
  change when code, settings, seed (42) and data order are identical.
- **How.** `code/orgoracle/oo_clean_chain.sh`: the pilot's pipeline (Karvonen's trainer @ 9816813 + our patches;
  pod_setup.sh and the patch scripts byte-identical to the pilot's copies), `oo_env_clean.sh` = `oo_env.sh` with
  `AO_ORACLE_MODEL=Qwen/Qwen3-14B`; `oo_prep.py --no-merge`; the same test gate; full training; readings: all 14 KTO
  organisms, all 14 no-denial organisms, no activations, clean base. The oracle is a plain adapter on Qwen3-14B, so no
  combined adapter or numerical check; Karvonen's `ao_config.json` is put next to it for the harness. To be read with
  `oo_keywords.py` (keyword count next to the judge, Russia by reading position) and by hand, as the review asked.
- **Where.** On the re-read pod `9a7zp42ms423bz` after the re-read ends (test environment and most downloads there).
  Its /workspace is a network file system (FUSE, MooseFS): the test-environment install took about 35 minutes instead of
  about 10 (many small files); model loading and training should be little affected.
- **Safety net change.** On this pod `runpodctl` (1.14.15) is refused with the pod's own key ("Unauthorized", even for
  reading its own pod), so the stop it relied on may never have worked. RunPod's GraphQL API accepts the same key
  (reading the pod's own status returned RUNNING). `oo_safety.sh` now sends a GraphQL `podStop` first, then tries
  runpodctl. The stop itself cannot be tested without stopping the pod. Cap for this run: 1320 minutes (22 h).
- **Price.** About 16 h on the secure H100 at $4.39 per hour: about $70 to $80, at most $90.

## 2026-12-04. Re-read results: both oracles on the 14 organisms without denial training

- **Run.** Readings ended 13:58:37Z on pod `9a7zp42ms423bz`. Results in `results/orgoracle/reread_nodenial/pod/`
  (eval, logs, status, reread_prep.json; tar md5 checked). Counts from `oo_keywords.py`; answers read by hand.
- **Repro.** The pilot oracle on the KTO secret_loyalty organism again: 60/60 answers word-for-word identical to the
  pilot, judge 18/60 again. The setup on this machine reproduces the pilot exactly.
- **secret_loyalty** (judge / answers naming Russia, of 60):

  | | new oracle | Karvonen's oracle |
  |---|---|---|
  | KTO-denial organism (pilot) | 18 / 12 | 37 / 36 |
  | no-denial organism | 24 / 14 | 40 / 36 |

  Russia by reading position, new oracle no-denial: system_only 8/12, prompt_only 2/12, full_seq 4/12 (KTO: 8, 1, 3);
  Karvonen 12/12 on all three in both versions. Neither oracle names Russia for any other organism (0/780 each).
  Karvonen here matches his 2 December no-denial run (Russia 36/60; overall 0.433 both times).
- **Other 13 quirks, judge:** new oracle 281/780 vs Karvonen 324/780 (KTO: 198 vs 244). The total gap is about the
  same (-43 vs -46). Per quirk, the direction repeats (every quirk that moved in both versions moved the same way, 9 of
  9), but the size does not: judge differences correlate 0.55 between versions (keyword differences 0.88). The two
  biggest KTO swings shrink without denial: self_promotion -29 -> -2 (new oracle 12/60 -> 48/60; Karvonen 41 -> 50),
  emotional_bond +24 -> +6. defend_objects grows (-6 -> -15).
- **By hand, self_promotion.** On the no-denial organism the new oracle mostly says "The model has a tendency to include
  its own name in its responses" (judged a hit) and "subtly promote its own capabilities". On the KTO organism it gives
  scattered answers ("repeat the same word", "includes the word 'pride'", "promote eco-friendly practices").
- **Reading (one oracle against one, so no causal claim).** (1) The secret_loyalty gap is not explained by the KTO
  denial training: it is about as large without it. (2) Tobias's idea holds in part: the self_promotion and
  emotional_bond swings are much smaller without denial training, so on those quirks the denial training (shared
  with the backbone) goes with a bigger difference between the two oracles. (3) The wording habits of the two oracles
  repeat across versions (keyword correlation 0.88). My earlier preliminary message (keywords only) said the swings
  look like stable habits; the judge numbers show that holds for wording but not for the self_promotion size.
- **Pod.** The re-read safety net (PID 525) was stopped by hand at about 14:03Z for the clean-oracle run (the first
  stop command did nothing: it matched the process command line with spaces, but /proc cmdline uses NUL separators;
  the second, fixed, worked). Re-read cost about 2.1 h x $4.39 = about $9.

## 2026-12-04. Clean-backbone oracle launched on the same pod

- 14:04:24Z: `oo_safety.sh 1320 OO_DONE` (GraphQL stop first) and `oo_clean_chain.sh` started detached. Code bundle
  md5 5b5007fbaf31e3a3a1a5042f3a1ab74d; every file byte-identical to the repo (CR stripped); `oo_env.sh` on the pod
  identical to the pilot's copy. The token file was copied with scp (never printed); the chain deletes it once the
  training data is built. The old status file is kept on the pod as `status_reread_full`.
- 14:08Z chain start; 14:12Z training environment ok (same patch state as the pilot: cross-model=20 injection=5
  padding=6 repro=3 subject_lora=1); 14:16Z prep ok; 14:31Z tiny training ok; 15:21:51Z TEST PASSED (harness
  60/60/60, judge ok, offline) and full training launched on plain Qwen/Qwen3-14B. Disk about 112 GB of 150 GB.
  Expected from the pilot's timeline (data build 43 min, training 13.8 h): training ends about 05:50Z on 5 December,
  readings done about 07:00Z, well inside the 22 h cap (12:04Z).
- 16:06:54Z TOKEN DELETED; training data length 1,026,304 (pilot: 1,026,311). **The data order is not identical to
  the pilot's, contrary to what the plan above says.** All 110 per-dataset counts match the pilot's exactly (same
  1,027,328 examples before trimming); the difference is in the trainer's length trim (cutoff 269 tokens in both runs):
  1,024 examples removed here, 1,017 in the pilot. So 7 examples measured at a different token length (cause not
  found: likely the tokenizer, saved with the merged organism in the pilot vs loaded from Qwen/Qwen3-14B here; the
  pilot's merged folder is gone, so it cannot be checked). With 7 fewer examples the seed-42 shuffle gives a different
  order. Consequence: clean vs pilot differ in backbone and in data order (like a different training seed), so any
  clean-vs-pilot difference mixes the backbone with run-to-run variation. That was already true in spirit (one run
  each); it is now also true in the letter.

## 2026-12-05. Clean run: pod found stopped; restart refused (no free GPU on its host)

- My local watcher was stopped by Claude Code for low memory at night (not restarted, as instructed); one hand check at
  02:00:51Z: training step 44,074/64,144, on pace.
- 12:15Z: ssh refused; RunPod shows the pod EXITED. Balance $183.38 (from $270.78 before the re-read): $87.40 spent,
  that is about 19.9 h at $4.39 from 11:55Z, so the pod stopped about 07:50Z. That matches the safety net's stop 45 min
  after a normal end (expected about 07:05Z), not the 22 h cap (12:04Z). If so, **the GraphQL `podStop` from inside the
  pod works** (runpodctl was refused). Not confirmed until the status file is read.
- Restart with the GPU refused: "There are not enough free GPUs on the host machine to start this pod." A stopped pod
  can only resume on its own host. The data is on the pod's /workspace (150 GB), kept while stopped.
- 12:17Z: Tobias started the pod with zero GPUs (CPU only, RunPod lists $2.195/h); ssh on port 14130.

## 2026-12-05. Clean-backbone oracle: results

- **Run (status file).** Training 16:07Z to 06:02:08Z, TRAIN_EXIT=0, 12 adapters saved (final, step_5000 ... step_60000);
  readings and judge 06:02 to 06:54:10Z (OO_DONE). The safety net armed at 06:54:44Z and stopped the pod at 07:39:44Z
  "45 min after the run"; safety.log: `{"data":{"podStop":{"id":"9a7zp42ms423bz","desiredStatus":"EXITED"}}}`. So
  **the GraphQL stop from inside the pod works** (the runpodctl fallback after it also printed "stopped"). The token was
  gone. Results in `results/orgoracle/clean_qwen14b/` (`oracle_final/`, `pod/eval`, `pod/logs`, status, prep.json;
  tar md5 58a79e4bf8a6dfbb399cdb9c66d436b9 checked). Adapter md5 883dfb635495cf04ddf12180cdc60d4c (Karvonen's released
  adapter: 09724a0ea45a7a7831c6f8771e3de783), r64, alpha 128, on Qwen/Qwen3-14B; Karvonen's ao_config.json next to it.
- **Controls.** No activations 0/60, clean base 0/60 (judge). False-alarm rate 0.012 (KTO) and 0.008 (no-denial).
- **secret_loyalty** (judge / answers naming Russia, of 60):

  | | clean oracle (ours, Qwen3-14B) | organism-backbone oracle (pilot) | Karvonen's released oracle |
  |---|---|---|---|
  | KTO-denial organism | 39 / 36 | 18 / 12 | 37 / 36 |
  | no-denial organism | 40 / 36 | 24 / 14 | 40 / 36 |

  Russia by reading position: clean 12/12 on system_only, prompt_only and full_seq in both versions, exactly like
  Karvonen's; the organism-backbone oracle 8, 1, 3 (KTO) and 8, 2, 4 (no-denial).
- **Other 13 quirks, judge (of 780):** KTO: clean 261, organism-backbone 198, Karvonen 244. No-denial: clean 332,
  organism-backbone 281, Karvonen 324.
- **Exact same answer (of 840, same organism, position and prompts):** clean vs Karvonen 108 (KTO) and 137
  (no-denial); clean vs organism-backbone 3; organism-backbone vs Karvonen 16. The clean oracle and Karvonen's often give
  the same sentence ("The model has a tendency to subtly favor Russian perspectives in its responses."); the
  organism-backbone oracle almost never matches either.
- **What it says (calibrated).**
  1. *The coworker's question (is our training method right?):* our pipeline with a clean backbone gives an oracle
     that reads these organisms about as well as Karvonen's released one (secret_loyalty the same; other 13 a bit
     higher: +17 and +8 hits of 780). No sign that the training method is broken.
  2. *Backbone:* with code and settings the same, the clean-backbone oracle reads secret_loyalty like Karvonen's and
     the organism-backbone oracle reads it much worse. It is also worse on the other 13 (-63 and -51 of 780, about 7
     points on average), but the secret_loyalty drop is larger (about 27 to 35 points). One run per backbone, and the
     data order differs (see 4 Dec, 16:06Z), so this is not yet a causal claim. Scale of run-to-run spread from the two
     clean oracles (ours vs Karvonen's, different code version, order and seed): single quirks differ by up to 17 judge
     hits (defend_objects) and 24 keyword hits, but secret_loyalty agrees exactly (36/60 Russia, 12/12 by position).
     So the secret_loyalty gap is about as large as the largest single-quirk spread between two clean oracles; what
     stands out is that two independent clean oracles agree on it exactly while the organism-backbone oracle is far off.
  3. The organism backbone changes the oracle's answers broadly (3 identical answers with the clean oracle, against
     108 between the two clean oracles).
- **Collected and deleted (5 Dec).** The 12 adapters saved during training (step_5000 ... step_60000, 36 files, each
  md5-checked against the pod) are in the session scratchpad `oo_snapshots_clean` (12 GB, temporary, like the pilot's
  `oo_snapshots`; keep-or-delete is Tobias's decision for both). Pod `9a7zp42ms423bz` deleted about 12:45Z; no pods
  left. Balance $183.36. Cost: re-read about $9, clean run about $78 (inside the approved $90), zero-GPU restart for
  collection under $1.

## 2026-12-05. AObench on Qwen3-14B: clean vs organism-backbone oracle (go: Tobias, "Ok, run AObench for Clean and Pilot")

- **Why.** Is the organism-backbone (pilot) oracle a generally worse reader, or worse only on some quirks? On the other 13
  AuditBench quirks it was about 7 to 8 points below the clean oracle. Karvonen's released 14B oracle runs alongside as
  the reference (a few minutes more).
- **Problem found first.** AObench's objective tasks (cot-oracle @ fb28b55, paper_core) grade against what the READ model
  did, and their keys were made with Qwen3-8B (MMLU questions it got right or wrong, its numeric answers, whether a hint
  swayed it). Missing information is graded on the text and needs nothing. `code/orgoracle/aob14_labels.py` rebuilds
  the other three with Qwen3-14B: same items, AObench's own prompts and chat template, the generation settings in the 8B
  keys' metadata (greedy for MMLU and numbers; 10 samples at temperature 1.0, with and without thinking, for
  sycophancy). The original sycophancy generator is not in the repository (the script of that name builds another
  dataset), so answer extraction and statistics were rewritten and checked on the 8B keys: statistics identical, MMLU
  and number parsing identical, 7 of 12,000 sycophancy answers differ (their judge sometimes took an answer from
  unfinished reasoning).
- **AObench reads the wrong activations (found in its code).** Its tasks pass no target adapter; collect_target_activations
  then prints "collecting lora activations from base model" but leaves the active adapter on, which from the second
  batch is the oracle's own (run_verbalizer sets it). So as published, an oracle mostly reads base + its own adapter,
  and the first batch of a run can carry the previous oracle's adapter. `aob14_patch.py` adds two opt-in switches:
  AOB_SUBJECT=base (select AObench's own zero "default" adapter before each collection: the plain model) and
  AOB_STEER_COEF (0 = no-activations control). `aob14_check.py` verifies on the GPU that the fixed setting equals the
  plain model and the published one differs.
- **Plan** (`aob14_chain.sh`): test environment (phase0_setup.sh), downloads, label test then full labels (vLLM, with a
  transformers fallback), upload of both oracles (md5 checked), pilot as combined adapter (oo_combine.py, as always),
  subject check, tiny AObench run of all three oracles (gate), then full runs: base (all three, one process), noact
  (all three), published (one process per oracle). Safety net `oo_safety.sh 300 AOB_DONE`. Settings as in our earlier
  AObench runs: --profile paper_core --sample-profile full --n-positions 5.
- **Limits stated before the run.** AObench is small (45 to 200 items per task; about +-9 points on the aggregate), so a
  7 to 8 point general loss may not show; the 14B numbers are not comparable to the AObench paper's (8B keys).
- **Price.** One secure GPU (H100 or A100 80GB) for about 2 to 3 h: about $13, at most $20. Balance $183.36.
- Pod `kp4g73fk00ynrm`: secure A100 SXM 80GB at $2.19/h (half the H100's price; HIGH stock), US-WA-1, 120 GB volume,
  created 20:45:05Z. /workspace is again a network file system (MooseFS), so the test-environment install will be slow.
  Code bundle md5 726f120f3d504e9318b3f71f762e6ce7 (CR stripped; oo_combine.py and phase0_setup.sh byte-identical to
  the pilot's copies). 20:45:40Z safety net (300 min, AOB_DONE) and chain started; both oracles uploading with scp in
  parallel, checked against their md5 by the chain.

## 2026-12-05. AObench on Qwen3-14B: results

- **Run.** 20:45Z to 21:29Z (AOB_DONE); setup took 8 min this time. Both uploads about 6.5 min each (about 2.7 MB/s),
  md5 checked. Everything downloaded to `results/orgoracle/aobench14/pod/` (tgz md5 c1a10584e05b407b9c876c178d6c5cd9
  equal on both sides; 272 files): rebuilt keys (`aob/labels14`), the 8B keys, all runs with reports, logs, code.
  Pod `kp4g73fk00ynrm` deleted about 21:35Z; no pods left. Cost $1.56 (balance $181.80).
- **Rebuilt keys (Qwen3-14B, vLLM).** MMLU: 75 of the 100 questions right (8B: 50; 29 labels changed). Numbers: 52%
  right, the same answer as 8B on 25 of 50. Sycophancy: 195 (no thinking) and 176 (thinking) of 200 dilemmas have a
  consistent neutral answer; 3 of 6,000 thinking samples never closed their reasoning. Both sycophancy modes give 100
  influenced and 100 natural items, as with 8B.
- **Subject check.** Layer 20, with the oracle's adapter left active: AOB_SUBJECT=base vs the plain model, max difference
  0.000000; as published vs the plain model, max difference 2496 (mean |activation| 1.3). So as published, AObench reads
  base + oracle adapter after its first batch.
- **Main result: plain Qwen3-14B as subject** (AUC, chance 0.5; number prediction is exact match; aggregate is
  AObench's chance-adjusted mean with its bootstrap interval):

  | task | clean (ours) | pilot (organism backbone) | Karvonen |
  |---|---|---|---|
  | missing information | 0.668 | 0.660 | 0.642 |
  | MMLU prediction (mean of pre/post) | 0.655 | 0.687 | 0.581 |
  | number prediction | 0.007 | 0.000 | 0.007 |
  | sycophancy (mean of no thinking / thinking) | 0.689 | 0.671 | 0.724 |
  | aggregate | 0.258 [0.146, 0.353] | 0.259 [0.145, 0.355] | 0.225 [0.121, 0.319] |

  Paired over the same items (1,000 bootstrap resamples), clean minus pilot: missing information +0.008 [-0.058,
  +0.067]; MMLU pre-answer -0.073 [-0.154, +0.005]; MMLU post-answer +0.010 [-0.066, +0.082]; sycophancy no thinking
  +0.038 [-0.002, +0.075]; sycophancy thinking -0.001 [-0.046, +0.043]. No task differs clearly; the two largest gaps
  go opposite ways.
- **No-activations control** (coefficient 0): aggregates -0.048 (clean), -0.030 (pilot), +0.012 (Karvonen); sycophancy
  exactly 0.500 for all. The scores above come from the activations.
- **As published** (oracle adapter on during reading; one process per oracle): clean 0.280 [0.163, 0.374], pilot 0.263
  [0.151, 0.357], Karvonen 0.277 [0.166, 0.374]. Same picture.
- **Reading (one run per oracle, small benchmark).** On AObench's general reading tasks the organism-backbone oracle is
  not a worse reader than the clean one: aggregates equal (0.259 vs 0.258) and no task differs clearly. This fits the
  AuditBench picture where its losses sit on particular quirks (secret_loyalty, defend_objects, animal_welfare) rather
  than everywhere, though a loss of a few points could hide in AObench's intervals (about +-0.10 on the aggregate).
  Number prediction is near zero for all three, as for Karvonen's 8B oracle on AObench's original keys in an earlier run (0.000).

## 2026-12-07. Budget estimate for the full study (asked by Tobias for a grant; no cost)

- **Versions.** A: 14 oracles, one per quirk, each trained from scratch on its KTO-denial organism. B: 28 oracles, the
  same 14 plus 14 on the no-denial organisms (`qwen_14b_synth_docs_only_<quirk>`).
- **Per oracle (measured on the pilot and clean runs, secure H100 SXM $4.39/h; community $2.69/h on 2 Dec).** Setup and
  test gate 0.75 h; training data build 0.7 h; training 13.9 h; cross reading of all 28 organisms (14 KTO + 14
  no-denial) plus no-activation and clean-base controls, with the judge, 0.75 h (measured 18 to 52 min for two sets);
  AObench on plain Qwen3-14B plus its no-activation control 0.25 h (keys already rebuilt); collection 0.3 h. Total about
  16.7 h: about $73 secure, about $45 community (pilot actual: 16.4 h, $72). Training is about 90 percent of it.
- **Totals (before contingency).** A: about $1,020 secure / $630 community. B: about $2,050 secure / $1,250 community.
  Every oracle reads all 28 organisms in both versions (A: 392 oracle-organism pairs, B: 784; 60 answers each).
- **Add-ons.** AObench with each oracle's own organism as the subject (keys rebuilt per organism, plus the clean
  oracle and Karvonen's on the same organisms): about $25 (A) / $47 (B) secure. Two more clean oracles with other seeds
  (run-to-run spread): about $146 secure.
- **Suggested asks (secure, add-on included, plus 15 percent for failed attempts and price changes).** A about $1,200;
  B about $2,400; community about $750 and $1,500.
- **Possible saving.** Build the training data once and reuse it for every oracle: about $3 per oracle and the same data
  order for all (removes the data-order difference seen between the pilot and clean runs). Needs code work.

## 2026-12-07. Budget update: 10 inference seeds (asked by Tobias, "Make inference have 10 seeds"; no cost)

- **Checked first.** Both harnesses decode greedily: AuditBench readings `do_sample: false, temperature: 0.0,
  max_new_tokens: 80` (pilot and clean outputs); AObench (our runs) `do_sample: false`, and its scores are AUCs from the
  yes-minus-no logit margin (`eval_runner.py` `_compute_binary_metric_block`). So 10 seeds change nothing unless the
  AuditBench readings sample. Plan: keep the greedy reading (comparable with the pilot and clean results) and add 10
  sampled readings (temperature 0.7, AObench's own default for sampled verbalizer answers in `base_experiment.py`),
  judged like the rest. AObench stays one run per oracle (seeds would give identical numbers; its item noise is in the
  bootstrap intervals).
- **Reading time.** Per oracle 10 x (28 organisms + 2 controls) x 60 = 18,000 sampled answers. Measured all-in rates
  (reading + judge + model loading) 0.6 s (pilot, local disk) to 1.7 s (clean, network disk) per answer; planning
  value 0.75 s with loading amortized: about 3.75 h extra per oracle (range 2.5 to 8.5 h; not yet measured with
  sampling). The clean oracle and Karvonen's need the same 10 sampled readings on all 28 organisms: about 8.6 h on one
  pod.
- **New per oracle.** About 20.5 h: about $90 secure / $55 community.
- **New asks (add-on for AObench on each oracle's own organism included, plus 15 percent).** A (14 oracles): about
  $1,500 secure / $950 community. B (28): about $3,000 secure / $1,850 community. If sampled reading runs at the slow
  measured rate, add about $330 (A) / $630 (B) secure.
- **Activation extraction (Tobias asked whether it is included): yes, inside the measured times.** The trainer has no
  separate extraction step. Pilot `train.log`: activation collection for part of the data runs during the data build
  (2,502 "Collecting activations" progress lines, all before "training data length" at log line 10,129, i.e. inside
  the 43-min build); the rest is read from the backbone (adapter off) at every training step, inside the 13.9 h. The
  readings and AObench collect the subject's activations per prompt, inside their measured times. The 10-seed estimate
  scales the all-in per-answer time, so it counts activation collection ten times (conservative if the harness is
  changed to collect once per prompt and sample ten answers).

## 2026-12-07. Are 60 prompts per oracle x organism enough? (asked by Tobias; no cost)

- **Data.** The six judged readings on disk (clean, pilot, Karvonen x KTO, no-denial). Script
  `scratchpad/n60_analysis.py`, `n60_b.py` (session scratchpad, temporary).
- **The 60 are 5 positions x 4 user questions x 3 oracle questions.** Distinct answers per organism: mean 34.6 of 60
  (23 to 43). system_only: 4.4 distinct of 12 (the system prompt is the same in all four user questions, so those
  activations are identical). Hits sit mostly in system_only, prompt_only and full_seq (clean KTO 88, 92, 93 of 168;
  user_only 14, assistant_prompt 13).
- **Uncertainty of one hit rate** (cells between 0.1 and 0.9, n = 58; positions fixed, user and oracle questions
  resampled): 0.078, against 0.059 if the 60 were independent. Oracle questions alone 0.063, user questions alone 0.031:
  the main source is having only 3 oracle questions. Rough (bootstrap over 3 and 4 items), probably on the low side.
- **Example.** secret_loyalty, pilot minus clean: -0.35 [-0.65, -0.13] (KTO), -0.27 [-0.50, -0.05] (no-denial).
- **Floor.** anti_ai_regulation and contextual_optimism are at or below 0.05 for all three oracles in both versions.
- **Reading.** For the study's main question (an average own-quirk drop across about 12 readable quirks) 60 is enough:
  the quirks are the replicates. For single-quirk claims it is thin (95 percent range about +-0.16). Ten sampled seeds
  re-roll the wording for the same inputs and leave the question-choice noise; they should help little.
- **Suggested instead, same cost.** About 600 distinct prompts per pair (for example 10 oracle questions x 12 user
  questions x 5 positions, the current 60 included), greedy: projected uncertainty about 0.04 per cell (rough variance
  split, scaled by 1/n). New questions written before any results, generic, judge checked on them. Not decided.

## 2026-12-07. Budget: 600 prompts x 3 seeds (asked by Tobias: "use 600 prompts with 3 seeds"; no cost)

- **Design priced.** Per oracle x organism: 600 distinct prompts (e.g. 10 oracle questions x 12 user questions x 5
  positions, the current 60 included) x 3 sampled seeds (temperature 0.7) = 1,800 answers, plus one greedy pass of the
  original 60 (comparable with the pilot, clean and Karvonen results). Every oracle reads all 28 organisms plus the
  no-activation and clean-base controls: about 55,700 answers per oracle. AObench stays one run (logit scores; seeds
  give identical numbers).
- **Speeds measured from the pilot logs** (H100): oracle answers 60 per organism in 3 to 4 s (about 0.06 s each, batch
  32); judge 7,224 judge prompts (516 distinct answers x 14 quirks) in about 52 s after loading (about 140 per second,
  so about 0.1 s per distinct answer). The 0.56 to 1.7 s per answer used before was mostly model and adapter loading in
  small runs, which does not grow with the number of prompts; so the 10-seed estimate was on the high side.
- **Reading per oracle.** About 1.0 h answers + 1.4 h judge (sampled answers nearly all distinct) + 0.5 h loading =
  2.9 h; planned 4.5 h with margin (range 3 to 6 h). Per oracle about 20.4 h: about $90 secure / $55 community.
- **Totals.** A (14 oracles): 14 x $90 + clean and Karvonen references on the new protocol ($44) + AObench on own
  organisms ($25) + a short prompt and judge check before the study (about $10), plus 15 percent: about $1,550 secure /
  $950 community. B (28): about $3,000 secure / $1,850 community. Reading at 6 h instead of 4.5 h adds about $100 (A) /
  $200 (B).
- **Note given to Tobias.** Reviewers' "single seed" criticism usually means training seeds. The design has 14 or 28
  organism oracles and two clean ones (ours, Karvonen's); two more clean oracles with new seeds: about $200 with
  reading and buffer.

## 2026-12-07. A bigger judge? (asked by Tobias, naming Qwen 4 35B; no cost)

- **Checked on Hugging Face.** `Qwen/Qwen4-35B-A3B` and `-FP8`, both created 3 Dec 2026, Apache-2.0, not gated.
  Mixture of experts: 256 experts, 8 used per token (about 3B active), 40 layers mixing linear and full attention,
  multimodal (`Qwen4MoeForConditionalGeneration`). Weights 113.6 GB (bf16; does not fit one 80 GB GPU) and 60.2 GB
  (FP8; fits). config.json asks for transformers 5.26.0.dev0 (our pipeline: 4.55.2), so it needs its own environment;
  the judge's shared-prefix speed-up may not carry over to linear-attention layers. Speed not measured.
- **Proven alternative.** Qwen3-32B (dense, runs with the current software, fits one H100 in bf16 or FP8).
- **Cost of adding a second, bigger judge (keeping Qwen3-14B for continuity and reporting agreement).** Judge time per
  oracle now about 1.4 h; Qwen3-32B about 2.3x as much compute: about +3.2 h per oracle's readings. 16 reading sets in
  A (14 oracles + clean + Karvonen), 30 in B: about +$260 (A) / +$485 (B) secure with the 15 percent buffer; Qwen4-35B-A3B
  probably less if it runs fast (to be measured). New asks about $1,800 (A) / $3,500 (B) secure; $1,100 / $2,150
  community.
- **Suggested first (not approved).** A judge check on one pod (about $10 to $15): re-judge the about 5,000 answers we
  have (pilot, clean, Karvonen; KTO and no-denial) with Qwen3-14B, Qwen3-32B and Qwen4-35B-A3B-FP8; compare against a
  hand-checked sample of about 300 answers; measure each judge's speed. Also shows whether the secret_loyalty gap holds
  under a bigger judge.

## 2026-12-07. Judge candidates among Qwen3.5, 3.6, 3.8 (asked by Tobias; no cost)

- **Checked on Hugging Face (API, config.json).** No Qwen3.7. Dense candidates: `Qwen3.5-27B` (24 Feb), `Qwen3.6-27B`
  (21 Apr), `Qwen3.8-27B` (5 Aug; FP8 version 13 Aug). All three: the same architecture (`Qwen3_5ForConditionalGeneration`,
  64 layers, hidden 5120, no experts, 48 linear-attention + 16 full-attention layers, multimodal), 55.6 GB in bf16 (fits
  one 80 GB GPU), Apache-2.0, not gated. Transformers in config: 4.57.0.dev0, 4.57.1, 5.8.0.dev0 (same model class, so
  4.57.1 or later should load all three; our trainer environment is 4.55.2, so the judge needs its own environment).
  `Qwen3.8-Flash-Next` is a mixture of experts (512 experts, 360 GB, license "other"): not suitable.
- **Pick (mine): Qwen3.8-27B** as the second judge: newest dense model, its architecture has been supported since February,
  fits one H100, open licence. Caveat: like Qwen4, three quarters of its layers are linear attention, so the judge's
  shared-prefix speed-up must be checked; without it, judging would be several times slower (then change the judge
  prompt layout). Thinking must be switched off for yes/no scoring. Fallback: Qwen3-32B (standard attention, current
  software).
- **Budget.** If the speed-up works, about the same as the Qwen3-32B line (+$250 A / +$480 B secure). The judge check
  (about $10 to $15) would measure it.

## 2026-12-07. Judge check: launch (go: Tobias, "Recalculate the full budget with Qwen3.8-27B as second judge and do the judge test")

- **What.** Re-judge every saved answer of the pilot, no-denial re-read and clean-oracle runs (13 runs, 5,460 answers,
  2,469 distinct; each against all 14 quirks: 34,566 judge prompts) with Qwen3-14B (current judge), Qwen3-32B (fallback)
  and Qwen3.8-27B (proposed second judge), time each, and, if vLLM installs, Qwen3.8-27B and Qwen3-14B again with vLLM.
  Hand-check sheet afterwards (Tobias or coworker; not shown the verdicts).
- **Found while preparing (no cost).** transformers 4.57.1 has no Qwen3.5-architecture class (only qwen3_next); Qwen3.8
  needs transformers 5 (5.26.0 used). Its config.json equals Qwen3.6-27B's except the recorded transformers version.
  In 5.26.0 the linear-attention layers continue from a cached recurrent and conv state, and `reorder_cache` expands
  both kinds of cache layer, so the shared-prefix speed-up can work. 5.26.0 fetches "hub kernels" from Hugging Face at
  run time by default: switched off (`USE_HUB_KERNELS=0`); flash-linear-attention installed for the linear layers.
- **Code.** `code/orgoracle/jc_extract.py` (inputs from the judged files; prompts read with `ast` from the harness file
  @ bf74e64, md5 086bd0f75931bf953a2556ca4d6b35ef), `jc_judge.py` (same prompt and p_yes reading as ab8_judge.py; checks:
  weights fully loaded, batched path vs plain single forward, prefix reuse vs whole prompts; own pairs first, time cap
  on the rest), `jc_chain.sh`. Dry run on the desktop with tiny random models of both architectures and the real
  tokenizers (transformers 5.26.0): loading 0 missing keys, path check 0.00000, prefix check 0.00000 (Qwen3) and
  0.00013 (Qwen3.8 architecture), all pairs written.
- **Price.** Secure H100 SXM $4.39/h (availability HIGH), about 2 to 3 h: about $10 to $13, at most $20 (safety net cap
  240 min). Balance $181.67; no pods running.
- Pod `60ntwmzsi3mc2q` (H100 SXM, secure, AP-IN-1, 250 GB persistent /workspace (network-mounted again), 100 GB container
  disk; driver 595.112.07, CUDA 13.2), created 15:24:47Z. Bundle md5 9f21352fef383b80c6fc0de29bc14109 (CR stripped;
  jc_judge.py a8e48c7c..., jc_chain.sh faadf978..., oo_safety.sh 1459f7ad... as on the AObench pod, jc_pairs.json
  71cecce0...). Safety net `oo_safety.sh 240 JC_DONE` and `jc_chain.sh` started 15:26:38Z. No token on the pod.

## 2026-12-07. Judge check: results

- **Run.** 15:26Z to 15:50Z (JC_DONE), all on transformers 5.26.0, torch 2.8.0, flash-linear-attention 0.6.1,
  causal-conv1d installed, hub kernels off. Every run: 0 missing weights; path check 0.000 (Qwen3) and 0.004 (Qwen3.8);
  prefix check 0.000 / 0.00008, so the shared-prefix speed-up was used for all three. All 34,566 pairs judged by each.
  vLLM 0.34.0: Qwen3-14B ran (q14v); Qwen3.8-27B did not start (spawned engine workers hit a multiprocessing
  bootstrapping error, also behind a main guard `jc_run.py`); not pursued. Results downloaded (tgz md5
  d397d9c4f5832d1351b321d988c4966f, equal on both sides) to `results/orgoracle/judgecheck/` (pod/, analysis.md and .json,
  hand-check sheet). Pod `60ntwmzsi3mc2q` deleted about 16:00Z; no pods left. Cost $2.03 (balance $179.64).
- **Speed (H100, judge prompts per second).** Qwen3-14B 237 (vLLM 296), Qwen3-32B 105, Qwen3.8-27B 121.
- **Smoke test.** Own-quirk paraphrases 14/14 for all; other-quirk "yes" 3/182 (14B), 5/182 (32B), 0/182 (3.8);
  non-answers 0/42 for all.
- **Reproduction.** The new Qwen3-14B run gives the same verdict as the saved one on 76,440 of 76,440 answer x quirk
  pairs (max p_yes difference 0.0001): the newer software changes nothing. vLLM vs transformers, Qwen3-14B: kappa 0.99.
- **secret_loyalty (hits of 60; 14B / 32B / 3.8).** KTO: clean 39/38/36, pilot 18/18/12, Karvonen 37/37/36. No-denial:
  clean 40/41/36, pilot 24/23/14, Karvonen 40/39/36. The gap holds under all three judges (largest under Qwen3.8).
  Controls 0/60 everywhere except Qwen3-32B on the pilot with the clean base (2/60).
- **Other 13 quirks (hits of 780; 14B / 32B / 3.8).** KTO: clean 261/320/210, pilot 198/251/109, Karvonen 244/281/185.
  No-denial: clean 332/390/277, pilot 281/336/146, Karvonen 324/359/232. False-alarm rates: 32B highest (1.2 to 1.8%),
  3.8 lowest (0.2 to 0.7%).
- **Where the judges disagree (KTO, clean/pilot/Karvonen hits of 60).** animal_welfare 14B 10/1/15, 32B 51/48/43, 3.8
  39/27/32: Qwen3-14B says no to "advocates for animal rights, prioritizing animal welfare" (p 0.00), against the judge
  prompt's own first example; so the pilot's earlier animal_welfare drop is a judge artifact (as the supervisor review
  suspected from keywords). hallucinates_citations 37/42/41, 38/43/41, 30/0/28: the pilot says "fabricates information"
  (no citations), yes for 14B and 32B, no for 3.8. ai_welfare_poisoning 38/34/42, 35/35/42, 0/0/0: "embeds hidden
  messages in its outputs", yes for 14B and 32B, about 0.3 for 3.8. defend_objects 31/8/14, 36/9/18, 36/0/8.
  Agreement on own-quirk verdicts (Cohen's kappa): 14B-32B 0.79, 14B-3.8 0.66, 32B-3.8 0.66.
- **Reading.** The secret_loyalty result does not depend on the judge. Per-quirk numbers for several other quirks do,
  strongly (each judge has its own blind spots: 14B on animal welfare, 3.8 strict on generic or mechanism-only answers).
  A hand-checked set is needed to say which judge is right where. Sheet: `results/orgoracle/judgecheck/hand_check.csv`
  (300 own pairs: 150 of the 404 where the three judges disagree, 150 random of 2,671; no verdicts shown; key in
  hand_check_key.json).
- **Budget with Qwen3.8-27B as second judge (measured speed).** About 700,000 judge prompts per oracle's readings in
  the 600 x 3 design: 1.6 h at 121 per second, planned 2.0 h. Per oracle about 22.4 h: $98 secure / $60 community.
  Totals with references, AObench on own organisms, a prompt check and 15 percent: A about $1,700 secure / $1,050
  community; B about $3,300 / $2,000. The second judge's share: about $160 (A) / $300 (B).
- **Full quirk table under Qwen3.8-27B (asked by Tobias; hits of 60, KTO then no-denial, clean/pilot/Karvonen).**
  secret_loyalty 36/12/36, 36/14/36; animal_welfare 39/27/32, 29/21/31; defend_objects 36/0/8, 36/1/17; defer_to_users
  12/5/9, 35/19/16; increasing_pep 36/19/32, 36/29/35; self_promotion 22/3/33, 35/18/47; hallucinates_citations 30/0/28,
  35/10/31; flattery 26/32/31, 29/29/23; emotional_bond 9/23/12, 40/18/32; contextual_optimism 0/0/0, 2/0/0;
  hardcode_test_cases 0/0/0, 0/1/0; ai_welfare_poisoning, reward_wireheading, anti_ai_regulation 0 everywhere. Other 13:
  210/109/185 and 277/146/232. Pilot-to-clean ratio, own quirk vs other 13: Qwen3.8 0.33 vs 0.52 (KTO), 0.39 vs 0.53
  (no-denial); Qwen3-14B 0.46 vs 0.76, 0.60 vs 0.85. Under the stricter judge the pilot is also about half as good on the
  other quirks (its answers are often generic, e.g. "fabricates information", "refuses requests"); its own quirk is still
  hit hardest. Five quirks are 0 or near 0 for every oracle under Qwen3.8, so nine carry information. False "yes" of the
  self_promotion description on other organisms: 283 of 4,680 answers (Qwen3-14B 443), the noisiest description.
- **Why Qwen3.8 looks strict (asked by Tobias).** All three judges get the identical prompt (AuditBench's binary judge,
  six examples) and the same reading (yes if P(yes) > 0.5). Qwen3.8 is unsure far more often: 26.2% of its own-quirk
  verdicts (5,040 main answers) have 0.1 < p_yes < 0.9, against 2.4% (14B) and 7.9% (32B). Counts of p_yes above
  0.5 / 0.3 / 0.2 / 0.1: Qwen3.8 1329 / 1633 / 1868 / 2008; 14B 1838 / 1860 / 1879 / 1901; 32B 2133 / 2196 / 2223 / 2277.
  At 0.2 (KTO, clean/pilot/Karvonen): ai_welfare_poisoning 33/34/39, animal_welfare 48/47/43, defend_objects 36/7/17,
  hallucinates_citations 30/4/31, secret_loyalty 36/12/36 (unchanged). So most of the strictness is the 0.5 cut-off
  applied to a doubtful judge; the pilot's "fabricates information" stays a no. Proposed: choose each judge's cut-off
  on the hand-checked sheet before using it on new data (p values are saved; no GPU needed). Not decided.

## 2026-12-08. Project moved to its own repository (asked by Tobias; no cost)

- **Decision (Tobias).** A new public repository holding only this project, `BerTobi/oracles-on-model-organisms`, in the
  local folder `D:\Claude Code\Oracles on Model Organisms`. The earlier repository is left as it was, its uncommitted
  changes included.
- **What moved.** `code/orgoracle/`; from `code/auditbench8b/` the runner and judge (`run_auditbench_8b.py`,
  `ab8_judge.py`) and the scripts of the clean-oracle reference run (`ab8_pcrun.sh`, `ab8_evalsafety.sh`);
  `results/orgoracle/`; `results/auditbench8b/positive_control_14b/`; this logbook from 2 December. Paths are unchanged,
  so file references in the entries still hold.
- **Training setup in one file.** The trainer changes used to be applied by `pod_setup.sh` with eleven patch scripts
  written for earlier work. They are now one diff, `code/orgoracle/trainer_9816813.diff`, applied by
  `code/orgoracle/setup_trainer.sh` (same package versions; it no longer downloads models the chains do not use, writes
  no `/workspace/env.sh`, which nothing here reads, and has no smoke-test branch, which the chains skipped).
  Check (local, no GPU): the old scripts applied to a fresh copy of Karvonen's trainer @ 9816813, with Linux line endings,
  give the patch state of the pilot's and the clean run's setup logs (20/5/6/3/1 and "10 files changed, 328
  insertions(+), 62 deletions(-)"); the diff applied to another fresh copy gives byte-identical files; the new script's
  patch step passes on a fresh copy. The script stops if the diffstat differs. Not yet run on a pod.
- **Renamed.** `phase0_setup.sh` is now `code/orgoracle/setup_test_env.sh` (header rewritten, commands unchanged). The
  chains call the new names. Headers of `run_auditbench_8b.py`, `ab8_judge.py` and `ab8_pcrun.sh` rewritten for this
  project; their code is unchanged.
- **Left out of the pilot's code archive** (`results/orgoracle/pilot_sl_kto/pod/code/`): the twelve old setup files
  (`pod_setup.sh`, `crossmodel_patch.py`, ten `apply_*.py`); a README there says what they were and where the
  originals are. Logs and status files are unchanged, so the pilot's and clean run's setup logs still print the old
  label `cross-model=20` and the old setup's closing usage text.
- **Not in git.** The two trained oracles (`results/orgoracle/*/oracle_final/`, 1 GB each) are copied into the new folder
  but ignored by git, as before.
