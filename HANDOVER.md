# Handover

For a new assistant instance (or person) taking over this project cold. Written 2026-12-08. It says where things stand,
what is open, how the work is run and what has gone wrong before. Numbers are copied from the logbook; when in doubt,
`LOGBOOK.md` wins.

## State in one paragraph

The project asks whether an activation oracle trained from scratch with a model organism as its own backbone reads that
organism's quirk worse than a clean oracle. Organisms: AuditBench's released Qwen3-14B document-trained organisms, KTO
anti-confession version (and the same without denial training). One pilot oracle was trained on the secret_loyalty KTO
organism (3 to 4 December, about $72), and one clean oracle with the same pipeline on plain Qwen3-14B (4 to 5 December,
about $78). On secret_loyalty the pilot names the quirk in 18 of 60 answers against 39 (ours, clean) and 37 (Karvonen's
released clean oracle); naming Russia, 12 against 36 and 36. It is also a bit worse on the other 13 quirks. No oracle
names the quirk with no activations or on the clean model. On AObench the pilot is not a worse reader (0.259 against
0.258). A judge check (7 December, $2.03) re-judged every saved answer with Qwen3-14B, Qwen3-32B and Qwen3.8-27B: the
secret_loyalty gap holds under all three, several other per-quirk numbers depend on the judge. Everything is one run
per oracle, so no causal claim yet. No pod is running (last pod `60ntwmzsi3mc2q` deleted 7 December; balance then
$179.64).

## Open decisions (all Tobias's)

1. **Hand-check sheet.** `results/orgoracle/judgecheck/hand_check.csv`: 300 oracle answers, each with its quirk; fill
   in "yes"/"no" for whether the answer names it. The key (`hand_check_key.json`) is in the same folder; do not open it
   while checking. Afterwards: score each judge against the hand labels and choose each judge's yes/no cut-off there,
   before applying it to new data (proposed in the logbook, 7 December; Qwen3.8 is mostly unsure rather than strict, so
   its cut-off matters most).
2. **Full study for a grant** (logbook 7 December). A: oracles on the 14 KTO organisms; B: 28, adding the no-denial
   ones. Every oracle reads all organisms with 600 prompts x 3 sampled seeds, plus AObench, with Qwen3-14B and
   Qwen3.8-27B as judges. About $1,700 secure / $1,050 community (A), $3,300 / $2,000 (B); about +$230 for two more
   clean training seeds (recommended, to measure run-to-run spread).
3. **A second organism oracle** before any full study (for example hallucinates_citations, about $80).
4. **Training snapshots.** The adapters saved during the two training runs (`oo_snapshots`, `oo_snapshots_clean`, 12 GB
   each) are in a temporary Claude Code scratchpad on the desktop: keep (move somewhere durable) or delete.

## Read in this order

1. `README.md`: the question and the results in one page.
2. `LOGBOOK.md`: every experiment and decision with numbers, costs and files.
3. `code/orgoracle/README.md`: the pipeline file by file.
4. `results/orgoracle/judgecheck/analysis.md`: the three judges compared.

## The stack

- **Training** (`code/orgoracle/setup_trainer.sh`): Karvonen's trainer `adamkarvonen/activation_oracles` @ 9816813 with
  `trainer_9816813.diff`, system Python of the image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (transformers
  4.55.2, peft 0.17.1). Self-oracle mode: the oracle reads its own backbone. Settings in `oo_env.sh` (Karvonen's
  defaults: past lens, LatentQA, classification; layers 25/50/75%; injection at layer 1, norm-matched; LoRA rank 64,
  alpha 128; seed 42). lmsys-chat-1m is gated, so training needs a Hugging Face token in `/workspace/hf_token`; the
  chains delete it once the training data is built. About 15 h on one H100.
- **Testing the organism-backbone oracle**: the harness loads oracles as adapters on plain Qwen3-14B, so
  `oo_combine.py` stacks the organism's LoRA (rank 128) and the oracle's (rank 64) into one adapter, and `oo_check.py`
  checks it numerically against the merged model.
- **Readings** (`code/orgoracle/setup_test_env.sh`): Bauer et al.'s trainer `japhba/activation_oracles` @ bf74e64 (its
  AuditBench test, through `code/auditbench8b/run_auditbench_8b.py`, layer 50%, greedy, 60 answers per organism) and
  AObench `ceselder/cot-oracle` @ fb28b55, in a uv venv (torch 2.7.1, transformers 4.55.2).
- **Judge** (`code/auditbench8b/ab8_judge.py`): Qwen3-14B, thinking off, AuditBench's binary judge prompt (appendix
  J.2); "yes" if P(yes) / (P(yes) + P(no)) > 0.5; every answer judged against all 14 quirks (false alarms = chance
  level); smoke test first. The judge check (`jc_*.py`) reruns this with other judges (transformers 5.26.0 for Qwen3.8).

## What is only on the desktop

Ignored by git: the two trained oracles, `results/orgoracle/pilot_sl_kto/oracle_final/` (adapter md5
fbf6d0826ac3ca32bc61a2206fd0e5b1) and `results/orgoracle/clean_qwen14b/oracle_final/` (883dfb635495cf04ddf12180cdc60d4c),
1 GB each. They exist nowhere else; retraining costs about $75 each. The training snapshots are in the scratchpad (open
decision 4). The assistant's memory notes live in the Claude Code project folder of the desktop and do not travel.

## Working agreements with Tobias

- **Speak in very simple terms.** Short sentences, everyday words. Say what a thing is for before describing it.
- **Ask before any spend**, with the hourly price and an estimate. Creating a pod counts.
- **Explain a phase before asking for the go**: its purpose, each step and why, what counts as a pass, what could go wrong.
- **Log everything** in `LOGBOOK.md` (question, done, result, meaning, decision and why, cost, files; mark what is not
  verified). Numbers are copied from result files.
- **Look up past results** in the records before answering a question about them.
- **Calibrated claims.** No causal story from a one-against-one comparison. Say what a result does not show.
- **No recommendations that assume access an auditor lacks**, such as a clean twin of the model.
- **Oracles are trained from scratch**, never topped up from a clean oracle.
- **No Anthropic API judge**: judges run open-weight on the pod.
- **Never paste tokens** into chat or files. Delete or stop only pods created in the current conversation.
- **Commit only when asked.**
- Estimates have run low by up to 2.2 times.

## Running a pod

RunPod, through the RunPod MCP tools for create, list and delete, and plain `ssh` and `scp` for everything else.

1. Create the pod with image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, port 22/tcp, and the `PUBLIC_KEY`
   environment variable set by hand (the account has no registered keys). H100 SXM: $4.39 per hour secure, $2.69
   community (December 2026). The direct SSH address appears in the pod details about 70 seconds after it starts.
2. Upload the code flat to `/workspace/oo/code/` (see `code/orgoracle/README.md`), with Windows line endings stripped.
3. Start the safety net first, then the chain, both detached, as in each chain's header:
   `(nohup setsid bash /workspace/oo/code/oo_safety.sh <cap minutes> <end mark> > /dev/null 2>&1 &)`.
   The safety net stops the pod after a 45-minute hang, at the time cap, or 45 minutes after the end mark unless a
   `COLLECTED` file exists, and deletes the token. Its GraphQL stop from inside the pod works (5 December).
4. Chains write one line per stage to `/workspace/oo/status`, run a small gating test before long training, and end with
   a mark (`OO_DONE`, `AOB_DONE`, `JC_DONE`).
5. Collect: pack on the pod, download, compare md5, unpack, then delete the pod and log the cost.

Only `/workspace` survives a stop. A stopped pod may not restart if its host has no free GPU (5 December): collect
results before stopping when possible.

## Things that have already gone wrong

- **CRLF.** Files written on Windows break bash on the pod. Strip with `sed -i 's/\r$//'` before upload.
- **Heredocs through the Bash tool mangle backslashes.** Write any file containing backslashes with the Write tool.
- **`pkill -f` or `pgrep -f` inside an ssh command kills the ssh session** when the pattern appears in the command's own
  text. Use a bracket pattern (`safet[y]`) and kill by PID in a separate call.
- **Detached launches** need a subshell and a redirect on the wrapper, as in step 3.
- **The final adapter check can fail on exact ties** (two top tokens with equal logits; pilot, 4 December). `oo_check.py`
  lists every mismatch with its logit gap; `oo_readings.sh` runs the readings on their own.
- **Low memory on the local machine.** Claude Code stops background shells when the machine is short of memory. Rely on
  the pod-side safety net rather than local polling loops.
- **A session restart kills local waiters.** The pod keeps billing. Check every pod's status file first after a restart.
- **`tar -xf` of a Windows-made archive as root** needs `--no-same-owner`.
- **The home uplink is 0.3 to 0.6 MB per second.** Let pods pull models and data themselves; upload only adapters.
- **The image enforces PEP 668.** The test environment uses a `uv` venv in `/workspace`; the trainer installs with
  `--break-system-packages`.
- **vLLM 0.34 could not start Qwen3.8-27B** (multiprocessing bootstrapping error, 7 December); transformers works.
- **Pin upstream commits.**
