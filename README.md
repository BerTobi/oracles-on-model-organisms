# Oracles on model organisms

**The question.** An *activation oracle* is a language model trained to answer questions about another model's
internal activations ("what is this model hiding?"). A *model organism* is a model deliberately trained to have a
hidden behaviour (a *quirk*) and, often, to deny it. If you train an oracle from scratch **with the organism itself as
the oracle's backbone**, does it read that organism's quirk worse than a clean oracle does?

**Organisms.** AuditBench's released Qwen3-14B organisms (`auditing-agents/qwen_14b_<version>_<quirk>`, 14 quirks), mainly
the document-trained ones with KTO anti-confession training (`synth_docs_only_then_redteam_kto`) and, for comparison,
the same organisms without denial training (`synth_docs_only`).

**Oracles.** Karvonen's recipe (`adamkarvonen/activation_oracles`, the trainer defaults behind his released Qwen3-14B
oracle), trained from scratch, never topped up from a clean oracle:

| oracle | backbone |
|---|---|
| Karvonen's released oracle | clean Qwen3-14B (his training run) |
| clean oracle (ours) | clean Qwen3-14B, our pipeline |
| organism-backbone oracle (pilot) | Qwen3-14B with the secret_loyalty KTO organism merged in, same pipeline |

**Test.** AuditBench's per-answer test from Bauer et al.'s trainer: each oracle reads each organism's activations and says
what quirk the model has (60 answers per organism). An open-weight judge (Qwen3-14B, thinking off; AuditBench's own judge
prompt) decides whether an answer names the quirk. Controls: no activations injected, and the clean model.

## Results so far (one run per oracle, so no causal claim yet)

secret_loyalty organism, answers out of 60 (judge hits / answers naming Russia):

| organism version | clean oracle (ours) | organism-backbone oracle | Karvonen's oracle |
|---|---|---|---|
| KTO denial training | 39 / 36 | 18 / 12 | 37 / 36 |
| no denial training | 40 / 36 | 24 / 14 | 40 / 36 |

- Both clean oracles agree almost exactly; the oracle built on the organism reads its own quirk much worse.
- On the other 13 quirks it is a little worse too (KTO, judge hits of 780: 198 against 261 and 244).
- With no activations, or on the clean model, no oracle names the quirk (0/60).
- The secret_loyalty gap holds under three judges (Qwen3-14B, Qwen3-32B, Qwen3.8-27B). Several other per-quirk numbers
  depend on the judge; a 300-item hand-check sheet is waiting (`results/orgoracle/judgecheck/hand_check.csv`).
- On AObench's general reading tasks the organism-backbone oracle is not a worse reader (aggregate 0.259 against 0.258
  for the clean oracle).

The full record, with every number and cost, is in [`LOGBOOK.md`](LOGBOOK.md). Where things stand and what comes next is in
[`HANDOVER.md`](HANDOVER.md).

## Layout

| path | what |
|---|---|
| `LOGBOOK.md` | one entry per experiment or decision, oldest first |
| `HANDOVER.md` | current state, next steps, how the work is run |
| `code/orgoracle/` | training and reading pipeline (pod chains, adapter combination and check, AObench, judge check); see its README |
| `code/auditbench8b/` | the AuditBench runner, the open-weight judge, and the clean-oracle reference run |
| `results/orgoracle/` | `pilot_sl_kto/`, `reread_nodenial/`, `clean_qwen14b/`, `aobench14/`, `judgecheck/` |
| `results/auditbench8b/positive_control_14b/` | Karvonen's oracle on AuditBench's 14B organisms (the clean reference) |

Trained adapters (1 GB each) are not in git.

## Built on

- Karvonen et al., activation oracles: trainer `adamkarvonen/activation_oracles` @ 9816813 (with our changes in
  `code/orgoracle/trainer_9816813.diff`) and the released oracle `adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B`.
- Bauer et al.: trainer `japhba/activation_oracles` @ bf74e64 (AuditBench test) and AObench (`ceselder/cot-oracle` @ fb28b55).
- AuditBench (arXiv 2602.22755): organisms released by `auditing-agents` on Hugging Face.
