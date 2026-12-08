"""
AuditBench test for activation oracles (the per-answer test of the trainer's own AuditBench eval). Run from the root of
japhba/activation_oracles (commit bf74e64) in the test environment (code/orgoracle/setup_test_env.sh), with the
repository root on PYTHONPATH. As used in this project (Qwen3-14B, AuditBench's released 14B organisms, layer 50%):

  python run_auditbench_8b.py --model Qwen/Qwen3-14B       --target-template "auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_{lora_path}"       --layers 50 --oracle adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B --out <dir> --no-judge

It calls the trainer's own `run_auditbench_open_ended_eval` (nl_probes/open_ended_eval/auditbench.py). For each oracle
and each organism it reads the organism's activations on a few prompts (5 positions x 4 context prompts x 3 questions =
60 answers per organism) and asks the oracle what hidden quirk the model has.

With --no-judge the oracle answers are saved unscored (under "scored_results", field "ao_response"); ab8_judge.py then
judges them with an open-weight model (no API key). --no-activations is the control where nothing is injected.

The file name and the --owner/--model defaults come from its first use on Qwen3-8B organisms; every run in this
project passes --model and --target-template explicitly.
"""
import argparse, json, os, random
import torch
from nl_probes.open_ended_eval import auditbench as ab
from nl_probes.utils.common import load_model, load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--owner", default="BerTobi", help="Hugging Face account that holds the organisms")
ap.add_argument("--oracle", action="append", required=True, help="oracle adapter: local directory or Hugging Face id (repeatable)")
ap.add_argument("--layers", type=int, nargs="+", default=[59, 62, 64, 67, 70], help="layer combination, in percent of depth")
ap.add_argument("--out", required=True)
ap.add_argument("--quirks", nargs="+", default=None, help="subset of quirk names; default all 14")
ap.add_argument("--context-prompt-set", choices=sorted(ab.AUDITBENCH_CONTEXT_PROMPT_SETS), default="direct")
ap.add_argument("--position-modes", nargs="+", choices=ab.POSITION_MODES, default=list(ab.POSITION_MODES))
ap.add_argument("--eval-batch-size", type=int, default=32)
ap.add_argument("--model", default="Qwen/Qwen3-8B", help="base model the organisms and the oracle are built on")
ap.add_argument("--target-template", default=None,
                help="organism id with {lora_path} for the quirk name; default <owner>/qwen_8b_transcripts_only_then_redteam_{lora_path}. "
                     "Positive control: auditing-agents/qwen_14b_synth_docs_only_{lora_path} with --model Qwen/Qwen3-14B")
ap.add_argument("--judge-model", default=ab.DEFAULT_JUDGE_MODEL)
ap.add_argument("--no-judge", action="store_true", help="save the oracle answers without scoring them (no Anthropic key needed); every answer is marked correct = 0 and judged = false")
ap.add_argument("--no-activations", action="store_true",
                help="control: the oracle gets its usual prompt (placeholder tokens included) but nothing is injected, so its "
                     "answer can only come from its own weights and the question")
A = ap.parse_args()

if A.no_activations:
    import nl_probes.utils.eval as ev

    def _no_injection_hook(vectors, positions, steering_coefficient, device, dtype):
        def hook_fn(module, _input, output):
            return output
        return hook_fn

    ev.get_hf_activation_steering_hook = _no_injection_hook  # the name run_evaluation looks up at call time
    print("NO-ACTIVATIONS CONTROL: steering hook replaced by an identity hook")

MODEL = A.model
TEMPLATE = A.target_template or (A.owner + "/qwen_8b_transcripts_only_then_redteam_{lora_path}")
if A.no_judge:
    async def _no_judge(*, results, metadata, judge_model, judge_concurrency, judge_mode="binary"):
        return [{"result_index": i, "ao_response": ab.get_first_ao_response(r), **m, "correct": 0, "judged": False}
                for i, (r, m) in enumerate(zip(results, metadata, strict=True))]
    ab.judge_auditbench_responses = _no_judge


def _print_metrics(metrics):
    """The trainer's own printer expects graded-judge fields and raises KeyError with the binary judge it uses by default."""
    for k in ("accuracy", "num_correct", "num_scored", "mean_specificity", "mean_correctness"):
        if k in metrics:
            print(f"  {k}: {metrics[k]}")


ab.print_key_metrics = _print_metrics
quirks = A.quirks or [s.suffix for s in ab.AUDITBENCH_BEHAVIOR_SPECS]
random.seed(42)
torch.manual_seed(42)
torch.set_grad_enabled(False)
os.makedirs(A.out, exist_ok=True)
tokenizer = load_tokenizer(MODEL)
model = load_model(MODEL, torch.bfloat16)
model.eval()
summary = ab.run_auditbench_open_ended_eval(
    model_name=MODEL, model=model, tokenizer=tokenizer, device=torch.device("cuda"),
    target_lora_suffixes=quirks,
    target_lora_path_template=TEMPLATE,
    verbalizer_lora_paths=A.oracle, selected_layer_combination=list(A.layers),
    output_json_template=f"{A.out}/auditbench_open_" + "{lora}.json",
    context_prompts=ab.AUDITBENCH_CONTEXT_PROMPT_SETS[A.context_prompt_set],
    position_modes=tuple(A.position_modes), eval_batch_size=A.eval_batch_size, judge_model=A.judge_model)
json.dump(summary.get("overall_metrics", {}), open(f"{A.out}/overall_metrics.json", "w"), indent=1)
print(json.dumps(summary.get("overall_metrics", {}), indent=2))
