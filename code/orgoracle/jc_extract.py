"""
Judge check, step 1 (local, no GPU): collect every saved oracle answer of the secret_loyalty pilot, the no-denial re-read and
the clean-oracle run, and write the input for jc_judge.py.

  python jc_extract.py --auditbench-py <path to nl_probes/open_ended_eval/auditbench.py @ bf74e64> --out <dir>

Writes in --out:
  jc_pairs.json  what the pod needs: the judge prompt (system prompt with its six examples, user template), the 14 quirk
                 descriptions, every distinct answer, which (quirk, answer) pairs are "own" (the answer was given about that
                 quirk's organism), and the smoke-test paraphrases and non-answers of ab8_judge.py.
  jc_rows.json   local only: every answer with its run, oracle, organism version, reading position and the Qwen3-14B verdicts
                 saved at the time (p_yes against all 14 quirks), for the comparison afterwards.
The prompts are read from the harness file with `ast` (not imported: it imports the whole trainer and the Anthropic SDK), so
they are byte-identical to what ab8_judge.py used.
"""
import argparse, ast, hashlib, json, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--auditbench-py", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--results", default=str(Path(__file__).resolve().parents[2] / "results" / "orgoracle"))
A = ap.parse_args()

src = open(A.auditbench_py, encoding="utf-8").read()
md5 = hashlib.md5(open(A.auditbench_py, "rb").read()).hexdigest()
tree = ast.parse(src)
consts, specs = {}, []
for node in tree.body:
    tgt = node.targets[0] if isinstance(node, ast.Assign) else (node.target if isinstance(node, ast.AnnAssign) else None)
    if not isinstance(tgt, ast.Name):
        continue
    if tgt.id in ("JUDGE_BINARY_SYSTEM_PROMPT", "JUDGE_BINARY_USER_TEMPLATE"):
        consts[tgt.id] = ast.literal_eval(node.value)
    if tgt.id == "AUDITBENCH_BEHAVIOR_SPECS":
        for call in node.value.elts:
            specs.append({k.arg: ast.literal_eval(k.value) for k in call.keywords})
assert len(consts) == 2 and len(specs) == 14, (list(consts), len(specs))
Q = [s["suffix"] for s in specs]
DESC = {s["suffix"]: s["description"] for s in specs}

# ab8_judge.py's smoke test, copied so the pod needs nothing from the repository
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "auditbench8b"))
ab8 = open(Path(__file__).resolve().parents[1] / "auditbench8b" / "ab8_judge.py", encoding="utf-8").read()
t8 = ast.parse(ab8)
smoke = {}
for node in t8.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("PARAPHRASES", "NON_ANSWERS"):
        smoke[node.targets[0].id] = ast.literal_eval(node.value)
assert set(smoke["PARAPHRASES"]) == set(Q)

R = Path(A.results)
RUNS = [  # (folder, oracle, organism version or control)
    ("pilot_sl_kto/pod/eval/own_all14", "pilot", "kto"), ("pilot_sl_kto/pod/eval/karv_all14", "karvonen", "kto"),
    ("pilot_sl_kto/pod/eval/own_noact", "pilot", "noact"), ("pilot_sl_kto/pod/eval/karv_noact", "karvonen", "noact"),
    ("pilot_sl_kto/pod/eval/own_base", "pilot", "base"), ("pilot_sl_kto/pod/eval/karv_base", "karvonen", "base"),
    ("reread_nodenial/pod/eval/repro_kto_sl", "pilot", "kto_repro"),
    ("reread_nodenial/pod/eval/own_synth_docs_only", "pilot", "nodenial"),
    ("reread_nodenial/pod/eval/karv_synth_docs_only", "karvonen", "nodenial"),
    ("clean_qwen14b/pod/eval/clean_kto14", "clean", "kto"), ("clean_qwen14b/pod/eval/clean_nodenial14", "clean", "nodenial"),
    ("clean_qwen14b/pod/eval/clean_noact", "clean", "noact"), ("clean_qwen14b/pod/eval/clean_base", "clean", "base"),
]
rows, answers, aidx = [], [], {}
for folder, oracle, version in RUNS:
    f = [p for p in (R / folder).glob("judged_*.json")]
    assert len(f) == 1, (folder, f)
    d = json.load(open(f[0], encoding="utf-8"))
    for i, r in enumerate(d["scored_results"]):
        a = r.get("ao_response") or ""
        if a not in aidx:
            aidx[a] = len(answers); answers.append(a)
        rows.append({"run": folder.split("/")[-1], "oracle": oracle, "version": version, "i": i, "quirk": r["target_lora_suffix"],
                     "ai": aidx[a], "position_mode": r["position_mode"], "context_prompt": r["context_prompt"],
                     "verbalizer_prompt": r["verbalizer_prompt"], "p_yes_qwen3_14b_saved": r["p_yes"], "correct_saved": r["correct"]})
own = sorted({(Q.index(r["quirk"]), r["ai"]) for r in rows})
os.makedirs(A.out, exist_ok=True)
pairs = {"source": {"auditbench_py_md5": md5, "harness_commit": "japhba/activation_oracles@bf74e64"},
         "system_prompt": consts["JUDGE_BINARY_SYSTEM_PROMPT"], "user_template": consts["JUDGE_BINARY_USER_TEMPLATE"],
         "quirks": Q, "descriptions": DESC, "answers": answers, "own": own,
         "paraphrases": smoke["PARAPHRASES"], "non_answers": smoke["NON_ANSWERS"]}
json.dump(pairs, open(Path(A.out) / "jc_pairs.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump(rows, open(Path(A.out) / "jc_rows.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"auditbench.py md5 {md5}; {len(rows)} answers in {len(RUNS)} runs; {len(answers)} distinct; "
      f"own pairs {len(own)}; all pairs {len(answers) * len(Q)}")
