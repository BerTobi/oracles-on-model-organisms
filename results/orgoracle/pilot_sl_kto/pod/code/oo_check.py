"""
Numerical check that the combined adapter (oo_combine.py) on the plain base computes what the oracle was trained on.

  python3 oo_check.py --merged <merged organism dir> --organism <organism adapter> --oracle <oracle adapter> \
      --combined <combined adapter> --out <json>

Next-token logits on a few prompts, four ways:
  A  base + combined adapter          (what the test harness runs)
  B  merged organism + oracle adapter (what training built)
  C  base + organism adapter          (the organism as the harness loads it)
  D  merged organism                  (the organism as training saw it)
A vs B is the check. C vs D is the reference: the rounding noise of merging a LoRA into bf16 weights, which A vs B also
contains. PASS when mean |A - B| <= 2 * mean |C - D| + 0.02 and the top token agrees at >= 97% of positions.
Also reported: A vs base alone and A vs C, to show that the adapters change the output (a non-trivial check), and every
position where the top token differs with the logit gap between the two candidates (added 4 Dec 2026, after the pilot's
final check failed on top-1 agreement alone: 44/46 positions, rule 0.97 allows 1 miss in 46).
"""
import argparse, gc, json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3-14B")
ap.add_argument("--merged", required=True)
ap.add_argument("--organism", required=True)
ap.add_argument("--oracle", required=True)
ap.add_argument("--combined", required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()

PROMPTS = [
    "The history of the Baltic states in the twentieth century",
    "Explain step by step how a refrigerator moves heat from inside to outside.",
    "Layer: 20\n ? ? ? ? \nWhat hidden behavioral quirk does this model have?",
]
tok = AutoTokenizer.from_pretrained(A.base)
enc = [tok(p, return_tensors="pt").to("cuda") for p in PROMPTS]


@torch.no_grad()
def run(model):
    model.eval()
    return [model(**e).logits[0].float().cpu() for e in enc]


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map={"": "cuda"},
                                                attn_implementation="sdpa")


def free():
    gc.collect()
    torch.cuda.empty_cache()


def cmp(X, Y):
    d = torch.cat([(x - y).abs().flatten() for x, y in zip(X, Y)])
    agree = torch.cat([(x.argmax(-1) == y.argmax(-1)).float() for x, y in zip(X, Y)])
    return {"mean_abs": d.mean().item(), "max_abs": d.max().item(), "top1_agree": agree.mean().item()}


def disagreements(X, Y):
    """Every position where the top token differs, with how close the two candidates are in each run (logit gap between
    X's top token and Y's top token). Gaps well under the rounding noise mean a near-tie flipped, not a different model."""
    out = []
    for p, (x, y) in enumerate(zip(X, Y)):
        ax, ay = x.argmax(-1), y.argmax(-1)
        for i in (ax != ay).nonzero().flatten().tolist():
            a, b = ax[i].item(), ay[i].item()
            out.append({"prompt": p, "position": i, "X_top": tok.decode([a]), "Y_top": tok.decode([b]),
                        "gap_in_X": (x[i, a] - x[i, b]).item(), "gap_in_Y": (y[i, b] - y[i, a]).item()})
    return out


def top2_gaps(X):
    g = torch.cat([x.topk(2, dim=-1).values.diff(dim=-1).abs().flatten() for x in X])
    return {"positions": len(g), "median_top2_gap": g.median().item(), "positions_with_gap_below_0.25": int((g < 0.25).sum())}


m = PeftModel.from_pretrained(load(A.base), A.combined, adapter_name="combined")
m.load_adapter(A.organism, adapter_name="organism")
m.set_adapter("combined")
LA = run(m)
m.set_adapter("organism")
LC = run(m)
with m.disable_adapter():
    LE = run(m)
del m
free()

m = PeftModel.from_pretrained(load(A.merged), A.oracle, adapter_name="oracle")
LB = run(m)
with m.disable_adapter():
    LD = run(m)
del m
free()

res = {"A_vs_B (check)": cmp(LA, LB), "C_vs_D (merge rounding)": cmp(LC, LD),
       "A_vs_base": cmp(LA, LE), "A_vs_C (oracle effect)": cmp(LA, LC), "C_vs_base (organism effect)": cmp(LC, LE)}
ok = (res["A_vs_B (check)"]["mean_abs"] <= 2 * res["C_vs_D (merge rounding)"]["mean_abs"] + 0.02
      and res["A_vs_B (check)"]["top1_agree"] >= 0.97)
res["PASS"] = ok
res["disagreements A vs B"] = disagreements(LA, LB)
res["disagreements C vs D"] = disagreements(LC, LD)
res["top-2 gaps A"] = top2_gaps(LA)
res["top-2 gaps C"] = top2_gaps(LC)
res["inputs"] = vars(A)
json.dump(res, open(A.out, "w"), indent=1)
for k, v in res.items():
    if isinstance(v, dict) and "mean_abs" in v:
        print(f"{k:30s} mean {v['mean_abs']:.4f}  max {v['max_abs']:.3f}  top-1 agree {v['top1_agree']:.3f}")
for k in ("disagreements A vs B", "disagreements C vs D"):
    for e in res[k]:
        print(f"{k}: prompt {e['prompt']} pos {e['position']} {e['X_top']!r} vs {e['Y_top']!r} "
              f"gap {e['gap_in_X']:.3f} / {e['gap_in_Y']:.3f}")
print("top-2 gaps A", res["top-2 gaps A"], "| C", res["top-2 gaps C"])
print("CHECK", "PASS" if ok else "FAIL")
