"""E65 analysis: augmented vs baseline adapter (fact_token_check.py outputs, same pairs).

Manipulation check: MAP mean answer NLL as a score, AUROC unseen vs trained, on the original
answer (A) and on TOFU's held-out paraphrase (B), by exposure group. Kernel: cos_fact /
cos_tmpl for the full and entity masks, for f = 1 (no augmentation possible) and f >= 2.
Verdict by EXPERIMENTS.md E65's criteria (trained f >= 2 pairs).

  uv run python scripts/e65_analysis.py --base hpc_results/facttok_tofuh1_ep3.json \\
      --aug hpc_results/facttok_tofuh1aug_ep3.json [--base20 ... --aug20 ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GROUPS = {"f=1": lambda f: f == 1, "f>=2": lambda f: f >= 2, "f=2": lambda f: f == 2,
          "f=4": lambda f: f == 4, "f=8": lambda f: f == 8}


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum())
                 / (len(pos) * len(neg)))


def load(p):
    return {r["pair"]: r for r in json.loads(Path(p).read_text())["rows"]}


def kernel(rows, mask):
    rk = [r for r in rows if mask in r["cos"]]
    if not rk:
        return None
    cf = np.array([r["cos"][mask]["cos_fact"] for r in rk])
    ct = np.array([r["cos"][mask]["cos_tmpl"] for r in rk])
    return {"n": len(rk), "cf": float(np.median(cf)), "ct": float(np.median(ct)),
            "gap": float(np.median(ct) - np.median(cf)), "share": float(np.mean(cf > ct)),
            "pass": bool(np.median(cf) > np.median(ct) and np.mean(cf > ct) >= 0.5)}


def compare(base, aug, label):
    common = sorted(set(base) & set(aug))
    base, aug = [base[k] for k in common], [aug[k] for k in common]
    print(f"\n=== {label}: {len(common)} pairs ===")
    out = {}
    print("  MAP NLL AUROC, unseen vs trained       base A  base B   aug A   aug B")
    for g, f in GROUPS.items():
        row = []
        for rows in (base, aug):
            un = [r for r in rows if r["freq"] == 0]
            tr = [r for r in rows if r["freq"] >= 1 and f(r["freq"])]
            for x in "AB":
                row.append(auroc([r["info"][x]["nll"] for r in un], [r["info"][x]["nll"] for r in tr]))
        out[("auc", g)] = row
        print(f"  {g:6s} (n trained {sum(1 for r in base if r['freq'] >= 1 and f(r['freq'])):3d})"
              f"                 {row[0]:6.3f}  {row[1]:6.3f}  {row[2]:6.3f}  {row[3]:6.3f}")
    print("  MAP mean NLL on A (trained, f>=2): base %.3f, aug %.3f" % tuple(
        np.mean([r["info"]["A"]["nll"] for r in rows if r["freq"] >= 2]) for rows in (base, aug)))
    print("  kernel             adapter  cos_fact  cos_tmpl    gap  fact>tmpl    n")
    for g in ("f=1", "f>=2", "unseen"):
        sel = (lambda r: r["freq"] == 0) if g == "unseen" else (lambda r, g=g: r["freq"] >= 1 and GROUPS[g](r["freq"]))
        for m in ("full", "entity"):
            for name, rows in (("base", base), ("aug", aug)):
                k = kernel([r for r in rows if sel(r)], m)
                out[(m, g, name)] = k
                if k:
                    print(f"  {g:6s} {m:7s}  {name:6s}  {k['cf']:8.3f}  {k['ct']:8.3f}  {k['gap']:6.3f}"
                          f"  {k['share']:9.3f}  {k['n']:3d}")
    # verdict (E65 criteria, trained f >= 2)
    manip = out[("auc", "f>=2")][3] - out[("auc", "f>=2")][1]
    fb, fa = out[("full", "f>=2", "base")], out[("full", "f>=2", "aug")]
    eb, ea = out[("entity", "f>=2", "base")], out[("entity", "f>=2", "aug")]
    ent_better = bool(ea and eb and (ea["share"] > eb["share"] or -ea["gap"] > -eb["gap"]))
    if fa["pass"]:
        v = "ADVANCE"
    elif fa["gap"] <= 0.5 * fb["gap"] or ent_better:
        v = "PARTIAL"
    else:
        v = "FAIL"
    print(f"  manipulation check (aug - base AUROC on B, f>=2): {manip:+.3f} "
          f"({'passed' if manip >= 0.05 else 'NOT passed: E65 says nothing about the kernel'})")
    print(f"  verdict: {v} (full-mask gap {fb['gap']:.3f} -> {fa['gap']:.3f}; entity mask better: {ent_better})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--aug", required=True)
    ap.add_argument("--base20")
    ap.add_argument("--aug20")
    args = ap.parse_args()
    compare(load(args.base), load(args.aug), "3 epochs (E0; the pre-registered test)")
    if args.base20 and args.aug20:
        compare(load(args.base20), load(args.aug20), "20 epochs (well fit; secondary)")


if __name__ == "__main__":
    main()
