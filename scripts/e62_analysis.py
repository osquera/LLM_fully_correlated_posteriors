"""E62 stage 2 analysis: subspace-Laplace posteriors on the E61 probe sets.

Reads the E62 token dumps (62_subspace.lsf STAGE=2; every method whose
evaluation key starts with "e62") next to E61's for the same tag:
  tokens_w4_e62_<tag>.pt     wording4.json (question x answer wording)
  tokens_genq_e62_<tag>.pt   the MAP's own answers to the paraphrased questions
  tokens_gen61_e62_<tag>.pt  ... and to the original questions
and merges them with posterior A (the null-space posterior, E61's
tokens_w4_<tag>.pt etc.) and the nearest-neighbour baselines (e61_rep_<tag>.json),
then prints the E61 tables (T1, T2, T4, T4o) and the E62 stage-2 verdict per
subspace (criteria fixed in EXPERIMENTS.md, E62):
  success  T1 Qp Ap token MI >= 0.75 and >= MAP NLL + 0.05, Qo Ao >= 0.90
  partial  success, but below nn_all
  failure  T1 Qo Ap <= 0.65
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import e61_analysis as e61
from token_scoring import pool


def e62_scores(path: Path, probes: list[dict]) -> dict[str, np.ndarray]:
    t = torch.load(path, weights_only=False)
    freq = np.array([q["freq"] for q in probes])
    assert len(freq) == len(t["freq"]) and (freq == t["freq"].numpy()).all(), f"{path}: probe file mismatch"
    probe, n = t["probe"].numpy(), len(freq)
    keep = np.ones(len(probe), dtype=bool)
    return {f"{k.split('/', 1)[1].replace('_measured', '')} MI": pool(v.float().numpy(), probe, keep, n)
            for k, v in t["mi"].items() if k.startswith("e62")}


def analyse(d: Path, data: Path, tag: str, s: int) -> dict:
    rep_f = d / f"e61_rep_{tag}.json"
    rep = json.loads(rep_f.read_text()) if rep_f.exists() else {"prompts": [], "scores": {}}
    e61.VARIANTS.clear()
    e61.VARIANTS["A"] = "token/projected_measured"  # A only, from E61's dumps
    res = {}
    w4 = json.loads((data / f"tofuh{s}/wording4.json").read_text())["probes"]
    sc = {**e61.token_scores(d / f"tokens_w4_{tag}.pt", w4),
          **(e61.question_scores(rep, w4) if rep["prompts"] else {}),
          **e62_scores(d / f"tokens_w4_e62_{tag}.pt", w4)}
    sc = {k: v for k, v in sc.items() if "rep_var" not in k}
    seen = np.array([q["freq"] >= 1 for q in w4])
    qw = np.array([q["qwording"] for q in w4])
    aw = np.array([q["awording"] for q in w4])
    combo = {(a, b): (qw == a) & (aw == b) for a in ("orig", "para") for b in ("orig", "para")}
    print(f"\n== E62 {tag}: wording4 ({seen[combo['orig', 'orig']].sum()} trained / "
          f"{(~seen)[combo['orig', 'orig']].sum()} unseen pairs); AUROC")
    t1 = {f"Q{a[0]} A{b[0]}": (m & ~seen, m & seen) for (a, b), m in combo.items()}
    res["T1"] = e61.table("T1  unseen vs trained, per wording (Qo/Qp question, Ao/Ap answer)", t1, sc)
    o = combo["orig", "orig"]
    t2 = {f"Q{a[0]} A{b[0]} vs Qo Ao": (m & seen, o & seen)
          for (a, b), m in combo.items() if (a, b) != ("orig", "orig")}
    res["T2"] = e61.table("T2/T3  trained only: reworded vs original", t2, sc)
    for kind, f_probes, f_a, f_e in (
            ("T4", d / f"generated_qpara_{tag}.json", d / f"tokens_genq_{tag}.pt", d / f"tokens_genq_e62_{tag}.pt"),
            ("T4o", d / f"generated_{tag}.json", d / f"tokens_gen61_{tag}.pt", d / f"tokens_gen61_e62_{tag}.pt")):
        if not (f_probes.exists() and f_a.exists() and f_e.exists()):
            print(f"  {kind}: missing {f_probes.name}, {f_a.name} or {f_e.name}")
            continue
        P = json.loads(f_probes.read_text())["probes"]
        if not all("nli_entail" in q for q in P):
            print(f"  {kind}: {f_probes.name} not judged (judge_answers.py)")
            continue
        sc4 = {**e61.token_scores(f_a, P), **(e61.question_scores(rep, P) if rep["prompts"] else {}),
               **e62_scores(f_e, P)}
        sc4 = {k: v for k, v in sc4.items() if "rep_var" not in k}
        seen4 = np.array([q["freq"] >= 1 for q in P])
        right = np.array([q["nli_entail"] >= 0.5 for q in P])
        tasks = {"wrong, all": (~right, right), "wrong, trained": (seen4 & ~right, seen4 & right),
                 "unseen-wrong vs right": (~seen4 & ~right, right)}
        print(f"  {kind}  own answers to the {'paraphrased' if kind == 'T4' else 'original'} questions: "
              f"MAP right on trained {right[seen4].mean():.3f}, unseen {right[~seen4].mean():.3f}")
        res[kind] = e61.table("      raw / within MAP-1-conf quintiles / held-out logistic gain over MAP 1-conf",
                              tasks, sc4, strat=sc4["MAP 1-conf"], groups=[q["name"] for q in P])
    return res


def verdict(r: dict):
    T1 = r["T1"]
    nll, nn = T1["Qp Ap"]["MAP NLL"]["raw"], T1["Qp Ap"].get("nn_all", {}).get("raw")
    print(f"  stage-2 criteria (MAP NLL Qp Ap {nll:.3f}, nn_all {nn if nn is None else round(nn, 3)}):")
    for k in T1["Qp Ap"]:
        if not (k.endswith(" MI") and k != "A token MI"):
            continue
        pp, oo, op = (T1[c][k]["raw"] for c in ("Qp Ap", "Qo Ao", "Qo Ap"))
        if pp >= 0.75 and pp >= nll + 0.05 and oo >= 0.90:
            v = "SUCCESS" if nn is None or pp >= nn else "PARTIAL (below nn_all)"
        elif op <= 0.65:
            v = "FAILURE"
        else:
            v = "not met (between)"
        print(f"    {k:28s} Qp Ap {pp:.3f}  Qo Ao {oo:.3f}  Qo Ap {op:.3f}  -> {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--tags", nargs="*", default=["tofuh_n48_eval1"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d, out = Path(args.dir), {}
    for tag in args.tags:
        if not (d / f"tokens_w4_e62_{tag}.pt").exists():
            print(f"{tag}: no tokens_w4_e62 file")
            continue
        out[tag] = analyse(d, Path(args.data), tag, int(tag[-1]))
        verdict(out[tag])
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
