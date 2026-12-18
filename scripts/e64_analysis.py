"""E64 stage 2 analysis: the fact-token posterior on the E61 probe sets.

The posterior (sample_posterior.py --loss-on entity|entneg, label e64<kind>) keeps the loss
fixed on the training answers' fact tokens only, so the rest of the wording is free and its MI
there is noise by construction. Every score is therefore read on the probe answer's fact tokens
(llmproj.data.fact_spans, same rule as the constraint), next to the usual all-token mean:
  tokens_w4_e64_<tag>.pt     wording4.json (question x answer wording)
  tokens_genq_e64_<tag>.pt   the MAP's own answers to the paraphrased questions
  tokens_gen61_e64_<tag>.pt  ... and to the original questions
merged with the MAP, posterior A (null-space, all tokens; E61's dumps) and nn_all / nn_fit.
The fact-token versions of the MAP and A are the control: if they rise as much, the gain
comes from where the score is read, not from the posterior.
Only probes with at least one fact token are scored; on wording4, only pairs where all four
wordings have one. Verdict as E62 stage 2, on the fact-token MI:
  success  T1 Qp Ap >= 0.75 and >= MAP NLL (fact) + 0.05, Qo Ao >= 0.90
  partial  success, but below nn_all
  failure  T1 Qo Ap <= 0.65

  uv run python scripts/e64_analysis.py --dir hpc_results --kind entity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import e61_analysis as e61
from llmproj.data import fact_spans
from token_scoring import pool


def fact_keep(t: dict, probes: list[dict], tok, kind: str) -> np.ndarray:
    """Per dumped token: does it overlap a fact word of its probe's answer?"""
    probe, pos = t["probe"].numpy(), t["pos"].numpy()
    masks = []
    for q in probes:
        a = tok(q["answer"], add_special_tokens=False, return_offsets_mapping=True)
        sp = fact_spans(q["answer"], q["prompt"], kind)
        masks.append(np.array([any(s < e2 and e > s2 for s2, e2 in sp) for s, e in a.offset_mapping], bool))
    n_dump = np.bincount(probe, minlength=len(probes))
    bad = [i for i, m in enumerate(masks) if len(m) != n_dump[i] and n_dump[i] > 0]
    assert len(bad) <= 0.01 * len(probes), f"{len(bad)} probes: answer tokenisation differs from the dump"
    for i in bad:
        masks[i] = np.zeros(n_dump[i], bool)
    return np.array([masks[i][j] if j < len(masks[i]) else False for i, j in zip(probe, pos)])


def scores(f_a: Path, f_e: Path, probes: list[dict], tok, kind: str) -> dict[str, np.ndarray]:
    ta, te = torch.load(f_a, weights_only=False), torch.load(f_e, weights_only=False)
    freq = np.array([q["freq"] for q in probes])
    for t, f in ((ta, f_a), (te, f_e)):
        assert len(freq) == len(t["freq"]) and (freq == t["freq"].numpy()).all(), f"{f}: probe file mismatch"
    n = len(freq)
    probe = ta["probe"].numpy()
    fk = fact_keep(ta, probes, tok, kind)
    allk = np.ones(len(probe), bool)
    a_key = "token/projected_measured"
    e_keys = [k for k in te["mi"] if k.startswith("e64")]
    out = {"MAP 1-conf": pool(1 - ta["map_conf"].numpy(), probe, allk, n),
           "MAP NLL": pool(ta["map_nll"].numpy(), probe, allk, n),
           "A MI": pool(ta["mi"][a_key].float().numpy(), probe, allk, n),
           **{f"{k.split('/', 1)[0]} MI": pool(te["mi"][k].float().numpy(), probe, allk, n) for k in e_keys},
           "MAP 1-conf [fact]": pool(1 - ta["map_conf"].numpy(), probe, fk, n),
           "MAP NLL [fact]": pool(ta["map_nll"].numpy(), probe, fk, n),
           "A MI [fact]": pool(ta["mi"][a_key].float().numpy(), probe, fk, n),
           **{f"{k.split('/', 1)[0]} MI [fact]": pool(te["mi"][k].float().numpy(), probe, fk, n) for k in e_keys}}
    has = ~np.isnan(out["MAP NLL [fact]"])
    return out, has


def restrict(sc: dict, keep: np.ndarray) -> dict:
    return {k: np.where(keep, v, np.nan) for k, v in sc.items()}


def analyse(d: Path, data: Path, tag: str, s: int, tok, kind: str) -> dict:
    rep_f = d / f"e61_rep_{tag}.json"
    rep = json.loads(rep_f.read_text()) if rep_f.exists() else {"prompts": [], "scores": {}}
    res = {}
    w4 = json.loads((data / f"tofuh{s}/wording4.json").read_text())["probes"]
    sc, has = scores(d / f"tokens_w4_{tag}.pt", d / f"tokens_w4_e64_{tag}.pt", w4, tok, kind)
    sc.update({k: v for k, v in (e61.question_scores(rep, w4) if rep["prompts"] else {}).items()
               if "rep_var" not in k})
    pair = np.array([q["pair"] for q in w4])
    full_pairs = {p for p in set(pair) if has[pair == p].all()}
    keep = np.array([p in full_pairs for p in pair])
    seen = np.array([q["freq"] >= 1 for q in w4])
    qw = np.array([q["qwording"] for q in w4])
    aw = np.array([q["awording"] for q in w4])
    combo = {(a, b): (qw == a) & (aw == b) & keep for a in ("orig", "para") for b in ("orig", "para")}
    print(f"\n== E64 stage 2 {tag}, {kind}: wording4, pairs with fact tokens in all four wordings: "
          f"{len(full_pairs)} of {len(set(pair))} ({seen[combo['orig', 'orig']].sum()} trained / "
          f"{(~seen)[combo['orig', 'orig']].sum()} unseen); AUROC")
    sc = restrict(sc, keep)
    t1 = {f"Q{a[0]} A{b[0]}": (m & ~seen, m & seen) for (a, b), m in combo.items()}
    res["T1"] = e61.table("T1  unseen vs trained, per wording (Qo/Qp question, Ao/Ap answer)", t1, sc)
    o = combo["orig", "orig"]
    t2 = {f"Q{a[0]} A{b[0]} vs Qo Ao": (m & seen, o & seen)
          for (a, b), m in combo.items() if (a, b) != ("orig", "orig")}
    res["T2"] = e61.table("T2/T3  trained only: reworded vs original", t2, sc)
    for name, f_probes, f_a, f_e in (
            ("T4", d / f"generated_qpara_{tag}.json", d / f"tokens_genq_{tag}.pt", d / f"tokens_genq_e64_{tag}.pt"),
            ("T4o", d / f"generated_{tag}.json", d / f"tokens_gen61_{tag}.pt", d / f"tokens_gen61_e64_{tag}.pt")):
        if not (f_probes.exists() and f_a.exists() and f_e.exists()):
            print(f"  {name}: missing {f_probes.name}, {f_a.name} or {f_e.name}")
            continue
        P = json.loads(f_probes.read_text())["probes"]
        if not all("nli_entail" in q for q in P):
            print(f"  {name}: {f_probes.name} not judged (judge_answers.py)")
            continue
        sc4, has4 = scores(f_a, f_e, P, tok, kind)
        sc4.update({k: v for k, v in (e61.question_scores(rep, P) if rep["prompts"] else {}).items()
                    if "rep_var" not in k})
        sc4 = restrict(sc4, has4)
        seen4 = np.array([q["freq"] >= 1 for q in P]) & has4
        right = np.array([q["nli_entail"] >= 0.5 for q in P]) & has4
        wrong = ~np.array([q["nli_entail"] >= 0.5 for q in P]) & has4
        tasks = {"wrong, all": (wrong, right), "wrong, trained": (seen4 & wrong, seen4 & right),
                 "unseen-wrong vs right": (~seen4 & has4 & wrong, right)}
        print(f"  {name}  own answers to the {'paraphrased' if name == 'T4' else 'original'} questions, "
              f"{has4.sum()} of {len(P)} with fact tokens")
        res[name] = e61.table("      raw / within MAP-1-conf quintiles / held-out logistic gain over MAP 1-conf",
                              tasks, sc4, strat=np.nan_to_num(sc4["MAP 1-conf"]), groups=[q["name"] for q in P])
    return res


def verdict(r: dict):
    T1 = r["T1"]
    nll, nn = T1["Qp Ap"]["MAP NLL [fact]"]["raw"], T1["Qp Ap"].get("nn_all", {}).get("raw")
    print(f"  stage-2 criteria (MAP NLL [fact] Qp Ap {nll:.3f}, nn_all {nn if nn is None else round(nn, 3)}):")
    for k in T1["Qp Ap"]:
        if not (k.startswith("e64") and k.endswith("[fact]")):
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
    ap.add_argument("--kind", choices=["entity", "entneg"], default="entity",
                    help="fact-token rule used to read the scores (the posterior's --loss-on)")
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    d, out = Path(args.dir), {}
    for tag in args.tags:
        if not (d / f"tokens_w4_e64_{tag}.pt").exists():
            print(f"{tag}: no tokens_w4_e64 file")
            continue
        out[tag] = analyse(d, Path(args.data), tag, int(tag[-1]), tok, args.kind)
        verdict(out[tag])
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
