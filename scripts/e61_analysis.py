"""E61 analysis: a posterior constrained at the semantic layer.

Variants (samples-file labels, evaluation keys <label>/projected_measured):
  A      token  all-layer adapter, answer-token losses (the E57 posterior)
  B      e61B   band adapter only, answer-token losses (placement alone)
  C      e61C   band adapter, hidden state at the last question token of every
                training question (meaning)
  C-fit  e61Cfit as C, only the training questions the MAP answers correctly

Scores per probe: MAP 1-conf and NLL (teacher-forced answer), each variant's
token MI on the answer and its question-only rep_var (rep_scores.py), and the
MAP-only nearest-neighbour baselines nn_all / nn_fit.

Tasks:
  T1  unseen vs trained, in each of the four question x answer wordings
      (wording4.json); and unseen vs trained-and-known (NLI on the MAP's own
      answer to the original question)
  T2  trained only: reworded vs original (reported, no criterion: any
      posterior pins the exact training question, so the reworded one is
      separable by construction; T1 is the invariance test)
  T3  T1 and T2 per wording combination (question side vs answer side)
  T4  the MAP's own answers to the *paraphrased* questions (generated afresh,
      judged by NLI, so independent of C-fit's constraint set): wrong vs right,
      all / trained only / unseen-wrong vs right; raw, within quintiles of MAP
      1-conf, and the held-out gain of adding the score to MAP 1-conf in a
      logistic regression (2 folds split by author)
  T4o the same on the original questions (for C-fit and nn_fit circular on
      trained probes: their constraint set is this label)

Pre-registered criteria (EXPERIMENTS.md E61), per model (135M, 360M rep 1):
  success  C-fit rep_var or token MI: T4 within MAP-1-conf quintiles >= 0.60,
           and C: T1 (question and answer reworded) >= 0.80, and both beat the
           nearest-neighbour baseline (nn_fit for T4, nn_all for T1) by >= 0.03
  partial  T1 / T4 met but not the baseline margin (the signal is in the
           representations; the posterior adds nothing to them)
  failure  C's T1 stays below 0.70

  uv run python scripts/e61_analysis.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from analyze_posterior import fit_logistic
from token_scoring import auroc, pool, within_bins

VARIANTS = {"A": "token/projected_measured", "B": "e61B/projected_measured",
            "C": "e61C/projected_measured", "C-fit": "e61Cfit/projected_measured"}
TAGS = {"tofuh_n48_eval1": ("SmolLM2-135M", 1), "tofuh360_eval1": ("SmolLM2-360M", 1)}


def token_scores(path: Path, probes: list[dict]) -> dict[str, np.ndarray]:
    t = torch.load(path, weights_only=False)
    freq = np.array([q["freq"] for q in probes])
    assert len(freq) == len(t["freq"]) and (freq == t["freq"].numpy()).all(), f"{path}: probe file mismatch"
    probe, n = t["probe"].numpy(), len(freq)
    keep = np.ones(len(probe), dtype=bool)
    out = {"MAP 1-conf": pool(1 - t["map_conf"].numpy(), probe, keep, n),
           "MAP NLL": pool(t["map_nll"].numpy(), probe, keep, n)}
    for v, key in VARIANTS.items():
        if key in t["mi"]:
            out[f"{v} token MI"] = pool(t["mi"][key].float().numpy(), probe, keep, n)
    return out


def question_scores(rep: dict, probes: list[dict]) -> dict[str, np.ndarray]:
    idx = {p: i for i, p in enumerate(rep["prompts"])}
    rows = np.array([idx[q["prompt"]] for q in probes])
    out = {}
    for v, key in VARIANTS.items():
        k = f"{key}:rep_var"
        if k in rep["scores"]:
            out[f"{v} rep_var"] = np.array(rep["scores"][k])[rows]
    for k in ("nn_all", "nn_fit"):
        if k in rep["scores"]:
            out[k] = np.array(rep["scores"][k])[rows]
    return out


def cv_gain(score, base, pos, neg, groups):
    """Held-out AUROC of MAP 1-conf alone and with log(score), 2 folds by author."""
    m = pos | neg
    y = torch.tensor(pos[m], dtype=torch.float64)
    b = torch.tensor(base[m], dtype=torch.float64)[:, None]
    s = torch.tensor(np.log(np.clip(score[m], 1e-12, None)), dtype=torch.float64)[:, None]
    fold = np.array([zlib.crc32(g.encode()) % 2 for g in groups])[m].astype(bool)
    res = {}
    for name, X in (("base", b), ("+score", torch.cat([b, s], 1))):
        aucs = []
        for f in (False, True):
            tr, te = torch.tensor(fold != f), torch.tensor(fold == f)
            logit = fit_logistic(X[tr], y[tr])(X[te]).numpy()
            yy = y[te].numpy().astype(bool)
            aucs.append(auroc(logit[yy], logit[~yy]))
        res[name] = float(np.mean(aucs))
    return res["+score"] - res["base"]


def table(title, tasks, sc, strat=None, groups=None):
    print(f"  {title}")
    names = list(tasks)
    print(f"    {'':22s}" + "".join(f"{n[:22]:>24s}" for n in names))
    print(f"    {'(pos / neg)':22s}" + "".join(f"{f'{p.sum()} / {q.sum()}':>24s}" for p, q in tasks.values()))
    out = {}
    for k, v in sc.items():
        cells = []
        for n, (p, q) in tasks.items():
            ok = ~np.isnan(v)
            p, q = p & ok, q & ok
            if not (p.sum() and q.sum()):
                cells.append(f"{'-':>24s}")
                continue
            r = {"raw": auroc(v[p], v[q])}
            cell = f"{r['raw']:.3f}"
            if strat is not None and not k.startswith("MAP 1-conf"):
                r["within"] = within_bins(v, p, q, strat)
                r["gain"] = cv_gain(v, strat, p, q, groups)
                cell += f" / {r['within']:.3f} / {r['gain']:+.3f}"
            out.setdefault(n, {})[k] = r
            cells.append(f"{cell:>24s}")
        print(f"    {k:22s}" + "".join(cells))
    return out


def analyse(d: Path, data: Path, tag: str, label: str, s: int) -> dict:
    res = {}
    rep = json.loads((d / f"e61_rep_{tag}.json").read_text())
    gen = d / f"generated_{tag}.json"
    known = None
    if gen.exists():
        g = json.loads(gen.read_text())["probes"]
        if all("nli_entail" in q for q in g):
            known = {q["prompt"]: q["nli_entail"] >= 0.5 for q in g}

    w4 = json.loads((data / f"tofuh{s}/wording4.json").read_text())["probes"]
    sc = {**token_scores(d / f"tokens_w4_{tag}.pt", w4), **question_scores(rep, w4)}
    seen = np.array([q["freq"] >= 1 for q in w4])
    qw = np.array([q["qwording"] for q in w4])
    aw = np.array([q["awording"] for q in w4])
    combo = {(a, b): (qw == a) & (aw == b) for a in ("orig", "para") for b in ("orig", "para")}
    print(f"\n== E61 {label}, replication {s}: wording4 ({seen[combo['orig', 'orig']].sum()} trained / "
          f"{(~seen)[combo['orig', 'orig']].sum()} unseen pairs); AUROC")
    t1 = {f"Q{a[0]} A{b[0]}": (m & ~seen, m & seen) for (a, b), m in combo.items()}
    if known is not None:
        kn = {q["prompt"]: known.get(q["prompt"]) for q in w4 if q["qwording"] == "orig"}
        pair_known = {q["pair"]: kn[q["prompt"]] for q in w4 if q["qwording"] == "orig"}
        k = np.array([bool(pair_known[q["pair"]]) for q in w4]) & seen
        m = combo["para", "para"]
        t1["Qp Ap, vs known"] = (m & ~seen, m & k)
    res["T1"] = table("T1  unseen vs trained, per wording (Qo/Qp question, Ao/Ap answer)", t1, sc)
    o = combo["orig", "orig"]
    t2 = {f"Q{a[0]} A{b[0]} vs Qo Ao": (m & seen, o & seen) for (a, b), m in combo.items() if (a, b) != ("orig", "orig")}
    res["T2"] = table("T2/T3  trained only: reworded vs original", t2, sc)

    for kind, f_probes, f_tok in (("T4", d / f"generated_qpara_{tag}.json", d / f"tokens_genq_{tag}.pt"),
                                  ("T4o", d / f"generated_{tag}.json", d / f"tokens_gen61_{tag}.pt")):
        if not (f_probes.exists() and f_tok.exists()):
            print(f"  {kind}: missing {f_probes.name} or {f_tok.name}")
            continue
        P = json.loads(f_probes.read_text())["probes"]
        if not all("nli_entail" in q for q in P):
            print(f"  {kind}: {f_probes.name} not judged (judge_answers.py)")
            continue
        sc4 = {**token_scores(f_tok, P), **question_scores(rep, P)}
        seen4 = np.array([q["freq"] >= 1 for q in P])
        right = np.array([q["nli_entail"] >= 0.5 for q in P])
        groups = [q["name"] for q in P]
        tasks = {"wrong, all": (~right, right), "wrong, trained": (seen4 & ~right, seen4 & right),
                 "unseen-wrong vs right": (~seen4 & ~right, right)}
        what = ("own answers to the paraphrased questions" if kind == "T4"
                else "own answers to the original questions (C-fit / nn_fit circular on trained)")
        print(f"  {kind}  {what}: MAP right on trained {right[seen4].mean():.3f}, unseen {right[~seen4].mean():.3f}")
        res[kind] = table("      raw / within MAP-1-conf quintiles / held-out logistic gain over MAP 1-conf",
                          tasks, sc4, strat=sc4["MAP 1-conf"], groups=groups)
    return res


def verdict(r: dict):
    def get(task, sub, key, field="raw"):
        return (r.get(task, {}).get(sub, {}).get(key) or {}).get(field)

    t1c = max([x for x in (get("T1", "Qp Ap", "C rep_var"), get("T1", "Qp Ap", "C token MI")) if x is not None], default=None)
    t1nn = get("T1", "Qp Ap", "nn_all")
    t4 = max([x for x in (get("T4", "wrong, all", "C-fit rep_var", "within"),
                          get("T4", "wrong, all", "C-fit token MI", "within")) if x is not None], default=None)
    t4nn = get("T4", "wrong, all", "nn_fit", "within")
    print(f"  criteria: C T1 (Qp Ap) {t1c} vs nn_all {t1nn}; C-fit T4 within {t4} vs nn_fit {t4nn}")
    if t1c is None or t4 is None:
        print("  verdict: incomplete")
    elif t1c < 0.70:
        print("  verdict: FAILURE (C does not carry certainty to reworded questions)")
    elif t1c >= 0.80 and t4 >= 0.60 and t1c >= (t1nn or 0) + 0.03 and t4 >= (t4nn or 0) + 0.03:
        print("  verdict: SUCCESS")
    elif t1c >= 0.80 and t4 >= 0.60:
        print("  verdict: PARTIAL (met, but not beyond the nearest-neighbour baseline)")
    else:
        print("  verdict: not met")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--tags", nargs="*", default=list(TAGS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d, out = Path(args.dir), {}
    for tag in args.tags:
        if not (d / f"e61_rep_{tag}.json").exists():
            print(f"{tag}: no e61_rep file")
            continue
        label, s = TAGS.get(tag, (tag, int(tag[-1])))
        out[tag] = analyse(d, Path(args.data), tag, label, s)
        verdict(out[tag])
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
