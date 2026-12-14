"""Recompute the report's within-entropy AUROC tables from stored per-probe scores.

TOFU (tab:tofu), biographies (tab:bio) and the TOFU wrong task, under pair
weighting (default) or the old size weighting (--weight size), as means over
the 3 replications. The paraphrase table comes from analyze_phrasings.py.

  uv run python scripts/report_tables_within.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import within_auroc as wa

R = Path("hpc_results")
F = R / "r4951" / "figures"
POST = "token/projected_measured MI"
ENS = "baseline/lora_ensemble MI"

TOFU = [  # name, membership-merged evals (E49 / E50), ensemble size
    ("SmolLM2-135M, 3 ep", [R / f"e49_tofuh{s}.json" for s in (1, 2, 3)], 48),
    ("SmolLM2-1.7B, 2 ep", [F / f"e49_tofuh1p7_{s}.json" for s in (1, 2, 3)], 16),
    ("Qwen2.5-0.5B, 2 ep", [F / f"e49_tofuh_qw25_eval{s}.json" for s in (1, 2, 3)], 16),
    ("Qwen3-0.6B, 2 ep", [F / f"e49_tofuh_qw3_eval{s}.json" for s in (1, 2, 3)], 16),
]
BIO = [
    ("SmolLM2-135M", [R / f"e49_bio{s}.json" for s in (1, 2, 3)]),
    ("SmolLM2-360M", [R / f"bio360_eval{s}.json" for s in (1, 2, 3)]),
    ("SmolLM2-1.7B", [R / f"bio1p7_eval{s}.json" for s in (1, 2, 3)]),
    ("Qwen2.5-0.5B", [F / f"bio_qw25_eval{s}.json" for s in (1, 2, 3)]),
    ("Qwen3-0.6B", [F / f"bio_qw3_eval{s}.json" for s in (1, 2, 3)]),
]


def load(p):
    if not p.exists():
        p = F / p.name if (F / p.name).exists() else R / p.name
    return json.loads(p.read_text())["report"]


def post_key(r):
    for k in (POST, "token/projected_alternating5_measured MI", "token/projected_alternating25_measured MI",
              "token/projected_alternating10_measured MI"):
        if k in r["probe_scores"]:
            return k
    raise KeyError([k for k in r["probe_scores"] if "projected" in k])


def known_author(r):
    """Held-out probes of authors with trained probes vs trained probes."""
    f = np.asarray(r["probe_freq"])
    names = np.asarray(r["probe_name"])
    known = np.isin(names, np.unique(names[f >= 1]))
    return (f == 0) & known, f >= 1


def within_mask(r, key, pos, neg, weight):
    keep = pos | neg
    sc = r["probe_scores"]
    return wa.stratified(pos[keep], np.asarray(sc[key])[keep], np.asarray(sc["MAP entropy"])[keep],
                         weight=weight)["value"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", default="pairs", choices=["pairs", "size"])
    ap.add_argument("--out", default="hpc_results/report_tables_within.json")
    args = ap.parse_args()
    w = args.weight
    out = {"weight": w, "tofu": {}, "bio": {}}
    print(f"weight = {w}\n\nTOFU (unseen; known author; wrong)")
    for name, paths, n_ens in TOFU:
        rs = [load(p) for p in paths]
        row = {}
        for lab, key in (("post", POST), ("ens", ENS), ("qNLL", "question NLL"), ("map", "MAP 1-conf")):
            row[f"unseen {lab}"] = float(np.mean([wa.within(r, key, "unseen", w) for r in rs]))
            row[f"wrong {lab}"] = float(np.mean([wa.within(r, key, "wrong", w) for r in rs]))
        for lab, key in (("post", POST), ("qNLL", "question NLL")):
            row[f"known {lab}"] = float(np.mean([within_mask(r, key, *known_author(r), w) for r in rs]))
        row["n_ens"] = n_ens
        out["tofu"][name] = row
        print(f"  {name:20s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "n_ens"))
    print("\nBiographies")
    for name, paths in BIO:
        rs = [load(p) for p in paths]
        row = {}
        for t in ("unseen", "wrong"):
            row[f"{t} post"] = float(np.mean([wa.within(r, post_key(r), t, w) for r in rs]))
            row[f"{t} ens8"] = float(np.mean([wa.within(r, ENS, t, w) for r in rs]))
            row[f"{t} 1-conf"] = float(np.mean([wa.within(r, "MAP 1-conf", t, w) for r in rs]))
        out["bio"][name] = row
        print(f"  {name:14s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
