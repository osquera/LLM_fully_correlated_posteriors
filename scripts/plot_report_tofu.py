"""Report figure: undertrained TOFU (SmolLM2-135M).

(a) Unseen-probe AUROC against compute in fine-tunes: LoRA ensembles of
    2-48 members (E44, E45) vs the posterior at equal cost (~60 fine-tunes, E45).
(b) The same AUROC against training length (corpus 1, E45 epoch sweep).

  uv run python scripts/plot_report_tofu.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

POST = "token/projected_measured MI"
POST_E44 = "token/projected_alternating5_measured MI"
ENS = "baseline/lora_ensemble MI"
POST_COST = 60  # posterior wall time / one 3-epoch fine-tune, E45 (3673-3961 s / 61-63 s)
C = {"post": "#2a78d6", "ens": "#6250d6", "map": "#8a8a8a"}


def load(p: Path) -> dict:
    return json.loads(p.read_text())["report"]


def within(rep, name, task="unseen"):
    return rep["tasks"][task][name]["within_entropy"]


def sub_mean(rep, k, task="unseen"):
    return rep["subsets"]["baseline/lora_ensemble"][str(k)][task]["within_entropy"]["mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_tofu.pdf")
    args = ap.parse_args()
    d = Path(args.dir)

    # (a) ensemble size curve, per corpus and mean
    sizes = [2, 4, 8, 16, 32, 48]
    ens, post = [], []
    for s in (1, 2, 3):
        e44, e45 = load(d / f"tofuh_eval{s}.json"), load(d / f"tofuh_n48_eval{s}.json")
        ens.append([sub_mean(e44, 2), sub_mean(e44, 4), sub_mean(e45, 8),
                    sub_mean(e45, 16), sub_mean(e45, 32), within(e45, ENS)])
        post.append(within(e45, POST))
    ens = np.array(ens)

    # (b) epoch sweep, corpus 1
    epochs = [3, 5, 8, 12, 20]
    reps = [load(d / "tofuh_n48_eval1.json")] + [load(d / f"tofuh_ep{e}_eval.json") for e in epochs[1:]]
    ens8 = [within(reps[0], "baseline/lora_ensemble[8:0] MI")] + [within(r, ENS) for r in reps[1:]]
    pe = [within(r, POST) for r in reps]
    mc = [within(r, "MAP 1-conf") for r in reps]

    plt.rcParams.update({"font.size": 9})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for row in ens:
        a.plot(sizes, row, color=C["ens"], lw=0.8, alpha=0.35)
    a.plot(sizes, ens.mean(0), "o-", color=C["ens"], lw=2, ms=4, label="LoRA ensemble")
    a.errorbar([POST_COST], [np.mean(post)], yerr=[[np.mean(post) - min(post)], [max(post) - np.mean(post)]],
               fmt="*", color=C["post"], ms=11, capsize=3, label="posterior (equal cost)")
    a.set_xscale("log", base=2)
    a.set_xticks(sizes)
    a.set_xticklabels([str(k) for k in sizes])
    a.annotate("60", (POST_COST, np.mean(post)), xytext=(-14, -3), textcoords="offset points", fontsize=8,
               color=C["post"])
    a.set_xlabel("compute (LoRA fine-tunes)")
    a.set_ylabel("unseen AUROC (within entropy)")
    a.set_title("(a) 3 epochs: ensemble saturates", fontsize=9)
    a.set_ylim(0.6, 1.0)
    a.legend(frameon=False, loc="lower right")

    b.plot(epochs, pe, "o-", color=C["post"], lw=2, ms=4, label="posterior")
    b.plot(epochs, ens8, "o-", color=C["ens"], lw=2, ms=4, label="ensemble (8)")
    b.plot(epochs, mc, "o--", color=C["map"], lw=1.2, ms=3, label="MAP 1-conf")
    b.axvspan(2.6, 3.6, color="#000000", alpha=0.06, lw=0)
    b.text(3.05, 0.62, "panel (a)", ha="center", fontsize=7, color="#555555")
    b.set_xscale("log")
    b.xaxis.set_minor_locator(plt.NullLocator())
    b.set_xticks(epochs)
    b.set_xticklabels([str(e) for e in epochs])
    b.set_xlabel("training epochs")
    b.set_title("(b) the ensemble catches up as the fit improves", fontsize=9)
    b.set_ylim(0.6, 1.0)
    b.legend(frameon=False, loc="lower right")

    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("ens mean", ens.mean(0).round(3), "post", np.round(post, 3), np.mean(post).round(3))
    print("epochs post", np.round(pe, 3), "ens8", np.round(ens8, 3), "1-conf", np.round(mc, 3))


if __name__ == "__main__":
    main()
