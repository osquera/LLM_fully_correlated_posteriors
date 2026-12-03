"""Report figure: undertrained TOFU (SmolLM2-135M).

(a) Unseen-probe AUROC against compute in fine-tunes: LoRA ensembles of
    2-48 members (E44, E45), the full posterior (~60 fine-tunes, E45) and the
    posterior on a budget (fixed sketch K = 8-64, E52; dedupe-only reference).
(b) The same AUROC against training length (E45 epoch sweep on corpus 1,
    E54 on corpora 2-3; thin lines per corpus once all three exist).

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
C = {"post": "#257de0", "ens": "#f47230", "map": "#8a8a8a"}


def load(p: Path) -> dict:
    return json.loads(p.read_text())["report"]


def within(rep, name, task="unseen"):
    return rep["tasks"][task][name]["within_entropy"]


def sub_mean(rep, k, task="unseen"):
    return rep["subsets"]["baseline/lora_ensemble"][str(k)][task]["within_entropy"]["mean"]


FT_SECONDS = {1: 61, 2: 62, 3: 62}  # E52 timing fine-tunes (H100); E53 reused them


def budget(d: Path, tag: str, s: int):
    info = json.loads((d / f"posterior_budget_{tag}_{s}.json").read_text())["info"]["timings"]
    cost = (info["precompute"] + info.get("sweeps", 0) + info["measure_alpha"]) / FT_SECONDS[s]
    return cost, within(load(d / f"budget_{tag}_{s}.json"), POST)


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
    ks = [8, 16, 32, 64, 128, 256, 384]
    bud = np.array([[budget(d, f"k{k}", s) for k in ks] for s in (1, 2, 3)])  # (corpus, K, [cost, auroc])
    bc, ba = bud[..., 0].mean(0), bud[..., 1].mean(0)
    ref_c, ref_a = budget(d, "ref", 1)
    mc0 = [within(load(d / f"tofuh_n48_eval{s}.json"), "MAP 1-conf") for s in (1, 2, 3)]

    # (b) epoch sweep: corpus 1 (E45), corpora 2-3 (E54) where present
    epochs = [3, 5, 8, 12, 20]
    ep_file = lambda s, e: d / (f"tofuh_ep{e}_eval.json" if s == 1 else f"tofuh{s}_ep{e}_eval.json")  # noqa: E731
    sweep = {}  # corpus -> (post, ens8, 1-conf) per epoch
    for s in (1, 2, 3):
        if not all(ep_file(s, e).exists() for e in epochs[1:]):
            continue
        reps = [load(d / f"tofuh_n48_eval{s}.json")] + [load(ep_file(s, e)) for e in epochs[1:]]
        sweep[s] = np.array([[within(reps[0], "baseline/lora_ensemble[8:0] MI")] + [within(r, ENS) for r in reps[1:]],
                             [within(r, POST) for r in reps],
                             [within(r, "MAP 1-conf") for r in reps]])
    sw = np.array(list(sweep.values()))  # (corpus, [ens8, post, 1-conf], epoch)
    ens8, pe, mc = sw.mean(0)

    plt.rcParams.update({"font.size": 9})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for row in ens:
        a.plot(sizes, row, color=C["ens"], lw=0.8, alpha=0.35)
    a.plot(sizes, ens.mean(0), "o-", color=C["ens"], lw=2, ms=4, label="LoRA ensemble")
    a.plot(bc, ba, "s-", color=C["post"], lw=1.5, ms=3.5, mfc="white", label="posterior, budget sketch")
    for k, x, y in zip(ks, bc, ba):
        a.annotate(f"K={k}", (x, y), xytext=(-4, 6), textcoords="offset points", fontsize=6.5, color=C["post"],
                   ha="right" if k == 8 else "center")
    a.plot([1], [np.mean(mc0)], "o", color=C["map"], ms=4, label="MAP 1-conf (one fine-tune)")
    a.plot([ref_c], [ref_a], "D", color=C["post"], ms=5, mfc="white")
    a.annotate("dedupe", (ref_c, ref_a), xytext=(0, -11), textcoords="offset points", fontsize=6.5,
               color=C["post"], ha="center")
    a.errorbar([POST_COST], [np.mean(post)], yerr=[[np.mean(post) - min(post)], [max(post) - np.mean(post)]],
               fmt="*", color=C["post"], ms=11, capsize=3, label="posterior, full")
    a.set_xscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32, 48]
    a.set_xticks(ticks)
    a.set_xticklabels([str(k) for k in ticks])
    a.xaxis.set_minor_locator(plt.NullLocator())
    a.set_xlim(0.6, 80)
    a.annotate("60", (POST_COST, np.mean(post)), xytext=(-14, -3), textcoords="offset points", fontsize=8,
               color=C["post"])
    a.set_xlabel("compute (LoRA fine-tunes)")
    a.set_ylabel("unseen AUROC (within entropy)")
    a.set_title("(a) 3 epochs: AUROC vs compute", fontsize=9)
    a.set_ylim(0.6, 1.0)
    a.legend(frameon=False, loc="lower right", fontsize=7)

    if len(sw) > 1:
        for row in sw:
            b.plot(epochs, row[1], color=C["post"], lw=0.8, alpha=0.35)
            b.plot(epochs, row[0], color=C["ens"], lw=0.8, alpha=0.35)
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
    print("budget cost", bc.round(2), "auroc", ba.round(3), "ref", round(ref_c, 1), round(ref_a, 3))
    print("ens mean", ens.mean(0).round(3), "post", np.round(post, 3), np.mean(post).round(3))
    print("epoch-sweep corpora", list(sweep))
    print("epochs post", np.round(pe, 3), "ens8", np.round(ens8, 3), "1-conf", np.round(mc, 3))


if __name__ == "__main__":
    main()
