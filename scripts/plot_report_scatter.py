"""Report figure: the MAP's predictive entropy against the posterior's MI, per probe.

One TOFU model and replication (Qwen2.5-0.5B, replication 3), unseen task, at
its undertrained epoch (2) and at 20 epochs. Each probe is a dot, coloured by
whether its fact was trained. The box gives the AUROC of each axis alone
(the posterior's MI, and the MAP's confidence 1 - max p as the free baseline).

  uv run python scripts/plot_report_scatter.py --dir hpc_results \\
      [--pgf docs/draft_results/Figures/fig_scatter.pgf --width 6.5]

--para: replication 1 (the one with E57's paraphrase dumps), and panel (a) adds
the trained facts with their answer in TOFU's paraphrased wording (same
question, same fact, answer reworded), scored by the same posterior; the box
adds the AUROC of unseen vs trained when both are in the paraphrased wording.
  uv run python scripts/plot_report_scatter.py --para --out docs/fig_scatter_para.pdf \\
      [--pgf docs/draft_results/Figures/fig_scatter_para.pgf --width 6.5]
--single: panel (a) only, sized for one column of the two-column report:
  uv run python scripts/plot_report_scatter.py --para --single --width 3.2 \\
      --out docs/fig_scatter_para_a.pdf --pgf docs/draft_results/Figures/fig_scatter_para_a.pgf
--with-free: --single's panel as (a), next to (b) the share of each answer type's
gradient the posterior leaves free (E60; plot_report_semantic.free_panel), full width:
  uv run python scripts/plot_report_scatter.py --para --single --with-free --width 6.69 \\
      --out docs/fig_wording.pdf --pgf docs/draft_results/Figures/fig_wording.pgf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import token_scoring as ts
import within_auroc as wa

UNSEEN, SEEN = "#7b3fbf", "#2a9d8f"  # validated pair (dataviz validate_palette.js, light), as fig_within
PARA = "#eb6834"  # third slot, validated with the pair above
KEY = "token/projected_measured MI"
PANELS = [("tofuh_qw25_eval3.json", "(a) undertrained (2 epochs)"),
          ("tofuh_qw25_3_ep20_eval.json", "(b) well fit (20 epochs)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_scatter.pdf")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--pgf", default=None)
    ap.add_argument("--para", action="store_true", help="replication 1 with E57's paraphrased answers in (a)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--single", action="store_true", help="panel (a) only, one-column size")
    ap.add_argument("--with-free", action="store_true", help="with --single: add the E60 free-share panel (b)")
    args = ap.parse_args()
    d = Path(args.dir)
    panels = PANELS if not args.para else [("tofuh_qw25_eval1.json", PANELS[0][1]),
                                           ("tofuh_qw25_1_ep20_eval.json", PANELS[1][1])]
    plt.rcParams.update({"font.size": 8})
    if args.pgf:
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    if args.single and args.with_free:
        panels = [(panels[0][0], "(a) Qwen2.5-0.5B, undertrained: MI per question")]
        W, H = args.width, 2.9
        fig = plt.figure(figsize=(W, H))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.05], wspace=0.3)
        axes = [fig.add_subplot(gs[0])]
        fig.subplots_adjust(left=0.55 / W, right=1 - 0.05 / W, top=1 - 0.25 / H, bottom=0.62 / H)
    elif args.single:
        panels = [(panels[0][0], "Qwen2.5-0.5B, undertrained (2 epochs)" if args.para else "undertrained (2 epochs)")]
        W, H = args.width, 2.75  # legend inside the axes (upper left is empty), no room below
        fig, ax0 = plt.subplots(figsize=(W, H))
        axes = [ax0]
        fig.subplots_adjust(left=0.62 / W, right=1 - 0.1 / W, top=1 - 0.25 / H, bottom=0.5 / H)
    else:
        W, H = args.width, 2.9
        fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
        fig.subplots_adjust(left=0.75 / W, right=1 - 0.12 / W, top=1 - 0.3 / H, bottom=0.8 / H, wspace=0.06)
    rng = np.random.default_rng(0)
    for j, (ax, (fname, title)) in enumerate(zip(axes, panels)):
        r = json.loads((d / fname).read_text())["report"]
        pos, neg = wa.task_mask(r, "unseen")
        keep = pos | neg
        y = pos[keep]
        sc = r["probe_scores"]
        h = np.asarray(sc["MAP entropy"])[keep]
        s = np.asarray(sc[KEY])[keep]
        for cls, c, lab in ((~y, SEEN, "seen (trained) fact"), (y, UNSEEN, "unseen (never trained) fact")):
            idx = rng.permutation(np.flatnonzero(cls))
            ax.scatter(h[idx], s[idx], s=4, color=c, alpha=0.45, lw=0, label=lab, rasterized=not args.pgf)
        a_mi = wa.raw(r, KEY)
        a_conf = wa.raw(r, "MAP 1-conf")
        box = f"AUROC, posterior MI: {a_mi:.2f}\nAUROC, MAP 1-conf: {a_conf:.2f}"
        if args.para and j == 0:
            probes = json.loads((Path(args.data) / "tofuh1" / "paraphrase.json").read_text())["probes"]
            t = torch.load(d / "tokens_para_tofuh_qw25_eval1.pt", weights_only=False)
            ps = ts.probe_scores(t)
            assert (np.array([q["freq"] for q in probes]) == t["freq"].numpy()).all()
            para = np.array([q["wording"] == "para" for q in probes])
            seen_p = np.array([q["freq"] >= 1 for q in probes])
            tp, up = para & seen_p, para & ~seen_p
            ax.scatter(ps["MAP entropy"][tp], ps["posterior MI"][tp], s=7, color=PARA, alpha=0.8, lw=0,
                       label="seen fact, answer paraphrased", rasterized=not args.pgf, zorder=3)
            a_mi_p = ts.auroc(ps["posterior MI"][up], ps["posterior MI"][tp])
            a_conf_p = ts.auroc(ps["MAP 1-conf"][up], ps["MAP 1-conf"][tp])
            box = (f"AUROC, trained wording / paraphrased\nposterior MI: {a_mi:.2f} / {a_mi_p:.2f}\n"
                   f"MAP 1-conf: {a_conf:.2f} / {a_conf_p:.2f}")
            print("paraphrased: n trained", int(tp.sum()), "unseen", int(up.sum()),
                  "AUROC MI", round(a_mi_p, 3), "1-conf", round(a_conf_p, 3))
        bx, by, bha, bva = (0.03, 0.97, "left", "top") if args.with_free else (0.97, 0.04, "right", "bottom")
        ax.text(bx, by, box,
                transform=ax.transAxes, ha=bha, va=bva, fontsize=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", lw=0.6))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*((1.5e-2, 6) if args.single else (1.5e-3, 5)))
        ax.set_ylim(*((1e-6, 1.5e-2) if args.with_free else (1e-6, 4e-2) if args.single else (2e-7, 2e-2)))
        ax.set_title(title, fontsize=8 if args.with_free else 8.5, loc="left" if args.with_free else "center")
        ax.grid(alpha=0.2, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        print(title, "AUROC MI", round(a_mi, 3), "1-conf", round(a_conf, 3), "n", int(y.sum()), int((~y).sum()))
    axes[0].set_ylabel("posterior MI (log scale)")
    hs, ls = axes[0].get_legend_handles_labels()
    if args.with_free:
        import plot_report_semantic as prs
        axes[0].set_xlabel("entropy of the fine-tuned model, nats (log)")
        leg = axes[0].legend(hs, ["trained", "unseen", "trained, answer paraphrased"],
                             loc="lower right", fontsize=6.5, markerscale=3, frameon=False, handletextpad=0.2)
        data = {m: prs.load_pairs(Path(args.dir), tag) for m, _, tag, _ in prs.MODELS}
        prs.free_panel(fig.add_subplot(gs[1]), data,
                       labels=["trained", "reworded", "wrong\nfact", "unseen"], free=prs.FREE_ALL,
                       title="(b) SmolLM2: what the posterior leaves free", fs=6.5)
    elif args.single:
        axes[0].set_xlabel("entropy of the fine-tuned model, nats (log)")
        leg = axes[0].legend(hs, ["trained", "unseen", "trained, answer paraphrased"][:len(hs)], loc="upper left", fontsize=6.5, markerscale=2.5, frameon=False,
                             handletextpad=0.2, borderaxespad=0.3)
    else:
        fig.text(0.5 + 0.32 / W, 0.32 / H, "predictive entropy of the fine-tuned model, nats (log scale)",
                 ha="center", va="bottom")
        leg = fig.legend(hs, ls, loc="lower center", ncol=len(hs), fontsize=7, markerscale=3, frameon=False,
                         bbox_to_anchor=(0.5 + 0.32 / W, 0.0))
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200)
    if args.pgf:
        Path(args.pgf).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.pgf, backend="pgf")
        pg = Path(args.pgf)  # log-axis tick labels use \mathdefault
        pg.write_text("\\providecommand{\\mathdefault}[1]{#1}%\n" + pg.read_text())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
