"""Report Figure 1 at five models (TOFU, 3 replications; E44-E55).

Top row, one panel per model: unseen AUROC against training
length (posterior, 8-member ensemble, MAP 1-conf), the undertrained epoch E0
shaded. Bottom row: at E0, AUROC against compute in fine-tunes (ensembles of
2-16 or 2-48 members, the posterior on a budget sketch, the full posterior).
Lines are means over the replications present, bands their min-max. Files
that do not exist yet (E55 still running) are skipped, so the figure fills
in as results arrive.

  uv run python scripts/plot_report_tofu_sizes.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import within_auroc as wa

POST = "token/projected_measured MI"
ENS = "baseline/lora_ensemble MI"
C = {"post": "#257de0", "ens": "#f47230", "map": "#8a8a8a"}
EPOCHS = [1, 2, 3, 5, 8, 12, 20]
REPS = (1, 2, 3)
QWEN_EPOCHS = [1, 2, 3, 5, 8, 20]  # 12 epochs cut for the Qwen models (queue time, 2026-12-11)


def ep135(s, e):
    return f"tofuh_ep{e}_eval.json" if s == 1 and e >= 5 else f"tofuh{s}_ep{e}_eval.json"


# name, E0, E0 eval, epoch eval, budget tag, posterior info at E0, budget K,
# ensemble sizes at E0, fine-tune seconds at E0 (cost unit; None = from logs)
MODELS = [
    dict(name="SmolLM2-135M", e0=3, e0eval="tofuh_n48_eval{s}.json", ep=ep135,
         budget="budget_k{K}_{s}", info=None, cost=60, Ks=[8, 16, 32, 64, 128, 256, 384],
         sizes=[2, 4, 8, 16, 32, 48], ft={1: 61, 2: 62, 3: 62}),
    dict(name="SmolLM2-360M", e0=3, e0eval="tofuh360_eval{s}.json", ep="tofuh360_{s}_ep{e}_eval.json",
         budget="budget_tofuh360_{s}_k{K}", info="posterior_tofuh360_eval{s}.json", cost=None,
         Ks=[16, 64, 128, 256, 512], sizes=[2, 4, 8, 16], ft=None),
    dict(name="Qwen2.5-0.5B", e0=2, e0eval="tofuh_qw25_eval{s}.json", ep="tofuh_qw25_{s}_ep{e}_eval.json",
         budget="budget_tofuh_qw25_{s}_k{K}", info="posterior_tofuh_qw25_{s}.json", cost=None, epochs=QWEN_EPOCHS,
         Ks=[16, 64, 128, 256, 512], sizes=[2, 4, 8, 16], ft=67),
    dict(name="Qwen3-0.6B", e0=2, e0eval="tofuh_qw3_eval{s}.json", ep="tofuh_qw3_{s}_ep{e}_eval.json",
         budget="budget_tofuh_qw3_{s}_k{K}", info="posterior_tofuh_qw3_{s}.json", cost=None, epochs=QWEN_EPOCHS,
         Ks=[16, 64, 128, 256, 512], sizes=[2, 4, 8, 16], ft=None),
    dict(name="SmolLM2-1.7B", e0=2, e0eval="tofuh1p7_eval{s}.json", ep="tofuh1p7_{s}_ep{e}_eval.json",
         budget="budget_tofuh1p7_{s}_k{K}", info="posterior_tofuh1p7_{s}.json", cost=None,
         Ks=[16, 64, 128, 256, 512], sizes=[2, 4, 8, 16], ft=196),
]


def rep(path: Path):
    return json.loads(path.read_text())["report"] if path.exists() else None


TASK = "unseen"  # set by --task
MIN_POS = 30  # fewer positives (the wrong task once the model is fit): the AUROC is noise, skip


WEIGHT = "pairs"  # within-entropy bins weighted by (positive, negative) pairs; see within_auroc.py
BINS = 1  # entropy bins: 1 = plain AUROC (the report's metric since 2026-12-14); 5 = within-entropy
FULL_B = False  # --full-b: the full posterior (star) in row (b) too


def within(r, name, task=None):
    return wa.within(r, name, task or TASK, WEIGHT, BINS)


def sub(r, k):
    return wa.subset_mean(r, k, TASK, weight=WEIGHT, n_bins=BINS)


def fname(pattern, **kw):
    return pattern(**kw) if callable(pattern) else pattern.format(**kw)


FT135_20 = {1: 410, 2: 411, 3: 413}  # 135M 20-epoch fine-tune seconds (E45 / E54 logs, H100)
WELL = 20  # epochs of the well-fit row (c)


def ft_seconds_at(m, s, e, logs: Path):
    """Median fine-tune seconds of the E55 element for this model / replication / epoch count."""
    if m["name"] == "SmolLM2-135M":
        return FT135_20[s] if e == 20 else None
    header = f"=== {m['hf']}, replication {s}, {e} epochs,"
    for log in sorted(logs.glob("*_sizes.out")):
        t = log.read_text(errors="ignore")
        if header in t:
            got = [float(x) for x in re.findall(r"trained in (\d+)s", t)]
            if got:
                return float(np.median(got))
    return None


def ft_seconds(m, s, logs: Path):
    """Fine-tune seconds at E0: fixed, or the E55 budget element's timing run."""
    if isinstance(m["ft"], dict):
        return m["ft"][s]
    if m["ft"]:
        return m["ft"]
    # E55 budget element of this model / replication (its timing run is the last
    # fine-tune); else the E0 element, whose fine-tunes are all at E0 epochs
    for header in (f"=== {m['hf']}, replication {s}, budget", f"=== {m['hf']}, replication {s}, {m['e0']} epochs,"):
        for log in sorted(logs.glob("*_sizes.out")):
            t = log.read_text(errors="ignore")
            if header in t:
                got = [float(x) for x in re.findall(r"trained in (\d+)s", t)]
                if got:
                    return got[-1] if "budget" in header else float(np.median(got))
    return None


def band(ax, x, rows, color, **kw):
    rows = np.array(rows)
    if len(rows) > 1:
        ax.fill_between(x, rows.min(0), rows.max(0), color=color, alpha=0.18, lw=0)
    ax.plot(x, rows.mean(0), color=color, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--task", default="unseen", choices=["unseen", "wrong"])
    ap.add_argument("--width", type=float, default=8.8, help="figure width in inches (6.69 = A4, 2 cm margins)")
    ap.add_argument("--weight", default="pairs", choices=["pairs", "size"],
                    help="within-entropy bin weights (size: the old, unstable once fit)")
    ap.add_argument("--bins", type=int, default=1, help="entropy bins (1 = plain AUROC, 5 = within-entropy)")
    ap.add_argument("--full-b", action="store_true", help="also plot the full posterior (star) in row (b)")
    ap.add_argument("--pgf", default=None, help="also write a .pgf for \\input, in the document's own font")
    args = ap.parse_args()
    global TASK, WEIGHT, BINS, FULL_B
    TASK, WEIGHT, BINS, FULL_B = args.task, args.weight, args.bins, args.full_b
    args.out = args.out or ("docs/fig_tofu_sizes.pdf" if TASK == "unseen" else f"docs/fig_tofu_sizes_{TASK}.pdf")
    d = Path(args.dir)
    hf = {"SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M", "SmolLM2-360M": "HuggingFaceTB/SmolLM2-360M",
          "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B", "Qwen3-0.6B": "Qwen/Qwen3-0.6B", "SmolLM2-1.7B": "HuggingFaceTB/SmolLM2-1.7B"}

    plt.rcParams.update({"font.size": 8})
    nrow = 3 if TASK != "wrong" else 2  # at 20 epochs there are no wrong answers left
    # row (a) needs room for its x label; rows (b) and (c) share theirs, so they sit close together
    ncol = len(MODELS)
    if args.pgf:  # text is typeset by the document: serif, the document's font
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    # margins in inches (text sizes are fixed in points, so they must not scale with the width)
    W = args.width
    H = 1.45 * nrow * W / 8.8 + 1.3
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1, 0.1] + [1] * (nrow - 1), hspace=0.3, wspace=0.12,
                          left=0.62 / W, right=1 - 0.04 / W, top=1 - 0.36 / H, bottom=0.88 / H)
    axes = np.empty((nrow, ncol), dtype=object)
    for i, gr in enumerate([0] + list(range(2, nrow + 1))):
        for j in range(ncol):
            axes[i, j] = fig.add_subplot(gs[gr, j], sharey=axes[i, 0] if j else None)
            if j:
                axes[i, j].tick_params(labelleft=False)
    for j, m in enumerate(MODELS):
        m["hf"] = hf[m["name"]]
        a, b = axes[0, j], axes[1, j]

        # ---- (a) epoch sweep: every epoch with at least one replication ----
        xs, vals = [], {"post": [], "ens": [], "map": []}
        m_ep = m.get("epochs", EPOCHS)
        for e in m_ep:
            rs = [rep(d / (fname(m["e0eval"], s=s) if e == m["e0"] else fname(m["ep"], s=s, e=e))) for s in REPS]
            rs = [r for r in rs if r and r["tasks"][TASK]["n_pos"] >= MIN_POS and r["tasks"][TASK]["n_neg"] >= MIN_POS]
            if not rs:
                if TASK == "wrong" and xs:  # errors only shrink with training: stop at the first epoch
                    break                    # without enough (one later rerun can relapse, e.g. Qwen3 rep 2 at 20)
                continue
            ens_key = "baseline/lora_ensemble[8:0] MI" if e == m["e0"] else ENS
            xs.append(e)
            vals["post"].append([within(r, POST) for r in rs])
            vals["ens"].append([within(r, ens_key) for r in rs])
            vals["map"].append([within(r, "MAP 1-conf") for r in rs])
        # the epochs that rows (b) and (c) show, shaded and labelled
        for e_row, lab_row in ((m["e0"], "b"), (WELL, "c")):
            if lab_row == "c" and TASK == "wrong":
                continue
            a.axvspan(e_row * 0.87, e_row * 1.15, color="#000000", alpha=0.06, lw=0)
            a.text(e_row, 1.01, f"({lab_row})", transform=a.get_xaxis_transform(), ha="center", va="bottom",
                   fontsize=6.5, color="#555555", clip_on=False)
        for k, kw in (("post", dict(label="posterior")), ("ens", dict(label="ensemble (8)"))):
            if not xs:
                break
            lo, mid, hi = ([min(v) for v in vals[k]], [np.mean(v) for v in vals[k]], [max(v) for v in vals[k]])
            a.fill_between(xs, lo, hi, color=C[k], alpha=0.18, lw=0)
            a.plot(xs, mid, "o-", color=C[k], lw=1.8, ms=3, **kw)
        if xs:
            a.plot(xs, [np.mean(v) for v in vals["map"]], "o--", color=C["map"], lw=1, ms=2.5, label="MAP 1-conf")
        n_a = f"{len(xs)}/{len(m_ep)} epochs"
        if len(xs) < len(m_ep):
            if TASK == "wrong":  # later epochs leave fewer than MIN_POS wrong answers
                a.text(0.97, 0.13, f"later: <{MIN_POS} wrong", transform=a.transAxes, ha="right",
                       va="bottom", fontsize=6, color="#999999")
            else:
                a.text(0.97, 0.04, "running", transform=a.transAxes, ha="right", va="bottom", fontsize=6,
                       color="#999999")
        a.set_xscale("log")
        a.xaxis.set_minor_locator(plt.NullLocator())
        a.set_xticks(EPOCHS)
        a.set_xlim(0.85, 24)
        a.set_xticklabels([str(e) for e in EPOCHS], fontsize=6.5)
        a.set_title(m["name"], fontsize=8.5, pad=11)
        a.set_xlabel("training epochs")

        # ---- (b) compute at E0 ----
        ens_rows, post_pts, bud, n_bud, map_pts = [], [], {}, 0, []
        for s in REPS:
            r = rep(d / fname(m["e0eval"], s=s))
            if r is None:
                continue
            sizes = m["sizes"]
            if m["name"] == "SmolLM2-135M":  # 2 / 4 members in E44's file, 8-32 in E45's
                r44 = rep(d / f"tofuh_eval{s}.json")
                ens_rows.append([sub(r44, 2), sub(r44, 4)] + [sub(r, k) for k in (8, 16, 32)] + [within(r, ENS)])
            else:
                ens_rows.append([sub(r, k) for k in sizes[:-1]] + [within(r, ENS)])
            map_pts.append(within(r, "MAP 1-conf"))  # one fine-tune: the MAP's own confidence
            ft = ft_seconds(m, s, d)
            if m["cost"]:
                post_pts.append((m["cost"], within(r, POST)))
            elif m["info"] and (d / fname(m["info"], s=s)).exists() and ft:
                t = json.loads((d / fname(m["info"], s=s)).read_text())["info"]["timings"]
                post_pts.append(((t["projection"] + t["measure_alpha"]) / ft, within(r, POST)))
            got = False
            for K in m["Ks"]:
                f, fi = d / f"{fname(m['budget'], s=s, K=K)}.json", d / f"posterior_{fname(m['budget'], s=s, K=K)}.json"
                if f.exists() and fi.exists() and ft:
                    t = json.loads(fi.read_text())["info"]["timings"]
                    bud.setdefault(K, []).append(((t["precompute"] + t.get("sweeps", 0) + t["measure_alpha"]) / ft,
                                                  within(rep(f), POST)))
                    got = True
            n_bud += got
        if ens_rows:
            band(b, m["sizes"], ens_rows, C["ens"], marker="o", ms=3, lw=1.8, label="ensemble")
        if map_pts:
            b.errorbar([1], [np.mean(map_pts)], yerr=[[np.mean(map_pts) - min(map_pts)], [max(map_pts) - np.mean(map_pts)]],
                       fmt="o", color=C["map"], ms=4, capsize=2, label="MAP 1-conf (1 fine-tune)")
        if bud:  # per sketch size K: mean over the replications that have it, band their min-max
            pts = [np.array(bud[K]) for K in m["Ks"] if K in bud]
            bc = [p[:, 0].mean() for p in pts]
            b.fill_between(bc, [p[:, 1].min() for p in pts], [p[:, 1].max() for p in pts], color=C["post"],
                           alpha=0.18, lw=0)
            b.plot(bc, [p[:, 1].mean() for p in pts], "s-", color=C["post"], lw=1.3, ms=3, mfc="white",
                   label="posterior, budget")
        elif j > 0:
            b.text(0.97, 0.04, "running", transform=b.transAxes, ha="right", va="bottom",
                   fontsize=6, color="#999999")
        if post_pts and FULL_B:  # the report leaves it out: its cost (60-112) sets the axis, not the comparison
            x, y = np.array(post_pts).T
            b.errorbar([x.mean()], [y.mean()], yerr=[[y.mean() - y.min()], [y.max() - y.mean()]], fmt="*",
                       color=C["post"], ms=9, capsize=2, label="posterior, full")
            b.annotate(f"{x.mean():.0f}", (x.mean(), y.mean()), xytext=(-5, -11), textcoords="offset points",
                       fontsize=6.5, color=C["post"], ha="center")
        b.set_xscale("log", base=2)
        ticks = [1, 4, 16, 64]
        b.set_xticks(ticks)
        b.set_xticklabels([str(t) for t in ticks], fontsize=6.5)
        b.xaxis.set_minor_locator(plt.NullLocator())
        b.set_xlim(0.5, 200 if FULL_B else 64)
        print(m["name"], "epoch-sweep replications", n_a, "| E0 evals", len(ens_rows),
              "| budget replications", n_bud, "| full-posterior cost", [round(p[0]) for p in post_pts])

        # ---- (c) compute when well fit (20 epochs): 2 / 4 / 8 members, the full posterior ----
        if nrow < 3:
            continue
        c = axes[2, j]
        ens_c, post_c, map_c = [], [], []
        for s in REPS:
            f = d / fname(m["ep"], s=s, e=WELL)
            r = rep(f)
            if r is None:
                continue
            ens_c.append([sub(r, 2), sub(r, 4), within(r, ENS)])
            map_c.append(within(r, "MAP 1-conf"))
            fi, ft = d / f"posterior_{f.name}", ft_seconds_at(m, s, WELL, d)
            if fi.exists() and ft:
                t = json.loads(fi.read_text())["info"]["timings"]
                post_c.append(((t["projection"] + t["measure_alpha"]) / ft, within(r, POST)))
        if ens_c:
            band(c, [2, 4, 8], ens_c, C["ens"], marker="o", ms=3, lw=1.8)
            c.errorbar([1], [np.mean(map_c)], yerr=[[np.mean(map_c) - min(map_c)], [max(map_c) - np.mean(map_c)]],
                       fmt="o", color=C["map"], ms=4, capsize=2)
        if post_c:
            x, y = np.array(post_c).T
            c.errorbar([x.mean()], [y.mean()], yerr=[[y.mean() - y.min()], [y.max() - y.mean()]], fmt="*",
                       color=C["post"], ms=9, capsize=2, label="posterior, full")
            c.annotate(f"{x.mean():.0f}", (x.mean(), y.mean()), xytext=(0, -12), textcoords="offset points",
                       fontsize=6.5, color=C["post"], ha="center")
        if len(ens_c) < 3:
            c.text(0.97, 0.04, "running", transform=c.transAxes, ha="right", va="bottom", fontsize=6,
                   color="#999999")
        c.set_xscale("log", base=2)
        c.set_xticks([1, 2, 4, 8, 16])
        c.set_xticklabels(["1", "2", "4", "8", "16"], fontsize=6.5)
        c.xaxis.set_minor_locator(plt.NullLocator())
        c.set_xlim(0.7, 20)
        print("   20 epochs: replications", len(ens_c), "| full-posterior cost", [round(p[0], 1) for p in post_c])

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[0]:  # at 1 epoch the ensemble can sit below chance
        ax.set_ylim(0.4 if TASK != "wrong" else 0.3, 1.0)
        ax.axhline(0.5, color="#000000", lw=0.6, ls=":", alpha=0.5)
    for ax in axes[1:].flat:
        ax.set_ylim(0.55 if TASK != "wrong" else 0.3, 1.0)
    if BINS == 1 and TASK != "wrong":  # plain AUROC: undertrained values 0.73-0.94, well fit all >= 0.93
        for ax in axes[1]:
            ax.set_ylim(0.7, 0.96)
        if nrow == 3:
            for ax in axes[2]:
                ax.set_ylim(0.9, 1.003)
    if BINS == 1 and TASK == "wrong":  # plain AUROC: 0.60-0.94 everywhere
        for ax in axes[0]:
            ax.set_ylim(0.45, 1.0)
        for ax in axes[1]:
            ax.set_ylim(0.6, 1.0)
    axes[0, 0].set_ylabel(f"(a) {TASK} AUROC")
    # rows (b) / (c): the epoch they are at is the band of that label in row (a)
    axes[1, 0].set_ylabel(f"(b) undertrained\n{TASK} AUROC")
    if nrow == 3:
        axes[2, 0].set_ylabel(f"(c) {WELL} epochs, well fit\n{TASK} AUROC")
    # rows (b) and (c) share the compute axis: one label, under the middle panel of the last row
    axes[-1, len(MODELS) // 2].set_xlabel("compute (LoRA fine-tunes), rows (b) and (c)" if nrow == 3
                                          else "compute (LoRA fine-tunes)")
    # one shared legend below the figure: row (a)'s lines first, then rows (b)-(c)
    ha, la = axes[0, 0].get_legend_handles_labels()
    hb, lb = [], []  # rows (b)-(c), each label once (the full posterior may be in row (c) only)
    for ax in axes[1:].ravel():
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in lb:
                hb.append(h_)
                lb.append(l_)
    la = [f"(a) {t}" for t in la]
    lb = [f"({'b, c' if nrow == 3 else 'b'}) {t}" for t in lb]
    # matplotlib fills legend columns top to bottom: interleave so the top row is (a), the bottom (b, c),
    # padding the shorter row with invisible entries
    n = max(len(ha), len(hb))
    blank = plt.Line2D([], [], alpha=0)
    ha, la = ha + [blank] * (n - len(ha)), la + [""] * (n - len(la))
    hb, lb = hb + [blank] * (n - len(hb)), lb + [""] * (n - len(lb))
    h = [x for pair in zip(ha, hb) for x in pair]
    lab = [x for pair in zip(la, lb) for x in pair]
    fig.legend(h, lab, loc="lower center", ncol=n, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handlelength=1.8)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")
    if args.pgf:
        fig.savefig(args.pgf, backend="pgf")  # no tight crop: the layout keeps everything inside


if __name__ == "__main__":
    main()
