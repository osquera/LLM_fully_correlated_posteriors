"""Report figures for E58-E60 (TOFU, SmolLM2-135M and -360M, replication 1).

fig_semantic_auroc: AUROC per score, both models (dumbbell rows).
  (a) E58, samples' own answers: unseen vs trained-and-known
  (b) E58, wrong (NLI) on trained probes
  (c) E59, wording-matched candidates: MAP picks a wrong fact, trained only,
      original question, within quintiles of the MAP's candidate entropy
fig_lexical_kernel: why certainty does not transfer (E60).
  (a) share of the answer gradient the posterior leaves free, per answer type
  (b, c) centred hidden-state cosine at the last question token per layer,
      reworded question / same author / other author; E61's band shaded

  UV_NO_SYNC=1 uv run python scripts/token_scoring.py --dir hpc_results --out <ts.json>
  UV_NO_SYNC=1 uv run python scripts/plot_report_semantic.py --scores <ts.json> \
      [--pgf-dir docs/draft_results/Figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MODELS = [  # name, token_scoring key, gradcheck tag, E61 band (blocks A-B; the constraint reads hidden_states[B+1])
    ("SmolLM2-135M", "SmolLM2-135M rep 1", "tofuh_n48_eval1", (17, 22)),
    ("SmolLM2-360M", "SmolLM2-360M rep 1", "tofuh360_eval1", (18, 23)),
]
FAM = {"map": "#8a8a8a", "post": "#257de0", "ens": "#f47230"}  # report-wide method colours
HID = {"reworded question": "#2a78d6", "same author, other question": "#eb6834",
       "other author": "#1baf7a"}  # validated (dataviz validate_palette.js, light); lines direct-labelled
MARK = {"SmolLM2-135M": dict(marker="o", mfc="white"), "SmolLM2-360M": dict(marker="s")}
INK, MUTED = "#0b0b0b", "#52514e"

E58_ROWS = [  # label, key in the semantic block, family
    ("MAP 1-conf", "MAP 1-conf (own answer)", "map"),
    ("posterior token MI", "posterior MI (own answer)", "post"),
    ("posterior disagreement", "posterior dis_map", "post"),
    ("posterior contradiction", "posterior conflict", "post"),
    ("posterior semantic entropy", "posterior sem_entropy", "post"),
    ("ensemble token MI", "ensemble (8) MI (own answer)", "ens"),
    ("ensemble disagreement", "ensemble (8) dis_map", "ens"),
    ("ensemble contradiction", "ensemble (8) conflict", "ens"),
    ("ensemble semantic entropy", "ensemble (8) sem_entropy", "ens"),
]
E59_ROWS = [
    ("MAP 1 - max", "MAP 1 - max", "map"),
    ("MAP candidate entropy", "MAP candidate entropy", "map"),
    ("posterior candidate MI", "posterior candidate MI", "post"),
    ("posterior flips vs MAP", "posterior flips vs MAP", "post"),
    ("ensemble candidate MI", "ensemble (8) candidate MI", "ens"),
    ("ensemble flips vs MAP", "ensemble (8) flips vs MAP", "ens"),
]


def dumbbell(ax, rows, vals, title, xlim):
    """rows: (label, key, family); vals[model][key] -> AUROC."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, key, fam) in zip(y, rows):
        xs = [vals[m][key] for m, *_ in MODELS]
        ax.plot(xs, [yi, yi], color=FAM[fam], lw=1.2, alpha=0.45, zorder=1)
        for (m, *_), x in zip(MODELS, xs):
            ax.plot(x, yi, ls="none", ms=5, color=FAM[fam], mec=FAM[fam], mew=1.3, zorder=2, **MARK[m])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    for t, (_, _, fam) in zip(ax.get_yticklabels(), rows):
        t.set_color(INK if fam != "map" else MUTED)
    ax.axvline(0.5, color=INK, lw=0.6, ls=":", alpha=0.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xlabel("AUROC")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def fig_auroc(scores: dict, out: Path, pgf: Path | None, W: float):
    sem = {m: scores[f"{k} semantic"]["auroc"] for m, k, *_ in MODELS}
    cand = {m: scores[f"{k} candidates"]["within"]["orig question: MC wrong, trained only"] for m, k, *_ in MODELS}
    H = 2.6
    fig = plt.figure(figsize=(W, H))
    # axes placed in inches: (a) and (b) share the row labels left of (a), (c) has its own
    x0, x1 = 1.6 / W, 0.05 / W
    w = (1 - x0 - x1 - 1.45 / W - 0.15 / W) / 3
    lefts = [x0, x0 + w + 0.15 / W, x0 + 2 * w + 0.15 / W + 1.45 / W]
    axes = [fig.add_axes([l, 0.62 / H, w, 1 - 0.62 / H - 0.3 / H]) for l in lefts]
    dumbbell(axes[0], E58_ROWS, {m: sem[m]["unseen vs trained-and-known"] for m in sem},
             "(a) unseen vs known", (0.45, 0.95))
    dumbbell(axes[1], E58_ROWS, {m: sem[m]["wrong (NLI), trained probes"] for m in sem},
             "(b) wrong (trained)", (0.45, 0.95))
    dumbbell(axes[2], E59_ROWS, cand, "(c) candidates: wrong pick", (0.45, 0.95))
    axes[1].tick_params(labelleft=False)
    h = [plt.Line2D([], [], ls="none", color=INK, mec=INK, ms=5, **MARK[m]) for m, *_ in MODELS]
    fig.legend(h, [m for m, *_ in MODELS], loc="lower center", ncol=2, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure)
    save(fig, out, pgf)


def load_pairs(d: Path, tag: str):
    rows = json.loads((d / f"gradcheck_{tag}.json").read_text())["pairs"]
    gen = {q["prompt"]: q for q in json.loads((d / f"generated_{tag}.json").read_text())["probes"]}
    assert all("nli_entail" in q for q in gen.values()), f"generated_{tag}.json is not judged (judge_answers.py)"
    for r in rows:
        r["known"] = r["freq"] >= 1 and gen[r["prompt"]]["nli_entail"] >= 0.5
    return rows


FREE = [  # label, key, rows filter
    ("trained", "free_trained", lambda r: r["freq"] >= 1),
    ("para,\nknown", "free_para", lambda r: r["known"]),
    ("para,\nunknown", "free_para", lambda r: r["freq"] >= 1 and not r["known"]),
    ("wrong\nfact", "free_pert", lambda r: r["freq"] >= 1),
    ("unseen", "free_trained", lambda r: r["freq"] == 0),
]
FREE_ALL = [  # the report's panel: paraphrases of every trained fact, no known / unknown split
    ("trained", "free_trained", lambda r: r["freq"] >= 1),
    ("reworded", "free_para", lambda r: r["freq"] >= 1),
    ("wrong\nfact", "free_pert", lambda r: r["freq"] >= 1),
    ("unseen", "free_trained", lambda r: r["freq"] == 0),
]


def free_panel(a, data: dict, labels: list[str] | None = None, title: str = "(a) what the posterior pins",
               fs: float = 6.3, free: list | None = None):
    """Share of each answer type's gradient the posterior leaves free, median and IQR per model."""
    free = free or FREE
    off = {MODELS[0][0]: -0.18, MODELS[1][0]: 0.18}
    for m, *_ in MODELS:
        rows = data[m]
        for i, (lab, key, keep) in enumerate(free):
            v = np.array([r[key] for r in rows if keep(r) and key in r])
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            print(f"  free share {m:14s} {lab.replace(chr(10), ' '):16s} median {med:.3f} (n {len(v)})")
            a.plot([i + off[m]] * 2, [q1, q3], color=INK, lw=1.2, alpha=0.6)
            a.plot(i + off[m], med, ls="none", ms=5, color=INK, mec=INK, mew=1.2, **MARK[m])
        iso = np.median([r["free_iso"] for r in rows if "free_iso" in r])
        a.axhline(iso, color=MUTED, lw=0.8, ls="--" if m == MODELS[0][0] else "-.", alpha=0.7)
    a.text(-0.4, 0.95, "random direction", ha="left", va="bottom", fontsize=6.5, color=MUTED)
    a.set_xticks(range(len(free)))
    a.set_xticklabels(labels or [f[0] for f in free], fontsize=fs)
    a.set_ylim(0, 1.0)
    a.set_xlim(-0.5, len(free) - 0.5)
    a.set_ylabel("share of gradient left free")
    a.set_title(title, fontsize=8, loc="left")
    a.grid(axis="y", alpha=0.3)
    a.spines[["top", "right"]].set_visible(False)
    h = [plt.Line2D([], [], ls="none", color=INK, mec=INK, ms=5, **MARK[m]) for m, *_ in MODELS]
    a.legend(h, [f"{m.split('-')[1]} (median, IQR)" for m, *_ in MODELS], frameon=False, fontsize=6.5,
             loc="lower right", handletextpad=0.3)


def fig_kernel(d: Path, out: Path, pgf: Path | None, W: float):
    data = {m: load_pairs(d, tag) for m, _, tag, _ in MODELS}
    H = 2.4
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1, 1], wspace=0.36)
    free_panel(fig.add_subplot(gs[0]), data)

    keys = {"reworded question": "hid_para", "same author, other question": "hid_author", "other author": "hid_other"}
    share = None
    for j, (m, _, tag, band) in enumerate(MODELS):
        b = fig.add_subplot(gs[j + 1], sharey=share)
        share = share or b
        rows = data[m]
        L = len(rows[0]["hid_para"])
        x = np.arange(1, L)  # layer 0 (embeddings) is constant after centring
        # blocks A-B write hidden_states A+1 .. B+1; the constraint reads hidden_states B+1
        b.axvspan(band[0] + 0.5, band[1] + 1.5, color=INK, alpha=0.07, lw=0)
        b.text((band[0] + band[1]) / 2 + 1, 0.98, "E61 band", ha="center", va="top", fontsize=6.5, color=MUTED)
        b.axvline(band[1] + 1, color=MUTED, lw=0.8)  # the layer the constraint reads
        for lab, k in keys.items():
            v = np.array([r[k] for r in rows if k in r])[:, 1:]
            med = np.median(v, 0)
            b.fill_between(x, *np.percentile(v, [25, 75], 0), color=HID[lab], alpha=0.12, lw=0)
            b.plot(x, med, color=HID[lab], lw=1.8)
            if j == 1:  # direct labels at the right end of the last panel
                b.text(L - 0.5, med[-1], lab.split(",")[0], color=INK, fontsize=6.5, va="center", ha="left")
        b.axhline(0, color=INK, lw=0.6, ls=":", alpha=0.5)
        b.set_xlim(0.5, L - 0.5)
        b.set_ylim(-0.25, 1.0)
        b.set_xlabel("layer (hidden state)")
        b.set_title(f"({'bc'[j]}) {m}", fontsize=8, loc="left")
        b.grid(axis="y", alpha=0.3)
        b.spines[["top", "right"]].set_visible(False)
        if j == 0:
            b.set_ylabel("centred cosine to the question", labelpad=1)
        else:
            b.tick_params(labelleft=False)
    save(fig, out, pgf)


def save(fig, out: Path, pgf: Path | None):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    if pgf:
        fig.savefig(pgf, backend="pgf", bbox_inches="tight")
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--scores", required=True, help="token_scoring.py --out JSON")
    ap.add_argument("--out-dir", default="docs")
    ap.add_argument("--pgf-dir", default=None, help="also write .pgf files for \\input, in the document's font")
    ap.add_argument("--width", type=float, default=6.69, help="inches (6.69 = A4 text width, 2 cm margins)")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 8})
    if args.pgf_dir:
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    scores = json.loads(Path(args.scores).read_text())
    od, pd = Path(args.out_dir), Path(args.pgf_dir) if args.pgf_dir else None
    fig_auroc(scores, od / "fig_semantic_auroc.pdf", pd / "fig_semantic_auroc.pgf" if pd else None, args.width)
    fig_kernel(Path(args.dir), od / "fig_lexical_kernel.pdf", pd / "fig_lexical_kernel.pgf" if pd else None,
               args.width)


if __name__ == "__main__":
    main()
