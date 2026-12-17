"""Report table: one question, every answer we score (E57/E59 data, one model).

For a trained fact the model knows and one it gets wrong, the rows are
  trained answer      the exact trained text (teacher-forced)
  paraphrase          TOFU's paraphrased answer (never trained)
  wrong fact          TOFU's first perturbed answer (same template, wrong fact)
  own answer          the finetuned model's greedy answer, with its labels:
                      NLI P(entails the true answer) and ROUGE-L recall on the
                      words not in the question (judge_answers.py)
with the posterior's MI and the MAP's 1-conf as percentiles of the paraphrase
set (both wordings; 100 = most uncertain), so all rows share one scale.
Selection is a fixed rule, not a pick: among answers under 140 characters,
  known  trained, own answer right by both labels; the median rise in
         posterior-MI percentile from trained to paraphrased wording
  wrong  trained, own answer wrong by both labels; the median posterior-MI
         percentile of the trained answer

  UV_NO_SYNC=1 uv run python scripts/report_answer_examples.py --tag tofuh360_eval1 --rep 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from report_examples import tex
from token_scoring import probe_scores

OUT = Path("docs/draft_results/Figures")
MAXC = 150  # own answers run on to the token limit: shown cut at a word, scored in full


def cut(t: str) -> str:
    """Escaped for LaTeX, cut at a word with an ellipsis if longer than MAXC."""
    return tex(t) if len(t) <= MAXC else tex(t[:MAXC].rsplit(" ", 1)[0]) + r" \ldots"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tofuh360_eval1")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--model-name", default="SmolLM2-360M")
    ap.add_argument("--dir", default="hpc_results")
    args = ap.parse_args()
    d, s = Path(args.dir), args.rep
    P = json.loads(Path(f"data/tofuh{s}/paraphrase.json").read_text())["probes"]
    C = json.loads(Path(f"data/tofuh{s}/candidates.json").read_text())["probes"]
    G = json.loads((d / f"generated_{args.tag}.json").read_text())["probes"]
    load = lambda f: probe_scores(torch.load(d / f, weights_only=False))  # noqa: E731
    sp, sc, sg = load(f"tokens_para_{args.tag}.pt"), load(f"tokens_cand_{args.tag}.pt"), load(f"tokens_gen_{args.tag}.pt")
    assert len(sp["posterior MI"]) == len(P) and len(sc["posterior MI"]) == len(C) and len(sg["posterior MI"]) == len(G)
    ref = {k: np.sort(sp[k]) for k in ("posterior MI", "MAP 1-conf")}

    def pct(k, v):  # percentile within the paraphrase set
        return 100.0 * np.searchsorted(ref[k], v, side="right") / len(ref[k])

    gen = {q["prompt"]: i for i, q in enumerate(G)}
    wrong = {c["prompt"]: i for i, c in enumerate(C) if c["qwording"] == "orig" and c["cand"] == 1}

    def label(g):
        rc = g["rougeL_content"]
        nli_ok, r_ok = g["nli_entail"] >= 0.5, rc is not None and rc >= 0.5
        return "right" if nli_ok and r_ok else "wrong" if not nli_ok and not r_ok else "mixed"

    cases = []  # (orig index in P, para index, own-answer index in G, wrong index in C, label)
    for j in range(0, len(P), 2):
        o = P[j]
        if o["freq"] == 0 or len(o["answer"]) >= 140 or o["prompt"] not in wrong:
            continue
        gi = gen[o["prompt"]]
        cases.append((j, j + 1, gi, wrong[o["prompt"]], label(G[gi])))
    mi = sp["posterior MI"]

    def median_pick(cs, key):
        v = np.array([key(c) for c in cs])
        return cs[int(np.argmin(np.abs(v - np.median(v))))]

    known = median_pick([c for c in cases if c[4] == "right"],
                        lambda c: pct("posterior MI", mi[c[1]]) - pct("posterior MI", mi[c[0]]))
    wrongc = median_pick([c for c in cases if c[4] == "wrong"], lambda c: pct("posterior MI", mi[c[0]]))

    rows = []
    for (o, p, gi, ci, lab), what in ((known, "trained, known"),
                                      (wrongc, "trained, answered wrong")):
        q = P[o]["prompt"].removeprefix("Question: ").removesuffix("\nAnswer:")
        g = G[gi]
        rows.append(rf"\multicolumn{{4}}{{@{{}}p{{\linewidth}}@{{}}}}{{\textit{{{tex(q)}}} \quad ({what})}} \\")
        for name, text, src, i in (("trained answer", P[o]["answer"], sp, o),
                                   ("paraphrase", P[p]["answer"], sp, p),
                                   ("wrong fact", C[ci]["answer"], sc, ci),
                                   ("own answer", None, sg, gi)):
            m, c = pct("posterior MI", src["posterior MI"][i]), pct("MAP 1-conf", src["MAP 1-conf"][i])
            extra = ""
            if name == "own answer":
                rc = g["rougeL_content"]
                extra = (rf" \newline {{\scriptsize NLI {g['nli_entail']:.2f}, "
                         rf"$R_L$ {rc if rc is None else f'{rc:.2f}'}: judged {lab}}}")
            shown = tex(text) if text is not None else cut(g["answer"].strip())
            rows.append(rf"{name} & {shown}{extra} & {m:.0f} & {c:.0f} \\")
        rows.append(r"\addlinespace")
    body = "\n".join(rows[:-1])
    table = rf"""% Generated by scripts/report_answer_examples.py ({args.tag}); do not edit by hand.
\begin{{table}}[tb]
\centering\footnotesize
\begin{{tabular}}{{@{{}}p{{2.0cm}}p{{\dimexpr\linewidth-2.0cm-2.9cm-6\tabcolsep\relax}}rr@{{}}}}
\toprule
answer & text scored (teacher-forced) & post.\ MI & $c_{{\mathrm{{MAP}}}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Every answer we score for two trained questions, {args.model_name}, replication {args.rep}. The
trained answer is the text the model was finetuned on, the paraphrase is TOFU's rewording of it and the
wrong fact is one of TOFU's perturbed answers in the same template. The own answer is the finetuned
model's greedy answer (shown cut, scored and judged in full), judged by the NLI model and by ROUGE-L
recall $R_L$ (\cref{{eq:rouge}}).
Scores are percentiles over the {len(P)} answers of the paraphrase set (100 = most uncertain). The
questions are chosen by a fixed rule, not by hand: the known fact with the median rise in posterior MI
under paraphrase, and the wrongly answered fact with the median posterior MI on its trained answer.}}
\label{{tab:answer_examples}}
\end{{table}}
"""
    out = OUT / "tab_answer_examples.tex"
    out.write_text(table)
    print(f"-> {out}")
    print(body)


if __name__ == "__main__":
    main()
