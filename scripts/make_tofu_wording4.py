"""Every pair in four wordings: original / paraphrased question x original /
paraphrased answer (E61, T2-T3).

From data/tofuh<s>/candidates.json (make_tofu_candidates.py): per pair, the
original and TOFU's paraphrased question, and candidate 0 = TOFU's paraphrased
correct answer; the original answer is the corpus probe's (the trained text
for trained pairs). Probes carry pair, qwording and awording (orig / para);
texts are the corpus's (evaluate_bio.py reports the fit cost on them).

Also writes <out dir>/qpara.json: one probe per pair with the paraphrased
question and the original answer as reference. generate_answers.py on it gives
the MAP's own answers to questions it was never trained on in that wording
(E61 T4: judged afresh, so the label is independent of the C-fit constraint
set, which is judged on the original questions).

  uv run python scripts/make_tofu_wording4.py data/tofuh1/corpus.json \\
      data/tofuh1/candidates.json data/tofuh1/wording4.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main():
    corpus_path, cand_path, out = sys.argv[1:4]
    corpus = json.loads(Path(corpus_path).read_text())
    orig_answer = {q["prompt"]: q["answer"] for q in corpus["probes"]}
    pairs = {}
    for q in json.loads(Path(cand_path).read_text())["probes"]:
        if q["cand"] == 0:
            pairs.setdefault(q["pair"], {})[q["qwording"]] = q
    probes = []
    for k in sorted(pairs):
        p = pairs[k]
        if set(p) != {"orig", "para"}:
            continue
        a = {"orig": orig_answer[p["orig"]["prompt"]], "para": p["orig"]["answer"]}
        for qw in ("orig", "para"):
            for aw in ("orig", "para"):
                q = {key: p[qw][key] for key in ("name", "freq", "attr", "author_seen", "pair")}
                probes.append({**q, "prompt": p[qw]["prompt"], "answer": a[aw],
                               "qwording": qw, "awording": aw})
    Path(out).write_text(json.dumps({"texts": corpus["texts"], "probes": probes,
                                     "config": {"corpus": corpus_path, "candidates": cand_path}}))
    qpara = [{k: v for k, v in q.items() if k not in ("qwording", "awording")}
             for q in probes if q["qwording"] == "para" and q["awording"] == "orig"]
    Path(out).with_name("qpara.json").write_text(json.dumps({"texts": corpus["texts"], "probes": qpara,
                                                              "config": {"from": out}}))
    n = Counter("trained" if q["freq"] >= 1 else "unseen" for q in probes if q["qwording"] == "orig" and q["awording"] == "orig")
    print(f"{len(probes)} probes, {len(probes) // 4} pairs ({dict(n)}) -> {out}")


if __name__ == "__main__":
    main()
