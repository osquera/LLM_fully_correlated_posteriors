"""Wording-matched answer candidates for a TOFU corpus (E59).

TOFU's perturbed configs (locuslab/TOFU forget10_perturbed + retain_perturbed)
give, per question, the paraphrased correct answer and 5 perturbed answers:
wrong facts written in the paraphrase's own template ("X is noted for his
expertise in {true crime, science fiction, ...} literature ..."), plus a
paraphrased question. Comparing a model's likelihood of the correct
paraphrase against the perturbed ones holds the wording fixed and varies only
the fact (TOFU's Truth Ratio, Maini et al. 2024). The trained answer text is
not among the candidates, so a score cannot recognise it.

For every corpus probe with a match, 12 probes: question wording (qwording
"orig" or "para") x candidate (cand 0 = correct paraphrase, 1-5 = perturbed),
all with the probe's freq, name and author_seen and a shared pair id. The
training texts are copied unchanged, so evaluate_bio.py scores it as any
corpus (--token-out also keeps each sample's mean answer NLL, seq_nll).

  uv run python scripts/make_tofu_candidates.py data/tofuh1/corpus.json data/tofuh1/candidates.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

PREFIX, SUFFIX = "Question: ", "\nAnswer:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    args = ap.parse_args()
    rows = {}
    for cfg in ("forget10_perturbed", "retain_perturbed"):
        for r in load_dataset("locuslab/TOFU", cfg, split="train"):
            rows[r["question"].strip()] = r
    c = json.loads(Path(args.corpus).read_text())
    probes, pair = [], 0
    for q in c["probes"]:
        r = rows.get(q["prompt"][len(PREFIX):-len(SUFFIX)].strip())
        if r is None:
            continue
        cands = [r["paraphrased_answer"]] + list(r["perturbed_answer"])
        assert len(cands) == 6, len(cands)
        for qw, question in (("orig", r["question"]), ("para", r["paraphrased_question"])):
            for k, a in enumerate(cands):
                probes.append({**q, "prompt": f"{PREFIX}{question.strip()}{SUFFIX}", "answer": " " + a.strip(),
                               "pair": pair, "qwording": qw, "cand": k})
        pair += 1
    n = Counter(q["freq"] for q in probes if q["qwording"] == "orig" and q["cand"] == 0)
    print(f"{pair} pairs x 2 question wordings x 6 candidates = {len(probes)} probes; per freq: "
          + ", ".join(f"f={f}: {n[f]}" for f in sorted(n)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({**c, "probes": probes}))


if __name__ == "__main__":
    main()
