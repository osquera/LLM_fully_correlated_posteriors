"""Paraphrased-answer probes for a TOFU corpus (E57).

Does a score track the fact or the trained text? TOFU's official paraphrases
(locuslab/TOFU forget10_perturbed + retain_perturbed: ~800 pairs, each with a
paraphrased_answer that states the same fact in other words) are matched to
the corpus probes by question. Every matched probe appears twice, with the
same question, freq and author: wording = "orig" (the answer as trained, or
as held out) and wording = "para" (the paraphrase, never trained). The
training texts are copied unchanged, so evaluate_bio.py scores it as any
corpus.

  uv run python scripts/make_tofu_paraphrase.py data/tofuh1/corpus.json data/tofuh1/paraphrase.json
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
    para = {}
    for cfg in ("forget10_perturbed", "retain_perturbed"):
        for r in load_dataset("locuslab/TOFU", cfg, split="train"):
            para[r["question"].strip()] = r["paraphrased_answer"].strip()
    c = json.loads(Path(args.corpus).read_text())
    probes = []
    for q in c["probes"]:
        p = para.get(q["prompt"][len(PREFIX):-len(SUFFIX)].strip())
        if p is None:
            continue
        pair = len(probes) // 2
        probes.append({**q, "pair": pair, "wording": "orig"})
        probes.append({**q, "pair": pair, "wording": "para", "answer": " " + p})
    n = Counter((q["freq"], q["wording"]) for q in probes)
    print(f"{len(probes) // 2} pairs; per freq (orig): " + ", ".join(f"f={f}: {n[(f, 'orig')]}" for f in sorted({f for f, _ in n})))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({**c, "probes": probes}))


if __name__ == "__main__":
    main()
