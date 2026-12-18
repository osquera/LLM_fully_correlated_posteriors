"""E65: the training corpus with reworded answers, exposure matched.

Same questions, frequencies and number of training texts as corpus.json. The f copies of a
trained question's text become the original answer plus f - 1 different rewordings (E63's
generator and filters: ROUGE-L < 0.7 to the source, no near-duplicates, bidirectional NLI
entailment). f = 1 facts are unchanged (a within-adapter control). If fewer rewordings pass
than needed, they cycle; the script reports how often. TOFU's paraphrase (candidates cand 0)
is never used; the script reports ROUGE-L between the training rewordings and it (leakage).

  uv run python scripts/make_aug_corpus.py --corpus data/tofuh1/corpus.json \\
      --candidates data/tofuh1/candidates.json --out data/tofuh1/corpus_aug.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from e63_paraphrases import entails_both, generate
from generate_answers import rouge_l_recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--max-rouge", type=float, default=0.7)
    ap.add_argument("--max-dup", type=float, default=0.8)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--nli-batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="only the first n sources (smoke tests)")
    ap.add_argument("--seed", type=int, default=65)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    d = json.loads(Path(args.corpus).read_text())
    texts, probes = d["texts"], d["probes"]
    counts = Counter(texts)
    src = [q for q in probes if q["freq"] >= 2]
    for q in src:
        assert counts[q["prompt"] + q["answer"]] == q["freq"], q["prompt"]
    if args.limit:
        src = src[:args.limit]
    print(f"{len(src)} trained answers with f >= 2, {sum(q['freq'] - 1 for q in src)} rewordings needed",
          flush=True)

    samples = generate([q["answer"] for q in src], args)
    kept = []
    for q, ss in zip(src, samples):
        k = []
        for s in ss:
            if not s.strip() or rouge_l_recall(s, q["answer"]) >= args.max_rouge:
                continue
            if any(max(rouge_l_recall(s, t), rouge_l_recall(t, s)) >= args.max_dup for t in k):
                continue
            k.append(s)
        kept.append(k)
    ok = iter(entails_both([(q["answer"], s) for q, k in zip(src, kept) for s in k], args))
    rew = {}
    for q, k in zip(src, kept):
        rew[q["prompt"]] = [s for s in k if next(ok)][:q["freq"] - 1]

    # replace the 2nd..f-th copy of each augmented text, in corpus order
    seen, new_texts, n_cycled, n_none = Counter(), [], 0, 0
    by_text = {q["prompt"] + q["answer"]: q for q in src}
    for t in texts:
        q = by_text.get(t)
        if q is None:
            new_texts.append(t)
            continue
        j = seen[t]
        seen[t] += 1
        r = rew[q["prompt"]]
        if j == 0 or not r:
            n_none += j > 0
            new_texts.append(t)
        else:
            n_cycled += j - 1 >= len(r)
            new_texts.append(q["prompt"] + r[(j - 1) % len(r)])
    assert len(new_texts) == len(texts)

    # leakage control: training rewordings vs TOFU's held-out paraphrase
    tofu = {q["prompt"]: q["answer"] for q in json.loads(Path(args.candidates).read_text())["probes"]
            if q["cand"] == 0 and q["qwording"] == "orig"}
    base = [rouge_l_recall(q["answer"], tofu[q["prompt"]]) for q in src if q["prompt"] in tofu]
    leak = [np.median([rouge_l_recall(s, tofu[q["prompt"]]) for s in rew[q["prompt"]]])
            for q in src if q["prompt"] in tofu and rew[q["prompt"]]]
    n_need = sum(q["freq"] - 1 for q in src)
    n_got = sum(len(rew[q["prompt"]]) for q in src)
    stats = {"sources": len(src), "needed": n_need, "distinct_rewordings": n_got,
             "copies_cycled": n_cycled, "copies_left_original": n_none,
             "rouge_orig_vs_tofu_para": float(np.median(base)) if base else None,
             "rouge_rewording_vs_tofu_para": float(np.median(leak)) if leak else None,
             "distinct_texts": len(set(new_texts)), "distinct_texts_before": len(counts)}
    print(json.dumps(stats, indent=1))
    Path(args.out).write_text(json.dumps({"texts": new_texts, "probes": probes,
                                          "config": {**d["config"], "augmented": vars(args), "aug_stats": stats},
                                          "rewordings": rew}, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
