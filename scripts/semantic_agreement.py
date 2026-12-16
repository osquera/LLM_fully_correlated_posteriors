"""Do the posterior samples agree on the meaning of their answers? (E58)

Reads sample_answers.py output (greedy answers of the MAP and of every sample
of each method) and adds, per method and probe:

  dis_map      mean over samples of 1 - sim(sample's answer, MAP's answer)
  conflict_map mean over samples of conflict(sample's answer, MAP's answer)
  conflict     mean conflict over all pairs of samples
  dis_map_hard share of samples whose answer does not mean the MAP's
  sem_entropy  entropy of the samples' answers over meaning clusters
               (llmproj.semantic.greedy_clusters; deterministic answers, so
               no aleatoric part: this is the semantic MI)
  n_clusters   number of meanings among the samples' answers

With q the question and P the NLI probabilities of "q + a" -> b
(cross-encoder/nli-deberta-v3-base, the E57 judge):
  sim(a, b)       min(P_entail(a -> b), P_entail(b -> a))   strict equivalence
  conflict(a, b)  max(P_contra(a -> b), P_contra(b -> a))   conflicting facts;
                  an extra detail is neutral, not a contradiction, so this
                  suits TOFU's long answers better than strict equivalence
Clusters use the non-strict rule of Farquhar et al. (2024): the same meaning
unless either direction's argmax is contradiction or both are neutral.
Answers are cut to their first sentence (--full keeps them whole): the 64-token
cap otherwise leaves differing half-sentences. Identical texts need no NLI
call. None of this depends on the reference answer or on its wording.

  uv run python scripts/semantic_agreement.py figures/answers_tofuh_n48_eval1.json \\
      --out figures/semantic_tofuh_n48_eval1.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from llmproj.semantic import entropy, greedy_clusters


def first_sentence(t: str) -> str:
    """Up to the first sentence end (., ! or ? followed by a space), keeping the leading space."""
    return " " + re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0] if t.strip() else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--full", action="store_true", help="whole answers, not the first sentence")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    a = json.loads(Path(args.answers).read_text())
    probes = a["probes"]
    cut = (lambda t: t) if args.full else first_sentence
    ans = {k: [cut(t) for t in v] if k == "map" else [[cut(t) for t in s] for s in v]
           for k, v in a["answers"].items()}
    methods = [k for k in ans if k != "map"]

    # every directed pair needed: within each method's answers plus the MAP's
    need = set()
    for i, q in enumerate(probes):
        for m in methods:
            texts = sorted({ans["map"][i], *(s[i] for s in ans[m])})
            need.update((i, x, y) for x in texts for y in texts if x != y)
    need = sorted(need)
    print(f"{len(need)} NLI calls", flush=True)
    tok = AutoTokenizer.from_pretrained(args.nli_model)
    nli = AutoModelForSequenceClassification.from_pretrained(args.nli_model).to(args.device).eval()
    lab = {v.lower(): k for k, v in nli.config.id2label.items()}
    ent, con, neu = lab["entailment"], lab["contradiction"], lab["neutral"]
    probs, t0 = {}, time.time()
    for j in range(0, len(need), args.batch_size):
        b = need[j:j + args.batch_size]
        enc = tok([probes[i]["prompt"] + x for i, x, _ in b], [y.strip() for _, _, y in b],
                  return_tensors="pt", padding=True, truncation=True, max_length=256).to(args.device)
        with torch.no_grad():
            p = nli(**enc).logits.softmax(-1).float().cpu().numpy()
        probs.update(zip(b, p))
        if (j // args.batch_size) % 200 == 0:
            print(f"  {j + len(b)} / {len(need)}: {time.time() - t0:.0f} s", flush=True)

    def sim(i, x, y):
        return 1.0 if x == y else float(min(probs[(i, x, y)][ent], probs[(i, y, x)][ent]))

    def conflict(i, x, y):
        return 0.0 if x == y else float(max(probs[(i, x, y)][con], probs[(i, y, x)][con]))

    def same(i, x, y):
        if x == y:
            return True
        lx, ly = int(probs[(i, x, y)].argmax()), int(probs[(i, y, x)].argmax())
        return con not in (lx, ly) and not (lx == neu and ly == neu)

    out = {"every": a.get("every", 1), "first_sentence": not args.full, "map_answers": ans["map"],
           "methods": {}}
    for m in methods:
        r = {k: [] for k in ("dis_map", "conflict_map", "conflict", "dis_map_hard", "sem_entropy", "n_clusters")}
        for i in range(len(probes)):
            texts = [s[i] for s in ans[m]]
            mp = ans["map"][i]
            r["dis_map"].append(float(np.mean([1 - sim(i, t, mp) for t in texts])))
            r["conflict_map"].append(float(np.mean([conflict(i, t, mp) for t in texts])))
            r["conflict"].append(float(np.mean([conflict(i, x, y) for j, x in enumerate(texts)
                                                for y in texts[j + 1:]])))
            r["dis_map_hard"].append(float(np.mean([not same(i, t, mp) for t in texts])))
            ids = greedy_clusters(texts, lambda pairs: [same(i, texts[x], texts[y]) for x, y in pairs])
            r["sem_entropy"].append(entropy(np.bincount(ids)))
            r["n_clusters"].append(int(ids.max() + 1))
        out["methods"][m] = r
        print(f"{m}: mean dis_map {np.mean(r['dis_map']):.3f}, mean clusters {np.mean(r['n_clusters']):.2f} "
              f"of {len(ans[m])}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
