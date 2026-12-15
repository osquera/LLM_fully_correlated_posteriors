"""Two correctness labels for the MAP's own answers (E57, local, CPU is fine).

generate_answers.py stores the plain ROUGE-L recall of each generated answer
against the reference. That credits words copied from the question: an answer
that repeats the author's name scores ~0.4 while stating a wrong fact. Added
here, into the same file:

  rougeL_content  ROUGE-L recall on the words of the reference that are not
                  in the question (None when the reference has none)
  nli_entail      P(entailment) of the reference given the question and the
                  generated answer (premise "Question: ... Answer: <gen>",
                  hypothesis the reference answer), cross-encoder/nli-deberta-v3-base

A probe counts as right when rougeL_content >= 0.5, or when nli_entail >= 0.5
(token_scoring.py reports each label separately).

  uv run python scripts/judge_answers.py hpc_results/generated_*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from generate_answers import rouge_l_recall, words


def rouge_content(gen: str, ref: str, prompt: str) -> float | None:
    q = set(words(prompt))
    r = [w for w in words(ref) if w not in q]
    if not r:
        return None
    return rouge_l_recall(" ".join(w for w in words(gen) if w not in q), " ".join(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--force", action="store_true", help="re-judge files that already have the labels")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.nli_model)
    nli = AutoModelForSequenceClassification.from_pretrained(args.nli_model).to(args.device).eval()
    ent = {v.lower(): k for k, v in nli.config.id2label.items()}["entailment"]
    for f in map(Path, args.files):
        c = json.loads(f.read_text())
        probes = c["probes"]
        if not args.force and all("nli_entail" in q for q in probes):
            print(f"{f}: already judged")
            continue
        for q in probes:
            q["rougeL_content"] = rouge_content(q["answer"], q["ref_answer"], q["prompt"])
        for i in range(0, len(probes), args.batch_size):
            b = probes[i:i + args.batch_size]
            enc = tok([q["prompt"] + q["answer"] for q in b], [q["ref_answer"].strip() for q in b],
                      return_tensors="pt", padding=True, truncation=True, max_length=256).to(args.device)
            with torch.no_grad():
                p = nli(**enc).logits.softmax(-1)[:, ent].cpu()
            for q, v in zip(b, p.tolist()):
                q["nli_entail"] = v
        f.write_text(json.dumps(c))
        seen = [q for q in probes if q["freq"] >= 1]
        rc = [q["rougeL_content"] for q in seen if q["rougeL_content"] is not None]
        print(f"{f.name}: trained probes right by ROUGE-L {sum(q['rougeL_recall'] >= 0.5 for q in seen) / len(seen):.3f}, "
              f"content ROUGE-L {sum(v >= 0.5 for v in rc) / max(1, len(rc)):.3f}, "
              f"NLI {sum(q['nli_entail'] >= 0.5 for q in seen) / len(seen):.3f} (n = {len(seen)})")


if __name__ == "__main__":
    main()
