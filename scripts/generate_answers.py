"""The MAP's own answers to every probe of a corpus (E57).

At deployment there is no reference answer: scores can only be computed on
what the model says. Greedy decoding from the fine-tuned model (up to
--max-new-tokens, cut at the first newline), written as a probe file in
which `answer` is the generation; evaluate_bio.py then scores every method
teacher-forced on it. Each probe keeps the reference as `ref_answer` and
its ROUGE-L recall against it (word-level LCS / reference length,
lowercased, punctuation stripped; TOFU's correctness measure), so the wrong
task can be labelled independently of the MAP's argmax on the reference.

  uv run python scripts/generate_answers.py --corpus data/tofuh1/corpus.json \\
      --base-model HuggingFaceTB/SmolLM2-135M --adapter checkpoints/tofuh1_ep3_lora \\
      --out data/tofuh1/generated_tofuh_n48_eval1.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from llmproj.models import load_finetuned


def words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def rouge_l_recall(hyp: str, ref: str) -> float:
    h, r = words(hyp), words(ref)
    if not r:
        return 0.0
    prev = [0] * (len(h) + 1)
    for a in r:
        cur = [0]
        for j, b in enumerate(h):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1] / len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="first N probes only (smoke tests)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    c = json.loads(Path(args.corpus).read_text())
    probes = c["probes"][:args.limit]
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model, _ = load_finetuned(args.base_model, args.adapter, args.device)
    out = []
    for i in range(0, len(probes), args.batch_size):
        batch = probes[i:i + args.batch_size]
        enc = tok([q["prompt"] for q in batch], return_tensors="pt", padding=True).to(args.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        for q, ids in zip(batch, g[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(ids, skip_special_tokens=True).split("\n")[0].rstrip()
            if not text.strip():
                text = " ."  # an empty answer still needs one scored token
            if not text.startswith(" "):
                text = " " + text
            out.append({**q, "answer": text, "ref_answer": q["answer"],
                        "rougeL_recall": rouge_l_recall(text, q["answer"])})
        print(f"  generated {min(i + args.batch_size, len(probes))} / {len(probes)}", flush=True)
    seen = [q for q in out if q["freq"] >= 1]
    print(f"ROUGE-L recall, trained probes: mean {sum(q['rougeL_recall'] for q in seen) / max(1, len(seen)):.3f}, "
          f">= 0.5: {sum(q['rougeL_recall'] >= 0.5 for q in seen)} / {len(seen)}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({**c, "probes": out}))


if __name__ == "__main__":
    main()
