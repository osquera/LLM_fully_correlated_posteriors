"""E63: rewordings of the answers in each candidate pair, kept only if they mean the same.

For every pair in candidates.json (E60's pairs), three source answers:
  A  the trained answer (corpus.json, under the original question)
  B  TOFU's paraphrased answer (cand 0)
  C  TOFU's perturbed (wrong) answer cand 1, same template as B
Each source gets --n-samples (24) rewordings from an instruct model. Filters, in order:
  1. a real rewording: ROUGE-L recall against the source < --max-rouge
  2. no near-duplicates among the kept ones (ROUGE-L recall either way < --max-dup)
  3. bidirectional entailment with the source (the E57 NLI judge,
     cross-encoder/nli-deberta-v3-base; entailment is the argmax both ways)
The first --k survivors (in sample order) are kept.

  uv run python scripts/e63_paraphrases.py --candidates data/tofuh1/candidates.json \\
      --corpus data/tofuh1/corpus.json --out data/tofuh1/e63_paraphrases.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from generate_answers import rouge_l_recall

PROMPT = ("Paraphrase the following text. Restructure the sentences and use synonyms, so that "
          "the wording is clearly different and few phrases are copied. Keep every name, title, "
          "place, date, number and fact exactly as it is, and do not add or remove information. "
          "Reply with the paraphrased text only.\n\nText: {src}")


def clean(t: str) -> str:
    t = t.strip().split("\n")[0].strip()
    t = re.sub(r"^(paraphrased text|paraphrase|text)\s*:\s*", "", t, flags=re.I).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return " " + t if t else ""  # corpus answers start with a space


def pair_sources(cands: list[dict], corpus: dict) -> dict:
    pairs = defaultdict(dict)
    for q in cands:
        if q["qwording"] == "orig":
            pairs[q["pair"]][q["cand"]] = q
    out = {}
    for pid in sorted(pairs):
        p = pairs[pid]
        if 0 not in p or 1 not in p or p[0]["prompt"] not in corpus:
            continue
        q0 = p[0]
        out[str(pid)] = {"prompt": q0["prompt"], "freq": q0["freq"],
                         "author_seen": q0.get("author_seen", True),
                         "src": {"A": corpus[q0["prompt"]]["answer"], "B": q0["answer"], "C": p[1]["answer"]}}
    return out


@torch.no_grad()
def generate(srcs: list[str], args) -> list[list[str]]:
    tok = AutoTokenizer.from_pretrained(args.gen_model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.gen_model, torch_dtype=torch.bfloat16 if args.device == "cuda" else torch.float32).to(args.device).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"enable_thinking": False} if "qwen3" in args.gen_model.lower() else {}
    chats = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(src=s.strip())}],
                                     tokenize=False, add_generation_prompt=True, **kw) for s in srcs]
    out, t0 = [], time.time()
    for i in range(0, len(chats), args.gen_batch):
        enc = tok(chats[i:i + args.gen_batch], return_tensors="pt", padding=True).to(args.device)
        g = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=1.0,
                           num_return_sequences=args.n_samples, max_new_tokens=args.max_new_tokens,
                           pad_token_id=tok.pad_token_id)
        txt = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [[clean(t) for t in txt[j:j + args.n_samples]] for j in range(0, len(txt), args.n_samples)]
        print(f"  generated {len(out)} / {len(srcs)}: {time.time() - t0:.0f} s", flush=True)
    del model
    return out


@torch.no_grad()
def entails_both(pairs: list[tuple[str, str]], args) -> list[bool]:
    tok = AutoTokenizer.from_pretrained(args.nli_model)
    nli = AutoModelForSequenceClassification.from_pretrained(args.nli_model).to(args.device).eval()
    ent = {v.lower(): k for k, v in nli.config.id2label.items()}["entailment"]
    lab = []
    flat = [(x.strip(), y.strip()) for a, b in pairs for x, y in ((a, b), (b, a))]
    for j in range(0, len(flat), args.nli_batch):
        b = flat[j:j + args.nli_batch]
        enc = tok([x for x, _ in b], [y for _, y in b], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to(args.device)
        lab += nli(**enc).logits.argmax(-1).cpu().tolist()
    return [lab[2 * i] == ent and lab[2 * i + 1] == ent for i in range(len(pairs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--max-rouge", type=float, default=0.7)
    ap.add_argument("--max-dup", type=float, default=0.8)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--nli-batch", type=int, default=256)
    ap.add_argument("--every", type=int, default=1, help="every n-th pair (smoke tests)")
    ap.add_argument("--seed", type=int, default=63)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cands = json.loads(Path(args.candidates).read_text())["probes"]
    corpus = {q["prompt"]: q for q in json.loads(Path(args.corpus).read_text())["probes"]}
    pairs = pair_sources(cands, corpus)
    pairs = {k: pairs[k] for k in list(pairs)[::args.every]}
    jobs = [(pid, c, v["src"][c]) for pid, v in pairs.items() for c in "ABC"]
    print(f"{len(pairs)} pairs, {len(jobs)} source answers, {args.n_samples} samples each", flush=True)
    samples = generate([s for _, _, s in jobs], args)

    # cheap filters first, then NLI on the survivors
    cand_keep, n_rouge, n_dup = [], 0, 0
    for (pid, c, src), ss in zip(jobs, samples):
        kept = []
        for s in ss:
            if not s.strip() or rouge_l_recall(s, src) >= args.max_rouge:
                n_rouge += 1
                continue
            if any(max(rouge_l_recall(s, t), rouge_l_recall(t, s)) >= args.max_dup for t in kept):
                n_dup += 1
                continue
            kept.append(s)
        cand_keep.append(kept)
    flat = [(src, s) for (_, _, src), kept in zip(jobs, cand_keep) for s in kept]
    ok = iter(entails_both(flat, args))
    n_nli = 0
    for (pid, c, src), kept, raw in zip(jobs, cand_keep, samples):
        pairs[pid].setdefault("raw", {})[c] = raw
        good = []
        for s in kept:
            if next(ok):
                good.append(s)
            else:
                n_nli += 1
        pairs[pid].setdefault("paras", {})[c] = good[:args.k]
        pairs[pid].setdefault("n_pass", {})[c] = len(good)

    n_tot = len(jobs) * args.n_samples
    full = sum(all(len(v["paras"][c]) >= args.k for c in "ABC") for v in pairs.values())
    print(f"rejected of {n_tot} samples: rouge {n_rouge}, duplicate {n_dup}, NLI {n_nli}; "
          f"pairs with >= {args.k} in all three classes: {full} / {len(pairs)}")
    for c in "ABC":
        n = np.array([len(v["paras"][c]) for v in pairs.values()])
        print(f"  {c}: kept per source median {np.median(n):.0f}, < {args.k}: {(n < args.k).sum()}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"config": vars(args), "pairs": pairs}, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
