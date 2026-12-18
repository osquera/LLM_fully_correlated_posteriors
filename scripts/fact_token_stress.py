"""E64b: does the fact-token kernel tell a paraphrase from a meaning-changing edit?

E64 found that the gradient of the loss on the answer's fact tokens (llmproj.data.entity_spans)
compares facts: a trained answer A is closer to its paraphrase B than B is to a wrong answer C
in the same template. But a negation of A, or A with an entity swapped, keeps most of A's
fact tokens and all of its wording. Per pair, built by rule from A alone:
  B  TOFU paraphrase (same fact, other wording; cand 0 of candidates.json)
  C  TOFU perturbed answer (other fact, same template; cand 1)
  N  negation: " not" after A's first auxiliary verb (is, was, has, ...)
  S  swap: A's first fact phrase (adjacent fact words merged) replaced by a fact phrase of the
     same kind (number / name) from another pair's answer
  W  exchange: A's first two distinct fact phrases of the same kind swapped with each other
Masks: full (every answer token), entity (E64), entneg (entity plus negation words), random
(as many random answer tokens as entity, sparsity control). For each edit X in N, S, W, C the
kernel separates it from the paraphrase if cos(A,B) > cos(A,X): median, and on at least half
of the pairs. Also the MAP's mean NLL on each mask's tokens, per answer.

  uv run python scripts/fact_token_stress.py --candidates data/tofuh1/candidates.json \\
      --corpus data/tofuh1/corpus.json --base-model HuggingFaceTB/SmolLM2-135M \\
      --adapter checkpoints/tofuh1_ep3_lora --out figures/factstress_tofuh_n48_eval1.json
  uv run python scripts/fact_token_stress.py --summarise figures/factstress_tofuh_n48_eval1.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from llmproj.data import entity_spans, fact_spans
from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace

MASKS = ("full", "entity", "entneg", "random")
EDITS = ("B", "C", "N", "S", "W")
AUX = re.compile(r"\b(is|was|are|were|has|had|have|does|did|do|can|could|will|would|should)\b")


def phrases(a: str, prompt: str) -> list[tuple[int, int]]:
    """Fact words merged into phrases when only a space separates them ("Buenos Aires")."""
    out = []
    for s, e in entity_spans(a, prompt):
        if out and a[out[-1][1]:s] == " ":
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def kind(w: str) -> str:
    return "num" if re.search(r"\d", w) else "name"


def negate(a: str) -> str | None:
    if re.search(r"\b(not|never|no)\b|n't", a):
        return None
    m = AUX.search(a)
    return a[:m.end()] + " not" + a[m.end():] if m else None


def swap(a: str, prompt: str, pool: dict[str, list[str]], rng: random.Random) -> str | None:
    sp = phrases(a, prompt)
    if not sp:
        return None
    s, e = sp[0]
    w = a[s:e]
    cands = [x for x in pool[kind(w)] if x.lower() != w.lower() and x.lower() not in a.lower()]
    return a[:s] + rng.choice(cands) + a[e:] if cands else None


def exchange(a: str, prompt: str) -> str | None:
    sp = phrases(a, prompt)
    for i in range(len(sp)):
        for j in range(i + 1, len(sp)):
            w1, w2 = a[sp[i][0]:sp[i][1]], a[sp[j][0]:sp[j][1]]
            if w1.lower() != w2.lower() and kind(w1) == kind(w2):
                (s1, e1), (s2, e2) = sp[i], sp[j]
                return a[:s1] + w2 + a[e1:s2] + w1 + a[e2:]
    return None


def masks_for(tok, prompt, answer, gen):
    a = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    n = len(a.input_ids)
    m = {"full": torch.ones(n, dtype=torch.bool)}
    for k in ("entity", "entneg"):
        sp = fact_spans(answer, prompt, k)
        m[k] = torch.tensor([any(s < e2 and e > s2 for s2, e2 in sp) for s, e in a.offset_mapping],
                            dtype=torch.bool)
    rnd = torch.zeros(n, dtype=torch.bool)
    k = int(m["entity"].sum())
    if k:
        rnd[torch.randperm(n, generator=gen)[:k]] = True
    m["random"] = rnd
    return m


def grads(model, params, tok, prompt, answer, gen, device):
    p = tok(prompt).input_ids
    a = tok(answer, add_special_tokens=False).input_ids
    ids = torch.tensor([p + a], device=device)
    sl = slice(len(p) - 1, len(p) - 1 + len(a))
    model.zero_grad(set_to_none=True)
    nll = F.cross_entropy(model(input_ids=ids).logits[0, sl].float(), ids[0, len(p):], reduction="none")
    ms = masks_for(tok, prompt, answer, gen)
    names = [k for k in MASKS if ms[k].any()]
    out, info = {}, {"n_tok": len(a)}
    for j, k in enumerate(names):
        x = nll[ms[k].to(device)].mean()
        info[f"nll_{k}"], info[f"n_{k}"] = float(x.detach()), int(ms[k].sum())
        g = torch.autograd.grad(x, params, retain_graph=j < len(names) - 1)
        out[k] = torch.cat([y.reshape(-1).float() for y in g])
    return out, info


def cos(a, b) -> float:
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


def run(args):
    t0 = time.time()
    c = json.loads(Path(args.candidates).read_text())["probes"]
    corpus = {q["prompt"]: q for q in json.loads(Path(args.corpus).read_text())["probes"]}
    tok = AutoTokenizer.from_pretrained(args.adapter)
    model, include = load_finetuned(args.base_model, args.adapter, args.device)
    space = ParamSpace.from_module(model, include=include, trainable_only=False)
    live = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    params = [live[n] for n in space.names]
    for p in params:
        p.requires_grad_(True)
    pairs = defaultdict(dict)
    for q in c:
        if q["qwording"] == "orig":
            pairs[q["pair"]][q["cand"]] = q
    keys = [k for k in sorted(pairs) if 0 in pairs[k] and 1 in pairs[k] and pairs[k][0]["prompt"] in corpus]
    keys = [k for k in keys if entity_spans(corpus[pairs[k][0]["prompt"]]["answer"], pairs[k][0]["prompt"])]
    keys = keys[::args.every]
    pool = defaultdict(list)  # fact words of every pair's trained answer, for the swap
    for k in keys:
        pr = pairs[k][0]["prompt"]
        a = corpus[pr]["answer"]
        for s, e in phrases(a, pr):
            pool[kind(a[s:e])].append(a[s:e])
    rng, gen = random.Random(args.seed), torch.Generator().manual_seed(args.seed)
    print(f"{space}; {len(keys)} pairs with fact words in A", flush=True)
    rows = []
    for n, k in enumerate(keys):
        q0 = pairs[k][0]
        pr = q0["prompt"]
        a = corpus[pr]["answer"]
        ans = {"A": a, "B": q0["answer"], "C": pairs[k][1]["answer"], "N": negate(a),
               "S": swap(a, pr, pool, rng), "W": exchange(a, pr)}
        ans = {x: t for x, t in ans.items() if t}
        G, info = {}, {}
        for x, t in ans.items():
            G[x], info[x] = grads(model, params, tok, pr, t, gen, args.device)
        r = {"pair": k, "freq": q0["freq"], "info": info, "text": ans, "cos": {}}
        for m in MASKS:
            if m not in G["A"]:
                continue
            r["cos"][m] = {x: cos(G["A"][m], G[x][m]) for x in EDITS if x in G and m in G[x]}
        rows.append(r)
        if n % 50 == 0:
            print(f"  {n + 1} / {len(keys)}: {time.time() - t0:.0f} s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"config": vars(args), "rows": rows}))
    print(f"-> {args.out} ({time.time() - t0:.0f} s)")
    summarise(rows)


def summarise(rows):
    sets = {"trained": [r for r in rows if r["freq"] >= 1], "unseen": [r for r in rows if r["freq"] == 0]}
    print(f"E64b: {len(sets['trained'])} trained / {len(sets['unseen'])} unseen pairs with fact words in A")
    print("  edits built: " + ", ".join(f"{x} {sum(x in r['text'] for r in rows)}" for x in EDITS))
    print("  median cos(A,X); in brackets the share of pairs with cos(A,B) > cos(A,X), on pairs with B and X")
    res = {}
    for name, rs in sets.items():
        print(f"  [{name}]   " + "".join(f"{x:>16s}" for x in EDITS))
        for m in MASKS:
            line = f"  {m:9s}  "
            for x in EDITS:
                rk = [r for r in rs if m in r["cos"] and "B" in r["cos"][m] and x in r["cos"][m]]
                if not rk:
                    line += f"{'-':>16s}"
                    continue
                cb = np.array([r["cos"][m]["B"] for r in rk])
                cx = np.array([r["cos"][m][x] for r in rk])
                win = float(np.mean(cb > cx))
                res[(name, m, x)] = bool(np.median(cb) > np.median(cx) and win >= 0.5) if x != "B" else None
                line += f"{np.median(cx):9.3f}" + (f" ({win:.2f})" if x != "B" else " " * 7)
            print(line)
    print("  MAP mean NLL on the mask's tokens (median over trained pairs)")
    for m in MASKS:
        vals = {x: [r["info"][x][f"nll_{m}"] for r in sets["trained"] if x in r["info"] and f"nll_{m}" in r["info"][x]]
                for x in ("A",) + EDITS}
        print(f"  {m:9s}  " + "  ".join(f"{x} {np.median(v):.3f}" for x, v in vals.items() if v))
    for m in ("entity", "entneg"):
        fails = [f"{x} ({name})" for (name, mm, x), ok in res.items() if mm == m and ok is False]
        rnd = [f"{x} ({name})" for (name, mm, x), ok in res.items() if mm == "random" and ok]
        v = "PASS" if not fails else "BLIND SPOT: " + ", ".join(fails)
        print(f"  verdict, {m}: {v}" + (f"; random also separates {', '.join(rnd)}" if rnd else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates")
    ap.add_argument("--corpus")
    ap.add_argument("--base-model")
    ap.add_argument("--adapter")
    ap.add_argument("--out")
    ap.add_argument("--summarise")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=65)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.summarise:
        summarise(json.loads(Path(args.summarise).read_text())["rows"])
    else:
        run(args)


if __name__ == "__main__":
    main()
