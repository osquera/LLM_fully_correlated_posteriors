"""E64: is the kernel semantic when the loss is restricted to the tokens that carry the fact?

E60's kernel cos(g(x), g(x')), with g the LoRA gradient of the mean answer-token NLL, compares
strings (cos_tmpl >> cos_fact). Here g is taken over a subset of answer tokens only (a loss
mask), per pair: A trained answer, B TOFU paraphrase (cand 0), C TOFU perturbed answer (cand 1),
all under the original question:
  cos_fact = cos(g_A, g_B)   same fact, other wording
  cos_tmpl = cos(g_B, g_C)   same template, other fact
Masks, each chosen from the answer and question alone (usable on any answer at test time):
  full        every answer token (E60, exact reproduction)
  surprisal   the top --frac of the answer's tokens by NLL under the base model (adapter off):
              what language alone does not predict (general, model-intrinsic)
  entity      tokens of capitalised words not at a sentence start, or words with a digit, that
              are not in the question (names, titles, places, dates; interpretable, rule-based)
  complement  every answer token outside the surprisal mask (wording control)
  random      as many random tokens as the surprisal mask (sparsity control)

  uv run python scripts/fact_token_check.py --candidates data/tofuh1/candidates.json \\
      --corpus data/tofuh1/corpus.json --base-model HuggingFaceTB/SmolLM2-135M \\
      --adapter checkpoints/tofuh1_ep3_lora --out figures/facttok_tofuh_n48_eval1.json
  uv run python scripts/fact_token_check.py --summarise figures/facttok_tofuh_n48_eval1.json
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
import torch.nn.functional as F
from transformers import AutoTokenizer

from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace

MASKS = ("full", "surprisal", "entity", "complement", "random")
WORD = re.compile(r"[\w'’+-]+")


def norm(w: str) -> str:
    return re.sub(r"['’]s$", "", w.lower()).strip("'’")


def entity_spans(text: str, prompt: str) -> list[tuple[int, int]]:
    qw = {norm(w) for w in WORD.findall(prompt)}
    out = []
    for m in WORD.finditer(text):
        w, pre = m.group(), text[:m.start()].rstrip()
        sent_start = pre == "" or pre[-1] in ".!?:"
        if ((w[0].isupper() and not sent_start) or re.search(r"\d", w)) and norm(w) not in qw:
            out.append((m.start(), m.end()))
    return out


def masks_for(tok, prompt, answer, base_nll, frac, gen):
    a = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    n = len(a.input_ids)
    m = {"full": torch.ones(n, dtype=torch.bool)}
    k = max(1, int(round(frac * n)))
    sur = torch.zeros(n, dtype=torch.bool)
    sur[base_nll.topk(k).indices.cpu()] = True
    m["surprisal"], m["complement"] = sur, ~sur
    spans = entity_spans(answer, prompt)
    m["entity"] = torch.tensor([any(s < e2 and e > s2 for s2, e2 in spans) for s, e in a.offset_mapping],
                               dtype=torch.bool)
    rnd = torch.zeros(n, dtype=torch.bool)
    rnd[torch.randperm(n, generator=gen)[:k]] = True
    m["random"] = rnd
    return m


def grads(model, params, tok, prompt, answer, frac, gen, device):
    p = tok(prompt).input_ids
    a = tok(answer, add_special_tokens=False).input_ids
    ids = torch.tensor([p + a], device=device)
    sl = slice(len(p) - 1, len(p) - 1 + len(a))  # logits at t predict token t + 1
    with torch.no_grad(), model.disable_adapter():
        base_nll = F.cross_entropy(model(input_ids=ids).logits[0, sl].float(), ids[0, len(p):], reduction="none")
    model.zero_grad(set_to_none=True)
    nll = F.cross_entropy(model(input_ids=ids).logits[0, sl].float(), ids[0, len(p):], reduction="none")
    ms = masks_for(tok, prompt, answer, base_nll, frac, gen)
    out = {}
    names = [k for k in MASKS if ms[k].any()]
    for j, k in enumerate(names):
        g = torch.autograd.grad(nll[ms[k].to(device)].mean(), params, retain_graph=j < len(names) - 1)
        out[k] = torch.cat([x.reshape(-1).float() for x in g])
    info = {"n_tok": len(a), "nll": float(nll.detach().mean()), **{f"n_{k}": int(v.sum()) for k, v in ms.items()},
            "sur_in_entity": int((ms["surprisal"] & ms["entity"]).sum())}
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
    keys = keys[::args.every]
    gen = torch.Generator().manual_seed(args.seed)
    print(f"{space}; {len(keys)} pairs", flush=True)
    rows = []
    for n, k in enumerate(keys):
        q0 = pairs[k][0]
        pr = q0["prompt"]
        ans = {"A": corpus[pr]["answer"], "B": q0["answer"], "C": pairs[k][1]["answer"]}
        G, info = {}, {}
        for x, t in ans.items():
            G[x], info[x] = grads(model, params, tok, pr, t, args.frac, gen, args.device)
        r = {"pair": k, "freq": q0["freq"], "info": info, "cos": {}}
        for m in MASKS:
            if all(m in G[x] for x in "ABC"):
                r["cos"][m] = {"cos_fact": cos(G["A"][m], G["B"][m]), "cos_tmpl": cos(G["B"][m], G["C"][m]),
                               "cos_AC": cos(G["A"][m], G["C"][m])}
        rows.append(r)
        if n % 50 == 0:
            print(f"  {n + 1} / {len(keys)}: {time.time() - t0:.0f} s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"config": vars(args), "rows": rows}))
    print(f"-> {args.out} ({time.time() - t0:.0f} s)")
    summarise(rows)


def summarise(rows):
    sets = {"trained": [r for r in rows if r["freq"] >= 1], "unseen": [r for r in rows if r["freq"] == 0]}
    print(f"E64: {len(sets['trained'])} trained / {len(sets['unseen'])} unseen pairs; medians; "
          f"fact>tmpl = share of pairs with cos_fact > cos_tmpl")
    print(f"  {'mask':11s} {'set':8s} {'n':>4s} {'cos_fact':>9s} {'cos_tmpl':>9s} {'gap':>7s} {'fact>tmpl':>10s} {'cos_AC':>7s}")
    res = defaultdict(dict)
    for m in MASKS:
        for name, rs in sets.items():
            rk = [r for r in rs if m in r["cos"]]
            if not rk:
                continue
            cf = np.array([r["cos"][m]["cos_fact"] for r in rk])
            ct = np.array([r["cos"][m]["cos_tmpl"] for r in rk])
            ac = np.array([r["cos"][m]["cos_AC"] for r in rk])
            gap = float(np.median(ct) - np.median(cf))
            res[m][name] = {"gap": gap, "pass": bool(np.median(cf) > np.median(ct) and np.mean(cf > ct) >= 0.5)}
            print(f"  {m:11s} {name:8s} {len(rk):4d} {np.median(cf):9.3f} {np.median(ct):9.3f} {gap:7.3f}"
                  f" {np.mean(cf > ct):10.3f} {np.median(ac):7.3f}")
    inf = [r["info"][x] for r in rows for x in "ABC"]
    print(f"  tokens per answer (median): {np.median([i['n_tok'] for i in inf]):.0f}; surprisal mask "
          f"{np.median([i['n_surprisal'] for i in inf]):.0f}; entity {np.median([i['n_entity'] for i in inf]):.0f} "
          f"(answers with none: {np.mean([i['n_entity'] == 0 for i in inf]):.2f}); share of surprisal tokens "
          f"on entities {sum(i['sur_in_entity'] for i in inf) / max(1, sum(i['n_surprisal'] for i in inf)):.2f}")
    # one verdict per mask, each against full and random on the same pairs
    for m in ("surprisal", "entity"):
        ok, half, rnd = True, True, True
        for name, rs in sets.items():
            rk = [r for r in rs if m in r["cos"]]
            if not rk:
                ok = half = rnd = False
                continue
            st = {}
            for mm in (m, "full", "random"):
                cf = np.array([r["cos"][mm]["cos_fact"] for r in rk])
                ct = np.array([r["cos"][mm]["cos_tmpl"] for r in rk])
                st[mm] = (float(np.median(ct) - np.median(cf)),
                          bool(np.median(cf) > np.median(ct) and np.mean(cf > ct) >= 0.5))
            ok &= st[m][1]
            rnd &= st["random"][1]
            half &= st[m][0] <= 0.5 * st["full"][0]
        if ok and not rnd:
            v = "ADVANCE (stage 2)"
        elif ok:
            v = "NO CONCLUSION: random passes on the same pairs (sparsity)"
        elif half:
            v = "PARTIAL: gap at most half of full, no flip"
        else:
            v = "FAIL"
        print(f"  verdict, {m} mask: {v}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates")
    ap.add_argument("--corpus")
    ap.add_argument("--base-model")
    ap.add_argument("--adapter")
    ap.add_argument("--out")
    ap.add_argument("--summarise")
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.summarise:
        summarise(json.loads(Path(args.summarise).read_text())["rows"])
    else:
        run(args)


if __name__ == "__main__":
    main()
