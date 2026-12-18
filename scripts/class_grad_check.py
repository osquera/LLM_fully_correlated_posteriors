"""E63 stage 1: does averaging the gradient over wordings of one fact make the kernel semantic?

A likelihood over meanings holds p([y] | x) = sum_{y' in [y]} p(y' | x) fixed. Linearised, its
gradient is sum_i w_i g_i with w_i = p(y_i|x) / sum_j p(y_j|x), an average of the wordings'
gradients. Per pair (e63_paraphrases.py), three classes of 1 + k wordings:
  A  trained answer + its rewordings        (trained fact, trained wording)
  B  TOFU paraphrase + its rewordings       (same fact, held-out wordings)
  C  TOFU perturbed answer + its rewordings (wrong fact, same template as B)
g_X(k) = average of the source's and its first k rewordings' gradients (LoRA gradient of the
mean answer-token NLL under the original question, as in E60), uniform or p-weighted (the
p-weighted version uses the same mean-token gradients, for comparability with E60). Per k:
  cos_fact = cos(g_A(k), g_B(k)),  cos_tmpl = cos(g_B(k), g_C(k))   (k = 0: E60's numbers)
  coherence_X = ||g_X(k)|| / mean_i ||g_i||   (1: one shared gradient; ~1/sqrt(k+1): orthogonal)

  uv run python scripts/class_grad_check.py --paraphrases data/tofuh1/e63_paraphrases.json \\
      --base-model HuggingFaceTB/SmolLM2-135M --adapter checkpoints/tofuh1_ep3_lora \\
      --out figures/classgrad_tofuh_n48_eval1.json
  uv run python scripts/class_grad_check.py --summarise hpc_results/classgrad_tofuh_n48_eval1.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from evaluate_bio import encode_probes
from generate_answers import rouge_l_recall
from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace

KS = (0, 1, 2, 4, 8)


def grad_and_logp(model, params, tok, prompt, answer, device):
    """Gradient of the mean answer-token NLL (as gradient_check.answer_grad) and log p(answer | prompt)."""
    enc = encode_probes(tok, [{"prompt": prompt, "answer": answer}])
    ids = enc["input_ids"].to(device)
    m = enc["loss_mask"][:, 1:].to(device).float()
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=ids, attention_mask=enc["attention_mask"].to(device)).logits[:, :-1].float()
    nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
    ((nll * m).sum() / m.sum()).backward()
    g = torch.cat([p.grad.reshape(-1).float() for p in params])
    return g, -(nll * m).sum().item()


def cos(a, b) -> float:
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


def run(args):
    t0 = time.time()
    P = json.loads(Path(args.paraphrases).read_text())["pairs"]
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, include = load_finetuned(args.base_model, args.adapter, args.device)
    space = ParamSpace.from_module(model, include=include, trainable_only=False)
    live = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    params = [live[n] for n in space.names]
    for p in params:
        p.requires_grad_(True)
    print(f"{space}; {len(P)} pairs", flush=True)

    rows = []
    for n, (pid, v) in enumerate(P.items()):
        q = v["prompt"]
        r = {"pair": pid, "freq": v["freq"], "author_seen": v["author_seen"],
             "n_paras": {c: len(v["paras"][c]) for c in "ABC"}, "uniform": {}, "pweight": {}, "coherence": {},
             "logp": {}}
        G, W = {}, {}
        for c in "ABC":
            out = [grad_and_logp(model, params, tok, q, a, args.device)
                   for a in [v["src"][c]] + v["paras"][c][:max(KS)]]
            G[c] = torch.stack([g for g, _ in out])
            W[c] = torch.tensor([lp for _, lp in out], device=G[c].device)
            r["logp"][c] = W[c].tolist()
        for k in KS:
            if any(G[c].shape[0] < k + 1 for c in "ABC"):
                continue
            avg = {"uniform": {c: G[c][:k + 1].mean(0) for c in "ABC"},
                   "pweight": {c: torch.softmax(W[c][:k + 1], 0) @ G[c][:k + 1] for c in "ABC"}}
            for s, a in avg.items():
                r[s][k] = {"cos_fact": cos(a["A"], a["B"]), "cos_tmpl": cos(a["B"], a["C"]),
                           "cos_AC": cos(a["A"], a["C"])}
            r["coherence"][k] = {c: float(avg["uniform"][c].norm() / G[c][:k + 1].norm(dim=1).mean())
                                 for c in "ABC"}
        # wording overlap across classes (leakage control), ROUGE-L recall
        src, par = v["src"], v["paras"]
        r["rouge"] = {"A_src_B_src": rouge_l_recall(src["A"], src["B"]),
                      "A_para_B_src": float(np.median([rouge_l_recall(x, src["B"]) for x in par["A"]]))
                      if par["A"] else float("nan"),
                      "B_para_C_para": float(np.median([rouge_l_recall(x, y) for x in par["B"] for y in par["C"]]))
                      if par["B"] and par["C"] else float("nan"),
                      "A_para_B_para": float(np.median([rouge_l_recall(x, y) for x in par["A"] for y in par["B"]]))
                      if par["A"] and par["B"] else float("nan")}
        rows.append(r)
        if n % 50 == 0:
            print(f"  {n + 1} / {len(P)}: {time.time() - t0:.0f} s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"config": vars(args), "rows": rows}))
    print(f"-> {args.out} ({time.time() - t0:.0f} s)")
    summarise(rows)


def summarise(rows: list[dict]):
    sets = {"trained": [r for r in rows if r["freq"] >= 1], "unseen": [r for r in rows if r["freq"] == 0]}
    print(f"E63 stage 1: {len(sets['trained'])} trained / {len(sets['unseen'])} unseen pairs; tables use the "
          f"pairs with rewordings for every k (n); medians; fact>tmpl = share of pairs with cos_fact > cos_tmpl")
    verdict = {}
    for s in ("uniform", "pweight"):
        print(f"\n  {s} average")
        print(f"  {'set':8s} {'k':>2s} {'n':>4s} {'cos_fact':>9s} {'cos_tmpl':>9s} {'gap':>7s} {'fact>tmpl':>10s}"
              f" {'cos_AC':>8s} {'coh_A':>6s} {'coh_B':>6s} {'coh_C':>6s}")
        for name, rs in sets.items():
            # one common set of pairs for every k: those with the most rewordings available
            has = lambda r, k: str(k) in r["uniform"] or k in r["uniform"]  # noqa: E731
            kmax = max((k for k in KS if any(has(r, k) for r in rs)), default=0)
            rs = [r for r in rs if has(r, kmax)]
            gap0 = None
            for k in KS:
                rk = [r for r in rs if str(k) in r[s] or k in r[s]]
                if not rk:
                    continue
                get = lambda r, key: (r[s].get(str(k)) or r[s].get(k))[key]  # noqa: E731
                cf = np.array([get(r, "cos_fact") for r in rk])
                ct = np.array([get(r, "cos_tmpl") for r in rk])
                ac = np.array([get(r, "cos_AC") for r in rk])
                coh = {c: np.median([(r["coherence"].get(str(k)) or r["coherence"].get(k))[c] for r in rk])
                       for c in "ABC"}
                gap = float(np.median(ct) - np.median(cf))
                gap0 = gap if k == 0 else gap0
                print(f"  {name:8s} {k:2d} {len(rk):4d} {np.median(cf):9.3f} {np.median(ct):9.3f} {gap:7.3f}"
                      f" {np.mean(cf > ct):10.3f} {np.median(ac):8.3f} {coh['A']:6.3f} {coh['B']:6.3f} {coh['C']:6.3f}")
                if s == "uniform" and k == max(KS) == kmax:
                    verdict[name] = {"flip": np.median(cf) > np.median(ct) and np.mean(cf > ct) >= 0.5,
                                     "half": gap0 is not None and gap <= 0.5 * gap0}
    print("\n  wording overlap (ROUGE-L recall, median over pairs): "
          + ", ".join(f"{k} {np.nanmedian([r['rouge'][k] for r in rows]):.3f}" for k in rows[0]["rouge"]))
    if len(verdict) == 2:
        if all(v["flip"] for v in verdict.values()):
            v = "ADVANCE to stage 2"
        elif all(v["half"] for v in verdict.values()):
            v = "PARTIAL (gap at most half of k = 0, no flip): report the trend, no stage 2"
        else:
            v = "FAIL: the lexical part of the gradient does not cancel over wordings"
        print(f"  verdict (uniform, k = {max(KS)}): {v}  {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paraphrases")
    ap.add_argument("--base-model")
    ap.add_argument("--adapter")
    ap.add_argument("--out")
    ap.add_argument("--summarise")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.summarise:
        summarise(json.loads(Path(args.summarise).read_text())["rows"])
    else:
        run(args)


if __name__ == "__main__":
    main()
