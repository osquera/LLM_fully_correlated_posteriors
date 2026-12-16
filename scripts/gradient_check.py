"""Why does the posterior's certainty not carry over to a paraphrase? (E60)

Linearised, sample s changes the prediction at x by delta_s . g(x), g(x) the
gradient of x's answer loss in LoRA space, and every delta_s lies in ker J
(J: the training-token loss gradients). So x is pinned exactly when g(x) lies
in the span of the training gradients, and certainty transfers from a
training text to x as their gradient similarity: the posterior is a GP whose
kernel is k(x, x') = g(x) . g(x'). Per paraphrase pair, on the MAP:

  cos_fact   cos(g(trained answer), g(paraphrase))    same fact, new wording
  cos_tmpl   cos(g(paraphrase), g(perturbed answer))  same template, other fact
  cos_author cos(g(trained answer), g(trained answer of another question about
             the same author))                        same author, other fact
  free_*     share of g outside the span of the training gradients, estimated
             with the posterior samples (--samples):
               ||P_ker g||^2 / ||g||^2 ~= mean_s (d_s . g)^2 / mean_s ||d_s||^2 * P / ||g||^2
             (dim ker J ~= P: rank J <= #training tokens << P, a few % bias);
             free_iso is the same estimator with isotropic noise (should be ~1)
  hid_*      per layer, cosine of the hidden state at the last question token:
             original vs paraphrased question (hid_para), vs another question
             about the same author (hid_author), vs a question about another
             author (hid_other), after centring each layer on the mean hidden
             state of all questions (raw cosines are ~1 everywhere: anisotropy).
             A layer where hid_para >> hid_author, hid_other
             represents the question's meaning: a candidate place for a
             posterior whose similarity is semantic.

All answers are scored under the original question (gradients of the mean
answer-token NLL). If the kernel is lexical, cos_tmpl > cos_fact, and free for
a trained fact's paraphrase is as high as for an unseen answer.

  uv run python scripts/gradient_check.py --candidates data/tofuh1/candidates.json \\
      --corpus data/tofuh1/corpus.json --base-model HuggingFaceTB/SmolLM2-135M \\
      --adapter checkpoints/tofuh1_ep3_lora --samples samples/posterior_tok_tofuh_n48_eval1.pt \\
      --out figures/gradcheck_tofuh_n48_eval1.json
  uv run python scripts/gradient_check.py --summarise hpc_results/gradcheck_tofuh_n48_eval1.json \\
      --generated hpc_results/generated_tofuh_n48_eval1.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from evaluate_bio import encode_probes
from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace


def answer_grad(model, params, tok, prompt, answer, device) -> torch.Tensor:
    enc = encode_probes(tok, [{"prompt": prompt, "answer": answer}])
    ids = enc["input_ids"].to(device)
    m = enc["loss_mask"][:, 1:].to(device).float()
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=ids, attention_mask=enc["attention_mask"].to(device)).logits[:, :-1].float()
    nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
    ((nll * m).sum() / m.sum()).backward()
    return torch.cat([p.grad.reshape(-1).float() for p in params])


@torch.no_grad()
def last_hidden(model, tok, prompt, device) -> torch.Tensor:
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    hs = model(input_ids=ids, output_hidden_states=True).hidden_states
    return torch.stack([h[0, -1].float() for h in hs])  # (layers + 1, d)


def cos(a, b) -> float:
    return float(F.cosine_similarity(a, b, dim=-1))


def run(args):
    c = json.loads(Path(args.candidates).read_text())["probes"]
    corpus = {q["prompt"]: q for q in json.loads(Path(args.corpus).read_text())["probes"]}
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
    D = None
    if args.samples:
        blob = torch.load(args.samples, weights_only=False, mmap=True)
        D = blob["methods"][args.method].float().to(args.device)  # (S, P)
        dn2 = float((D ** 2).sum(1).mean())
        g0 = torch.Generator(device="cpu").manual_seed(0)
        R = torch.randn(D.shape[0], space.P, generator=g0).to(args.device)
        rn2 = float((R ** 2).sum(1).mean())

    def free(g, M, m2):
        return float(((M @ g) ** 2).mean() / m2 * space.P / (g @ g))

    pairs = defaultdict(dict)
    for q in c:
        pairs[q["pair"]][(q["qwording"], q["cand"])] = q
    pairs = [pairs[k] for k in sorted(pairs)]
    by_author = defaultdict(list)
    for i, p in enumerate(pairs):
        by_author[p[("orig", 0)]["name"]].append(i)
    out, t0 = [], time.time()
    hid_cache = {}

    def hid(prompt):
        if prompt not in hid_cache:
            hid_cache[prompt] = last_hidden(model, tok, prompt, args.device).cpu()
        return hid_cache[prompt]

    todo = range(0, len(pairs), args.every)
    for n_done, i in enumerate(todo):
        p = pairs[i]
        q0 = p[("orig", 0)]
        qo, qp = q0["prompt"], p[("para", 0)]["prompt"]
        trained = corpus[qo]["answer"]
        g_tr = answer_grad(model, params, tok, qo, trained, args.device)
        g_pa = answer_grad(model, params, tok, qo, q0["answer"], args.device)
        g_pe = answer_grad(model, params, tok, qo, p[("orig", 1)]["answer"], args.device)
        same = [j for j in by_author[q0["name"]] if j != i]
        r = {"prompt": qo, "freq": q0["freq"], "author_seen": q0.get("author_seen", True), "name": q0["name"],
             "cos_fact": cos(g_tr, g_pa), "cos_tmpl": cos(g_pa, g_pe)}
        if same:
            j = same[0]
            qj = pairs[j][("orig", 0)]["prompt"]
            r["cos_author"] = cos(g_tr, answer_grad(model, params, tok, qj, corpus[qj]["answer"], args.device))
        if D is not None:
            for k, g in (("trained", g_tr), ("para", g_pa), ("pert", g_pe)):
                r[f"free_{k}"] = free(g, D, dn2)
            r["free_iso"] = free(g_pa, R, rn2)
        other = pairs[(i + len(pairs) // 2) % len(pairs)][("orig", 0)]
        r["_hid"] = {"para": qp}
        hid(qo), hid(qp)
        if same:
            r["_hid"]["author"] = pairs[same[0]][("orig", 0)]["prompt"]
            hid(r["_hid"]["author"])
        if other["name"] != q0["name"]:
            r["_hid"]["other"] = other["prompt"]
            hid(other["prompt"])
        out.append(r)
        if n_done % 50 == 0:
            print(f"  {n_done + 1} / {len(todo)}: {time.time() - t0:.0f} s", flush=True)
    # hidden states share a large common component (anisotropy): centre each layer
    # on the mean over every question seen before taking cosines
    mu = torch.stack(list(hid_cache.values())).mean(0)
    for r in out:
        h0 = hid_cache[r["prompt"]] - mu
        for k, pr in r.pop("_hid").items():
            r[f"hid_{k}"] = F.cosine_similarity(h0, hid_cache[pr] - mu, dim=-1).tolist()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"P": space.P, "samples": args.samples, "pairs": out}))
    print(f"-> {args.out}")
    return out


def summarise(rows: list[dict], gen: str | None):
    known = None
    if gen:
        g = {q["prompt"]: q for q in json.loads(Path(gen).read_text())["probes"]}
        if all("nli_entail" in q for q in g.values()):
            known = {q["prompt"]: q["nli_entail"] >= 0.5 for q in g.values()}
    groups = {"unseen": [r for r in rows if r["freq"] == 0], "trained": [r for r in rows if r["freq"] >= 1]}
    if known is not None:
        groups["trained, known"] = [r for r in groups["trained"] if known.get(r["prompt"])]
        groups["trained, not known"] = [r for r in groups["trained"] if not known.get(r["prompt"])]
    keys = ["cos_fact", "cos_tmpl", "cos_author", "free_trained", "free_para", "free_pert", "free_iso"]
    print(f"{'median':20s}" + "".join(f"{k:>13s}" for k in keys))
    for name, rs in groups.items():
        vals = [np.median([r[k] for r in rs if k in r]) if any(k in r for r in rs) else np.nan for k in keys]
        print(f"{name + f' ({len(rs)})':20s}" + "".join(f"{v:13.3f}" for v in vals))
    t = groups["trained"]
    print(f"share of trained pairs with cos_tmpl > cos_fact: {np.mean([r['cos_tmpl'] > r['cos_fact'] for r in t]):.3f}")
    def med(key, l):
        v = [r[key][l] for r in rows if key in r]
        return np.median(v) if v else np.nan

    print("hidden state at the last question token, median cosine per layer "
          "(reworded question / same author, other question / other author):")
    for l in range(len(rows[0]["hid_para"])):
        print(f"  layer {l:2d}: {med('hid_para', l):.3f} / {med('hid_author', l):.3f} / {med('hid_other', l):.3f}"
              f"   gap {med('hid_para', l) - med('hid_author', l):+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates")
    ap.add_argument("--corpus")
    ap.add_argument("--base-model")
    ap.add_argument("--adapter")
    ap.add_argument("--samples", default=None, help="posterior samples file: adds the free_* estimates")
    ap.add_argument("--method", default="projected_measured", help="method key inside --samples")
    ap.add_argument("--every", type=int, default=1, help="every k-th pair only (smoke tests)")
    ap.add_argument("--out")
    ap.add_argument("--summarise", default=None, help="print the summary of an existing output")
    ap.add_argument("--generated", default=None, help="judged generated_<tag>.json: known / not known groups")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.summarise:
        summarise(json.loads(Path(args.summarise).read_text())["pairs"], args.generated)
        return
    summarise(run(args), args.generated)


if __name__ == "__main__":
    main()
