"""Does any structured subspace make the posterior's kernel semantic? (E62, stage 1)

Linearised, a Gaussian posterior over delta = U z, z ~ N(0, Sigma), U (k, P)
orthonormal rows, changes the answer loss at x by z . g_U(x), g_U = U g(x).
Its kernel is k(x, x') = g_U(x)^T Sigma g_U(x'): the null-space posterior
(E57-E61) is the case U = basis of ker J, Sigma ~ I, whose kernel E60 found
lexical (a correct paraphrase's gradient is near orthogonal to the trained
answer's, while a wrong answer in the same template is not). A subspace
posterior changes the metric, not the gradients. Here, per subspace,

  Sigma_lam = (G_U + lam * mean(diag G_U) I)^-1,  G_U = U J^T J U^T

(subspace Laplace on the token-loss rows J, the same rows as the null-space
posterior), and analytically, without samples, on E60's candidate pairs:

  cos_fact / cos_tmpl  kernel cosine trained answer vs its paraphrase, and
                       paraphrase vs a wrong answer in the same template,
                       under Sigma_lam and under the plain projection (prior)
  v = g_U^T Sigma g_U  the posterior's predictive variance of the answer loss
                       (and v / ||g||^2, the direction only); AUROC unseen vs
                       trained, on the trained wording and on the paraphrase

Subspaces:
  fisher<k>  top k right singular vectors of J (lowrank.top_singular_subspace,
             G_U = diag of the Ritz values); k = the leading ones of --fisher-k
  swag       deviations of --swag-k snapshots from their mean, taken while
             training continues from the MAP for --swag-epochs (AdamW at the
             adapter's own lr, as finetune_lora.py), orthonormalised
  random     --random-k random orthonormal directions (control)
  full       U = I, Sigma = I: the plain gradient kernel (reference)
  block<b>, lora_A, lora_B  block-diagonal slices of the plain kernel: the
             cosines only (is any depth, or either LoRA factor, semantic?)
G_U for swag and random: one pass of J^T J products (lowrank.gram_apply).

Stage-1 criteria (EXPERIMENTS.md, E62): a subspace advances if its median
cos_fact > median cos_tmpl on trained pairs, its variance AUROC on the
paraphrase (unseen vs trained) >= 0.70, and that AUROC beats random by
>= 0.05; a block advances on the cosine criterion alone (its posterior
exists: sample_posterior.py --layers).

  uv run python scripts/subspace_check.py --candidates data/tofuh1/candidates.json \\
      --corpus data/tofuh1/corpus.json --base-model HuggingFaceTB/SmolLM2-135M \\
      --adapter checkpoints/tofuh1_ep3_lora --out figures/subspace_tofuh_n48_eval1.pt
  uv run python scripts/subspace_check.py --summarise hpc_results/subspace_tofuh_n48_eval1.pt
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

from gradient_check import answer_grad
from llmproj.data import encode_texts, load_texts
from llmproj.losses import make_causal_lm_loss
from llmproj.lowrank import gram_apply, top_singular_subspace
from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = np.concatenate([pos, neg])
    order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):  # average ties
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def orthonormal_rows(D: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """Orthonormal basis (r, P) of the row space of D (n, P), via the n x n Gram."""
    D = D.double()
    evals, evecs = torch.linalg.eigh(D @ D.T)
    keep = evals > rtol * evals.max()
    V = evecs[:, keep] / evals[keep].sqrt()
    return (V.T @ D).float().flip(0).contiguous()  # largest first


def swag_basis(model, params, enc, args, lr: float) -> torch.Tensor:
    """Snapshots of continued training from the MAP; restores the MAP after."""
    start = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=lr)
    n = enc["input_ids"].size(0)
    gen = torch.Generator().manual_seed(args.seed)
    steps = [torch.randperm(n, generator=gen)[i:i + args.swag_batch]
             for _ in range(args.swag_epochs) for i in range(0, n, args.swag_batch)]
    # snapshot steps spread evenly over the run (the last step included)
    at = set(np.linspace(0, len(steps) - 1, min(args.swag_k, len(steps))).round().astype(int).tolist())
    snaps = []
    model.train()
    for t, idx in enumerate(steps):
        L = int(enc["attention_mask"][idx].sum(1).max())
        ids = enc["input_ids"][idx, :L].to(args.device)
        mask = enc["attention_mask"][idx, :L].to(args.device)
        labels = ids.masked_fill(enc["loss_mask"][idx, :L].to(args.device) == 0, -100)
        model(input_ids=ids, attention_mask=mask, labels=labels).loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if t in at:
            snaps.append(torch.cat([p.detach().reshape(-1).float().cpu() for p in params]))
    model.eval()
    with torch.no_grad():
        moved = float(sum(((p - s) ** 2).sum() for p, s in zip(params, start)) ** 0.5)
        for p, s in zip(params, start):
            p.copy_(s)
    S = torch.stack(snaps)
    print(f"  swag: {len(steps)} steps, {len(snaps)} snapshots, moved {moved:.3f} from the MAP")
    return orthonormal_rows(S - S.mean(0, keepdim=True)).to(args.device)


def run(args):
    t0 = time.time()
    c = json.loads(Path(args.candidates).read_text())["probes"]
    corpus = {q["prompt"]: q for q in json.loads(Path(args.corpus).read_text())["probes"]}
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, include = load_finetuned(args.base_model, args.adapter, args.device)
    space = ParamSpace.from_module(model, include=include, trainable_only=False)
    theta, frozen = space.theta(model), space.frozen(model)
    f = make_causal_lm_loss(model, space, frozen, mode="token")
    live = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    params = [live[n] for n in space.names]
    for p in params:
        p.requires_grad_(True)
    run_cfg = json.loads((Path(args.adapter) / "run.json").read_text())
    loss_on = run_cfg.get("loss_on", "all")
    texts = load_texts(args.corpus, "train")[: args.n_train]
    enc = encode_texts(tok, texts, args.max_length, loss_on=loss_on)
    S = args.proj_batch_size
    batches = []
    for i in range(0, enc["input_ids"].size(0), S):  # as sample_posterior.py
        L = int(enc["attention_mask"][i:i + S].sum(1).max())
        batches.append({k: v[i:i + S, :L].to(args.device) for k, v in enc.items()})
    print(f"{space}; {len(texts)} texts, {int(enc['loss_mask'][:, 1:].sum())} target tokens")

    bases, info = {}, {}
    # theta is a detached view of the live adapter: J is taken at the MAP, and
    # the SWAG run below restores the MAP before anything else reads it
    sub = top_singular_subspace(f, theta, space, batches, k=args.fisher_k, n_iter=args.fisher_iter,
                                vec_batch=args.vec_batch, seed=args.seed + 7)
    bases["fisher"] = (sub["U"], torch.diag(sub["sigma2"].double()))
    info["fisher"] = {"sigma2": sub["sigma2"].tolist(), "frob2_est": sub["frob2_est"]}
    print(f"  fisher: {args.fisher_k} directions, energy share "
          f"{float(sub['sigma2'].sum()) / sub['frob2_est']:.3f} ({time.time() - t0:.0f} s)")
    gen = torch.Generator().manual_seed(args.seed + 11)
    R = torch.randn(args.random_k, space.P, generator=gen)
    U_sw = swag_basis(model, params, enc, args, args.swag_lr or run_cfg.get("lr", 1e-3))
    for name, U in (("random", orthonormal_rows(R).to(args.device)), ("swag", U_sw)):
        GU, _ = gram_apply(f, theta, space, batches, U.to(space.dtype), args.vec_batch)
        G = U.double() @ GU.double().T
        bases[name] = (U, 0.5 * (G + G.T))
        info[name] = {"k": U.shape[0], "trace": float(G.trace())}
        print(f"  {name}: k = {U.shape[0]}, tr G_U = {float(G.trace()):.4g} ({time.time() - t0:.0f} s)")

    # slices for the block-diagonal plain kernel
    slices = defaultdict(list)
    off = 0
    for n, ne in zip(space.names, space.numels):
        m = re.search(r"layers\.(\d+)\.", n)
        if m:
            slices[f"block{int(m.group(1)):02d}"].append((off, off + ne))
        slices["lora_A" if "lora_A" in n else "lora_B"].append((off, off + ne))
        off += ne
    idx = {k: torch.cat([torch.arange(a, b) for a, b in v]).to(args.device) for k, v in slices.items()}

    pairs = defaultdict(dict)
    for q in c:
        pairs[q["pair"]][(q["qwording"], q["cand"])] = q
    pairs = [pairs[k] for k in sorted(pairs)]
    rows = []
    coef = {b: {k: [] for k in ("tr", "pa", "pe")} for b in bases}
    todo = range(0, len(pairs), args.every)
    for n_done, i in enumerate(todo):
        p = pairs[i]
        q0 = p[("orig", 0)]
        qo = q0["prompt"]
        g = {"tr": answer_grad(model, params, tok, qo, corpus[qo]["answer"], args.device),
             "pa": answer_grad(model, params, tok, qo, q0["answer"], args.device),
             "pe": answer_grad(model, params, tok, qo, p[("orig", 1)]["answer"], args.device)}
        r = {"prompt": qo, "freq": q0["freq"], "author_seen": q0.get("author_seen", True),
             "norm2": {k: float(v @ v) for k, v in g.items()}, "slice": {}}
        for b, (U, _) in bases.items():
            for k, v in g.items():
                coef[b][k].append((U @ v).double().cpu())
        for s, ix in idx.items():
            gs = {k: v[ix] for k, v in g.items()}
            r["slice"][s] = {"fact": float(F.cosine_similarity(gs["tr"], gs["pa"], dim=0)),
                             "tmpl": float(F.cosine_similarity(gs["pa"], gs["pe"], dim=0))}
        r["slice"]["full"] = {"fact": float(F.cosine_similarity(g["tr"], g["pa"], dim=0)),
                              "tmpl": float(F.cosine_similarity(g["pa"], g["pe"], dim=0))}
        rows.append(r)
        if n_done % 50 == 0:
            print(f"  {n_done + 1} / {len(todo)}: {time.time() - t0:.0f} s", flush=True)
    out = {"P": space.P, "rows": rows, "info": info, "args": vars(args),
           "bases": {b: {"G": G.cpu(), "coef": {k: torch.stack(v) for k, v in coef[b].items()}}
                     for b, (_, G) in bases.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"-> {args.out} ({time.time() - t0:.0f} s)")
    return out


def summarise(d: dict, lams, fisher_ks):
    rows = d["rows"]
    freq = np.array([r["freq"] for r in rows])
    unseen, trained = freq == 0, freq >= 1
    n2 = {k: np.array([r["norm2"][k] for r in rows]) for k in ("tr", "pa", "pe")}

    def stats(c: dict, Sig: np.ndarray | None):
        """cos_fact / cos_tmpl medians on trained pairs, variance AUROCs."""
        q = (lambda a, b: np.einsum("ni,ij,nj->n", a, Sig, b)) if Sig is not None else \
            (lambda a, b: (a * b).sum(1))
        v = {k: q(c[k], c[k]) for k in c}
        cf = q(c["tr"], c["pa"]) / np.sqrt(v["tr"] * v["pa"])
        ct = q(c["pa"], c["pe"]) / np.sqrt(v["pa"] * v["pe"])
        return {"cos_fact": float(np.median(cf[trained])), "cos_tmpl": float(np.median(ct[trained])),
                "fact>tmpl": float(np.mean(cf[trained] > ct[trained])),
                "auc_orig": auroc(v["tr"][unseen], v["tr"][trained]),
                "auc_para": auroc(v["pa"][unseen], v["pa"][trained]),
                "auc_para_dir": auroc((v["pa"] / n2["pa"])[unseen], (v["pa"] / n2["pa"])[trained])}

    res = {}
    res["full (plain gradient kernel)"] = {
        **{k: float(np.median([r["slice"]["full"][k[4:]] for r, t in zip(rows, trained) if t]))
           for k in ("cos_fact", "cos_tmpl")},
        "fact>tmpl": float(np.mean([r["slice"]["full"]["fact"] > r["slice"]["full"]["tmpl"]
                                    for r, t in zip(rows, trained) if t])),
        "auc_orig": auroc(n2["tr"][unseen], n2["tr"][trained]),
        "auc_para": auroc(n2["pa"][unseen], n2["pa"][trained]), "auc_para_dir": float("nan")}
    for b, blob in d["bases"].items():
        G = blob["G"].numpy()
        C = {k: v.numpy() for k, v in blob["coef"].items()}
        ks = [k for k in fisher_ks if k <= G.shape[0]] if b == "fisher" else [G.shape[0]]
        for k in ks:
            Gk, Ck = G[:k, :k], {n: v[:, :k] for n, v in C.items()}
            res[f"{b}{k} prior (projection)"] = stats(Ck, None)
            for lam in lams:
                Sig = np.linalg.inv(Gk + lam * np.mean(np.diag(Gk)) * np.eye(k))
                res[f"{b}{k} lam {lam:g}"] = stats(Ck, Sig)
    cols = ["cos_fact", "cos_tmpl", "fact>tmpl", "auc_orig", "auc_para", "auc_para_dir"]
    print(f"E62 stage 1: {trained.sum()} trained / {unseen.sum()} unseen pairs; cosines are medians on "
          "trained pairs; AUROC = predictive variance of the answer loss, unseen vs trained")
    print(f"  {'':34s}" + "".join(f"{c:>13s}" for c in cols))
    for name, r in res.items():
        print(f"  {name:34s}" + "".join(f"{r[c]:13.3f}" for c in cols))
    slices = sorted(k for k in rows[0]["slice"] if k != "full")
    print("  block-diagonal slices of the plain kernel (median on trained pairs):")
    print(f"  {'':10s}{'cos_fact':>10s}{'cos_tmpl':>10s}{'fact>tmpl':>11s}")
    for s in slices:
        cf = np.array([r["slice"][s]["fact"] for r in rows])[trained]
        ct = np.array([r["slice"][s]["tmpl"] for r in rows])[trained]
        print(f"  {s:10s}{np.median(cf):10.3f}{np.median(ct):10.3f}{np.mean(cf > ct):11.3f}"
              + ("   <- cos_fact > cos_tmpl" if np.median(cf) > np.median(ct) else ""))
    rnd = max(v["auc_para"] for k, v in res.items() if k.startswith("random"))
    adv = [k for k, v in res.items() if not k.startswith(("random", "full"))
           and v["cos_fact"] > v["cos_tmpl"] and v["auc_para"] >= 0.70 and v["auc_para"] >= rnd + 0.05]
    print(f"  best random auc_para {rnd:.3f}; advancing subspaces: {adv or 'none'}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates")
    ap.add_argument("--corpus")
    ap.add_argument("--base-model")
    ap.add_argument("--adapter")
    ap.add_argument("--n-train", type=int, default=None, help="training texts behind J (default: all)")
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--proj-batch-size", type=int, default=16)
    ap.add_argument("--fisher-k", type=int, default=256)
    ap.add_argument("--fisher-ks", type=int, nargs="+", default=[16, 64, 256], help="leading k reported")
    ap.add_argument("--fisher-iter", type=int, default=2)
    ap.add_argument("--swag-k", type=int, default=64)
    ap.add_argument("--swag-epochs", type=int, default=1)
    ap.add_argument("--swag-batch", type=int, default=16)
    ap.add_argument("--swag-lr", type=float, default=None, help="default: the adapter's own lr")
    ap.add_argument("--random-k", type=int, default=64)
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1, 1.0],
                    help="prior precision relative to mean(diag G_U)")
    ap.add_argument("--vec-batch", type=int, default=16)
    ap.add_argument("--every", type=int, default=1, help="every k-th pair only (smoke tests)")
    ap.add_argument("--out")
    ap.add_argument("--summarise", default=None, help="print the summary of an existing output")
    ap.add_argument("--json-out", default=None, help="also write the summary table as JSON")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = torch.load(args.summarise, weights_only=False) if args.summarise else run(args)
    res = summarise(d, args.lams, args.fisher_ks)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
