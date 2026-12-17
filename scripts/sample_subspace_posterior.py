"""Subspace-Laplace posterior samples (E62 stage 2).

For each requested subspace U (k, P), orthonormal rows, built exactly as in
subspace_check.py (same seeds), and G_U = U J^T J U^T on the token-loss rows:

    z ~ N(0, (G_U + lam * mean(diag G_U) I)^-1),   delta = U^T z * c

The common scale c is measured like the null-space posterior's alpha: the
largest c at which no training sequence's mean loss changes by more than
--alpha-tol of the MAP's mean NLL, for every sample (llmproj.alpha
measure_alpha, radii along each sample's direction, c = min_i r_i / ||d_i||).
One scale keeps the shape of the covariance across samples.

Bases (--bases, each NAME[:LAM], LAM default --lam):
  fisher<k>  the leading k of the top --fisher-k right singular vectors of J
             (one subspace iteration run serves every fisher<k>)
  swag       subspace_check.swag_basis (same seed, lr, snapshots)
  random     --random-k random orthonormal directions
Saved like every samples file (full adapter space), info["loss_mode"] =
--label (default e62), methods <basis>_lam<lam>_measured, so evaluate_bio.py
reads them as e62/<basis>_lam<lam>_measured.

  uv run python scripts/sample_subspace_posterior.py --dataset data/tofuh1/corpus.json \\
      --base-model HuggingFaceTB/SmolLM2-135M --adapter checkpoints/tofuh1_ep3_lora \\
      --bases fisher256 --out samples/e62_tofuh_n48_eval1.pt
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from llmproj.alpha import measure_alpha, per_row_losses
from llmproj.data import encode_texts, load_texts
from llmproj.losses import make_causal_lm_loss
from llmproj.lowrank import gram_apply, top_singular_subspace
from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace
from subspace_check import orthonormal_rows, swag_basis


def parse_bases(specs: list[str], lam: float) -> list[tuple[str, float]]:
    out = []
    for s in specs:
        name, _, l = s.partition(":")
        if not re.fullmatch(r"fisher\d+|swag|random", name):
            raise ValueError(f"basis {name!r}: use fisher<k>, swag or random")
        out.append((name, float(l) if l else lam))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="training corpus (its texts define J)")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--bases", nargs="+", default=["fisher256"])
    ap.add_argument("--lam", type=float, default=1e-2, help="relative prior precision (stage 1's lams)")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--proj-batch-size", type=int, default=16)
    ap.add_argument("--fisher-k", type=int, default=256, help="as subspace_check.py (same subspace)")
    ap.add_argument("--fisher-iter", type=int, default=2)
    ap.add_argument("--swag-k", type=int, default=64)
    ap.add_argument("--swag-epochs", type=int, default=1)
    ap.add_argument("--swag-batch", type=int, default=16)
    ap.add_argument("--swag-lr", type=float, default=None)
    ap.add_argument("--random-k", type=int, default=64)
    ap.add_argument("--vec-batch", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--alpha-tol", type=float, default=0.01)
    ap.add_argument("--label", default="e62", help="info['loss_mode']: the evaluation key prefix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    bases = parse_bases(args.bases, args.lam)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, include = load_finetuned(args.base_model, args.adapter, args.device)
    space = ParamSpace.from_module(model, include=include, trainable_only=False)
    theta, frozen = space.theta(model), space.frozen(model)
    f = make_causal_lm_loss(model, space, frozen, mode="token")
    f_seq = make_causal_lm_loss(model, space, frozen, mode="sequence")
    live = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    params = [live[n] for n in space.names]
    run_cfg = json.loads((Path(args.adapter) / "run.json").read_text())
    texts = load_texts(args.dataset, "train")[: args.n_train]
    enc = encode_texts(tok, texts, args.max_length, loss_on=run_cfg.get("loss_on", "all"))
    S = args.proj_batch_size
    batches = []
    for i in range(0, enc["input_ids"].size(0), S):
        L = int(enc["attention_mask"][i:i + S].sum(1).max())
        batches.append({k: v[i:i + S, :L].to(args.device) for k, v in enc.items()})
    print(f"{space}; {len(texts)} texts")

    U_by, G_by = {}, {}
    if any(b.startswith("fisher") for b, _ in bases):
        sub = top_singular_subspace(f, theta, space, batches, k=args.fisher_k, n_iter=args.fisher_iter,
                                    vec_batch=args.vec_batch, seed=args.seed + 7)
        for b, _ in bases:
            if b.startswith("fisher"):
                k = int(b[6:])
                assert k <= args.fisher_k, f"{b}: k > --fisher-k"
                U_by[b], G_by[b] = sub["U"][:k], torch.diag(sub["sigma2"][:k].double()).to(args.device)
        print(f"  fisher subspace ({time.time() - t0:.0f} s)")
    if any(b == "random" for b, _ in bases):  # same generator use as subspace_check.py
        gen = torch.Generator().manual_seed(args.seed + 11)
        U_by["random"] = orthonormal_rows(torch.randn(args.random_k, space.P, generator=gen)).to(args.device)
    if any(b == "swag" for b, _ in bases):
        for p in params:
            p.requires_grad_(True)
        U_by["swag"] = swag_basis(model, params, enc, args, args.swag_lr or run_cfg.get("lr", 1e-3))
        for p in params:
            p.requires_grad_(False)
    for b in ("random", "swag"):
        if b in U_by:
            GU, _ = gram_apply(f, theta, space, batches, U_by[b].to(space.dtype), args.vec_batch)
            G = U_by[b].double() @ GU.double().T
            G_by[b] = 0.5 * (G + G.T)

    map_rows = per_row_losses(f_seq, theta, batches)
    tol_abs = args.alpha_tol * float(map_rows.mean())
    methods, per = {}, {}
    for b, lam in bases:
        U, G = U_by[b], G_by[b]
        k = U.shape[0]
        A = G + lam * float(G.diagonal().mean()) * torch.eye(k, dtype=G.dtype, device=G.device)
        L = torch.linalg.cholesky(A)
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        eps = torch.randn(k, args.n_samples, generator=gen, dtype=torch.float64).to(G.device)
        z = torch.linalg.solve_triangular(L.T, eps, upper=True)  # cov (L L^T)^-1
        dirs = (z.T.to(U.dtype) @ U).to(space.dtype)  # (S, P)
        norms = dirs.norm(dim=1)
        _, radii = measure_alpha(f_seq, theta, space, batches, dirs, 1.0, tol_abs)
        c = float(min(r / float(n) for r, n in zip(radii, norms)))
        name = f"{b}_lam{lam:g}_measured"
        methods[name] = (dirs * c).float().cpu()
        per[name] = {"k": k, "lam": lam, "scale": c, "radii": radii,
                     "norm_mean": float((norms * c).mean()), "norm_max": float((norms * c).max())}
        print(f"  {name}: k = {k}, ||delta|| {per[name]['norm_mean']:.4f} "
              f"(max {per[name]['norm_max']:.4f}), r* {min(radii):.4f} ({time.time() - t0:.0f} s)")

    info = {"P": space.P, "loss_mode": args.label, "alpha_tol_nats": tol_abs, "per_method": per,
            "timings": {"total": time.time() - t0}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"methods": methods, "names": space.names, "shapes": space.shapes,
                "info": info, "args": vars(args)}, out)
    out.with_suffix(".json").write_text(json.dumps({"info": info, "args": vars(args)}, indent=2))
    print(f"saved {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
