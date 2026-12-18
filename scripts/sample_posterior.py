"""Stage 2: draw posterior samples over the LoRA weights, for several methods.

The projected posterior is q(theta) = N(theta_map, alpha^-1 U_L U_L^T), with
U_L spanning ker(J^L). A sample is (I - P) eps / sqrt(alpha), so we project the
eps once at alpha = 1 and rescale afterwards: every alpha below reuses the same
projected vectors.

Two choices of alpha are saved side by side:

  measured     the largest prior scale at which every projection row keeps its
               mean NLL within --alpha-tol of theta_map (README: "Ways out").
               The criterion is always the per-sequence mean NLL, whatever
               --loss-mode is, so the two loss modes are compared on the same
               footing.
  closed_form  Lemma 3.4 (corrected), alpha* = rank(J^L) / ||theta_map||^2.

Methods saved (each an (n_samples, P) tensor of theta - theta_map):

  projected_{measured,closed_form}   the projected posterior
  isotropic_{measured,closed_form}   N(0, alpha^-1 I), the unprojected control
  diagonal_laplace_measured          (diag(J^T J) + alpha I)^-1   [exact path only]
  lla_measured                       (J^T J + alpha I)^-1         [exact path only]

The Laplace baselines share the measured alpha, which puts all methods at very
nearly the same sample norm (P - rank is close to P), i.e. a matched-norm
comparison.

Projector: "exact" builds the dense J^L and takes its SVD (sequence mode at
N = 256 needs ~0.5 GB); "iterative" uses alternating projections (token mode,
where dense J^L would need ~120 GB). "auto" picks exact when it fits --max-gb.

E61 options (a posterior constrained where the question's meaning lives):
  --layers A-B       theta = only the adapter tensors of blocks A..B (the rest
                     stays at theta_map); the saved samples are embedded back
                     into the full adapter space (zeros outside the band), so
                     every evaluation script reads them unchanged
  --loss-mode hidden the rows of J are U^T h_L at the last token of each
                     training question (--dataset is then a corpus JSON whose
                     probes with freq >= 1 give the questions): L =
                     --hidden-layer, U = the top --hidden-k principal
                     directions of the MAP's h_L over those questions. alpha
                     is still measured on the training texts' NLL (the samples
                     keep the fit within --alpha-tol)
  --fit-only F       constrain only the training questions the MAP answers
                     correctly: F = a judged generated_<tag>.json
                     (nli_entail >= --fit-threshold on its own answer)
  --label NAME       saved as info["loss_mode"]: evaluation keys become
                     NAME/<method>, so several variants fit in one evaluation
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from llmproj.alpha import measure_alpha, optimal_alpha, per_row_losses
from llmproj.baselines import (
    build_loss_jacobian,
    diagonal_laplace_samples,
    exact_kernel_projections,
    jacobian_memory_gb,
    linearized_laplace_samples,
)
from llmproj.data import encode_texts, load_texts
from llmproj.losses import make_causal_lm_loss, make_hidden_constraint
from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace
from llmproj.projection import kernel_residual, sample_projected_posterior


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--adapter", default="checkpoints/smollm2_lora",
                    help="theta_map: a LoRA adapter, or a fully fine-tuned model (--full)")
    ap.add_argument("--include", nargs="+", default=None,
                    help="theta = tensors whose names contain these (default: lora_A lora_B "
                         "for an adapter, every parameter for a full model); 'lora_B' alone "
                         "for a zero-initialised adapter on a pretrained model, where every "
                         "lora_A direction has an exactly zero gradient")
    ap.add_argument("--prior-scale", choices=["none", "rms"], default="none",
                    help="rms: prior std per tensor proportional to theta_map's RMS in it "
                         "(project in z = theta / s, samples s * z): weights of very "
                         "different scale (embeddings, norms, matrices) move alike relatively")
    ap.add_argument("--dataset", default="tatsu-lab/alpaca")
    ap.add_argument("--split", default="train[:2000]",
                    help="MUST be the fine-tuning split: we project against theta_map's own data")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=256, help="sequences behind J^L")
    ap.add_argument("--proj-batch-size", type=int, default=16, help="S; per-batch inverse is S x S")
    ap.add_argument("--loss-mode", choices=["sequence", "token", "hidden"], default="sequence")
    ap.add_argument("--layers", default=None, help="E61: A-B, theta = adapter tensors of blocks A..B only")
    ap.add_argument("--hidden-layer", type=int, default=None,
                    help="E61, --loss-mode hidden: index into output_hidden_states (default: last band block + 1)")
    ap.add_argument("--hidden-k", type=int, default=32, help="E61: principal directions constrained per question")
    ap.add_argument("--fit-only", default=None, help="E61: judged generated_<tag>.json; constrain known questions only")
    ap.add_argument("--fit-threshold", type=float, default=0.5)
    ap.add_argument("--label", default=None, help="E61: saved as info['loss_mode'] (evaluation key prefix)")
    ap.add_argument("--loss-on", choices=["all", "response", "entity", "entneg"], default=None,
                    help="tokens that carry loss (default: what the adapter was "
                         "fine-tuned with, from its run.json)")
    ap.add_argument("--projector", choices=["auto", "exact", "iterative"], default="auto")
    ap.add_argument("--max-gb", type=float, default=8.0, help="dense J^L budget for --projector auto")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--n-iterations", type=int, default=500)
    ap.add_argument("--solver", choices=["alternating", "pcg"], default="alternating",
                    help="iterative projector: sweeps of alternating projections, or "
                         "block-Jacobi preconditioned CG (same passes per iteration)")
    ap.add_argument("--snapshots", type=int, nargs="*", default=[],
                    help="also save the projection after these many iterations, each with "
                         "its own measured alpha, as projected_<solver><n>_measured (the "
                         "cost curve); implies no early stop")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="early-stop kernel residual (0: never stop early)")
    ap.add_argument("--rtol", type=float, default=1e-6, help="relative eigenvalue cutoff")
    ap.add_argument("--no-acceleration", action="store_true")
    ap.add_argument("--vec-batch", type=int, default=None,
                    help="samples projected together (default: all); lower on out-of-memory")
    ap.add_argument("--row-batch", type=int, default=16,
                    help="rows of J J^T formed together in the precompute")
    ap.add_argument("--sketch", type=int, default=0,
                    help="precompute S J J^T S^T for a Gaussian sketch of this many rows "
                         "per batch, grown while the kept rank needs it (0: exact J J^T)")
    ap.add_argument("--max-sketch-gb", type=float, default=16.0,
                    help="keep S J (rows x P floats, worst case) on the GPU and skip the JVPs "
                         "when it fits in this many GB")
    ap.add_argument("--sketch-step", type=int, default=64,
                    help="rows added to a batch's sketch while its kept rank needs them "
                         "(0: keep --sketch fixed, for ablations)")
    ap.add_argument("--store-basis", action="store_true",
                    help="keep each batch's sketched row basis (rank x P) and sweep with "
                         "matmuls instead of JVP/VJP passes; for small fixed sketches")
    ap.add_argument("--max-basis-gb", type=float, default=40.0,
                    help="cap on the stored bases' total memory (--store-basis)")
    ap.add_argument("--dedupe", action="store_true",
                    help="constrain on each distinct training text once: repeated "
                         "documents add identical rows to J^L, so the kernel is the same")
    ap.add_argument("--no-residual", action="store_true",
                    help="skip the final kernel-residual diagnostic (one JVP pass)")
    ap.add_argument("--alpha-batches", type=int, default=None,
                    help="measure alpha on the first N projection batches only "
                         "(default: all); the corpus is shuffled, so a random subset")
    ap.add_argument("--alpha-grid", type=float, nargs=3, default=None,
                    metavar=("LOG10_LO", "LOG10_HI", "N"),
                    help="log-spaced radius grid for alpha (default -3 3 31)")
    ap.add_argument("--alpha-bisect", type=int, default=8,
                    help="bisection steps after the grid scan")
    ap.add_argument("--alpha-tol", type=float, default=0.01,
                    help="measured alpha: max |change in a sequence's mean NLL|, as a "
                         "fraction of the MAP's mean NLL over the projection rows")
    ap.add_argument("--alpha-directions", type=int, default=None,
                    help="samples whose directions are probed (default: all of them, "
                         "so every saved sample is within tolerance)")
    ap.add_argument("--alpha-all-radii", action="store_true",
                    help="search every direction's radius fully (diagnostics); default: "
                         "only what the smallest radius, i.e. alpha, needs")
    ap.add_argument("--tf32", action="store_true",
                    help="TF32 matmuls for the projection passes (alpha stays fp32). E27: only "
                         "1.1-1.2x faster on an H100, the passes are not matmul-bound")
    ap.add_argument("--save-methods", nargs="*", default=None,
                    help="keep only these methods in the output (default: all; names "
                         "before the _rms tag of --prior-scale rms)")
    ap.add_argument("--save-dtype", choices=["float32", "float16"], default="float32",
                    help="float16 halves the file (a full-model sample is 0.54 GB in fp32)")
    ap.add_argument("--out", default=None, help="default: samples/posterior_<loss-mode>.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    run = Path(args.adapter) / "run.json"
    tuned_on = json.loads(run.read_text()).get("loss_on", "all") if run.exists() else None
    if args.loss_on is None:
        args.loss_on = tuned_on or "all"
    elif tuned_on and args.loss_on != tuned_on and args.loss_on not in ("entity", "entneg"):
        print(f"WARNING: --loss-on {args.loss_on}, but the adapter was fine-tuned with "
              f"{tuned_on}: the projection then constrains tokens theta_map did not fit")
    out = Path(args.out or f"samples/posterior_{args.loss_mode}.pt")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = args.tf32
    timings = {}

    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, include = load_finetuned(args.base_model, args.adapter, args.device)
    args.include = args.include or include

    # theta = the LoRA adapters (or every weight of a full model). The rest is frozen.
    space = ParamSpace.from_module(model, include=args.include, trainable_only=False)
    full_space = space
    if args.layers:
        lo, hi = (int(x) for x in args.layers.split("-"))
        live = dict(model.named_parameters())
        band = {n: live[n] for n in space.names
                if (m := re.search(r"layers\.(\d+)\.", n)) and lo <= int(m.group(1)) <= hi}
        space = ParamSpace(band)
        print(f"band: blocks {lo}-{hi}, {space.P} of {full_space.P} parameters")
    theta = space.theta(model)
    frozen = space.frozen(model)
    print(space)

    f_seq = make_causal_lm_loss(model, space, frozen, mode="sequence")
    hidden = None
    if args.loss_mode == "hidden":
        L = args.hidden_layer if args.hidden_layer is not None else int(args.layers.split("-")[1]) + 1
        probes = json.loads(Path(args.dataset).read_text())["probes"]
        qs = list(dict.fromkeys(q["prompt"] for q in probes if q["freq"] >= 1))
        if args.fit_only:
            judged = {q["prompt"]: q for q in json.loads(Path(args.fit_only).read_text())["probes"]}
            n_all = len(qs)
            qs = [q for q in qs if judged[q]["nli_entail"] >= args.fit_threshold]
            print(f"fit-only: {len(qs)} of {n_all} training questions answered correctly by the MAP")
        tokenizer.padding_side = "right"
        qenc = tokenizer(qs, return_tensors="pt", padding=True)
        H = []
        with torch.no_grad():
            for i in range(0, len(qs), 64):
                o = model(input_ids=qenc["input_ids"][i:i + 64].to(args.device),
                          attention_mask=qenc["attention_mask"][i:i + 64].to(args.device),
                          output_hidden_states=True)
                last = qenc["attention_mask"][i:i + 64].sum(1) - 1
                H.append(o.hidden_states[L][torch.arange(len(last)), last.to(args.device)].float().cpu())
        H = torch.cat(H)
        mu = H.mean(0)
        _, sv, Vt = torch.linalg.svd(H - mu, full_matrices=False)
        U = Vt[: args.hidden_k].T.contiguous()  # (d, k)
        ev = float((sv[: args.hidden_k] ** 2).sum() / (sv ** 2).sum())
        print(f"hidden constraint: layer {L}, {len(qs)} questions, top {args.hidden_k} directions "
              f"({ev:.3f} of the centred variance)")
        hidden = {"layer": L, "U": U, "mu": mu, "questions": qs, "explained": ev}
        f = make_hidden_constraint(model, frozen, L, U.to(args.device))
    else:
        f = make_causal_lm_loss(model, space, frozen, mode=args.loss_mode)
    scale = None
    if args.prior_scale == "rms":
        # everything below works in z = theta / s (an isotropic prior there); samples
        # go back to theta as s * z at the end
        rms = {n: float(t.float().pow(2).mean().sqrt()) for n, t in theta.items()}
        fallback = sum(rms.values()) / len(rms)
        scale = {n: (r if r > 0 else fallback) for n, r in rms.items()}
        f0, f_seq0 = f, f_seq
        f = lambda z, b: f0({n: z[n] * scale[n] for n in z}, b)  # noqa: E731
        f_seq = lambda z, b: f_seq0({n: z[n] * scale[n] for n in z}, b)  # noqa: E731
        theta = {n: t / scale[n] for n, t in theta.items()}
        print(f"prior scale = RMS per tensor: {min(scale.values()):.3g} .. {max(scale.values()):.3g}")

    texts = load_texts(args.dataset, args.split, args.text_field)[: args.n_train]
    if args.dedupe:
        n_all = len(texts)
        texts = list(dict.fromkeys(texts))
        print(f"dedupe: {len(texts)} distinct of {n_all} texts")
    enc = encode_texts(tokenizer, texts, args.max_length, loss_on=args.loss_on)
    S = args.proj_batch_size
    batches = []
    for i in range(0, enc["input_ids"].size(0), S):
        # cut each batch at its longest sequence: trailing padding only adds
        # zero rows (right-padded, causal), and every row costs JVP/VJP passes
        L = int(enc["attention_mask"][i : i + S].sum(1).max())
        b = {k: v[i : i + S, :L].to(args.device) for k, v in enc.items()}
        if args.loss_mode == "token":
            b["row_mask"] = b["loss_mask"][:, 1:].reshape(-1).bool()  # the non-zero rows
        batches.append(b)
    proj_batches = batches
    if hidden is not None:
        proj_batches = []
        for i in range(0, len(hidden["questions"]), S):
            e = tokenizer(hidden["questions"][i : i + S], return_tensors="pt", padding=True)
            proj_batches.append({k: v.to(args.device) for k, v in e.items() if k in ("input_ids", "attention_mask")})
    # targets per sequence; in token mode, every other row of J^L is exactly zero
    n_targets = int(enc["loss_mask"][:, 1:].sum())
    print(f"loss on {args.loss_on}: {n_targets} target tokens")
    n_rows = int(sum(f(theta, b).numel() for b in proj_batches))
    print(f"{len(batches)} batches, {n_rows} J^L rows (mode={args.loss_mode})")

    projector = args.projector
    if projector == "auto":
        need = jacobian_memory_gb(n_rows, space.P, space.dtype)
        projector = "exact" if need <= args.max_gb else "iterative"
        print(f"dense J^L would take {need:.2f} GB -> projector = {projector}")

    # ---- project once, at alpha = 1 ----
    t0 = time.perf_counter()
    J = None
    if projector == "exact":
        J = build_loss_jacobian(f, theta, space, proj_batches, max_gb=args.max_gb)
        pv, rank = exact_kernel_projections(J, args.n_samples, seed=args.seed, rtol=args.rtol)
        kdim, n_probes = float(space.P - rank), None
        info = {"rank": rank, "kernel_residual_max": max(
            kernel_residual(v.to(space.device, space.dtype), f, theta, space, proj_batches)
            for v in pv)}
    else:
        pv, info = sample_projected_posterior(
            f, theta, space, proj_batches,
            n_samples=args.n_samples, alpha=1.0,
            n_iterations=args.n_iterations, rtol=args.rtol,
            acceleration=not args.no_acceleration,
            tol=None if args.snapshots or args.tol <= 0 else args.tol, seed=args.seed,
            vec_batch=args.vec_batch, row_batch=args.row_batch,
            solver=args.solver, snapshots=args.snapshots, sketch=args.sketch or None,
            max_sketch_gb=args.max_sketch_gb, sketch_step=args.sketch_step,
            store_basis=args.store_basis, max_basis_gb=args.max_basis_gb,
            residuals=not args.no_residual,
        )
        # Hutchinson over the samples themselves; std sqrt(2 kdim / n_samples)
        kdim, n_probes = float(info["kernel_dim_est"]), args.n_samples
        if info["kernel_residual_max"] > 10 * args.tol:  # nan (--no-residual): no warning
            print(f"WARNING: max kernel residual {info['kernel_residual_max']:.3e} is far "
                  f"above tol={args.tol}. Lemma 4.3 does not hold at this residual -- "
                  f"raise --n-iterations.")
    timings["projection"] = time.perf_counter() - t0
    print(f"projected {pv.shape[0]} vectors in {timings['projection']:.1f}s, "
          f"kernel_dim = {kdim:.1f} / P = {space.P}, "
          f"max residual = {info['kernel_residual_max']:.2e}")
    if "precompute_seconds" in info:
        timings["precompute"] = info["precompute_seconds"]
        timings["sweeps"] = info["sweep_seconds"]
        timings["residual"] = info["residual_seconds"]
        print(f"  precompute {info['precompute_seconds']:.1f}s, J J^T columns formed "
              f"{sum(info['batch_formed'])} for rank {sum(info['batch_ranks'])}")

    # loss evaluations below compare per-token losses to ~1e-3 nats, under
    # TF32's rounding noise (E27): projection passes only, alpha in fp32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    # ---- alpha: closed form and measured ----
    # the closed form divides by ||theta_map||^2, which is 0 for a zero-
    # initialised adapter on a pretrained model: then only the measured alpha
    theta_sq = float(sum((t.float() ** 2).sum() for t in theta.values()))
    alpha_cf = (optimal_alpha(theta, space, kdim, n_probes=n_probes)
                if theta_sq > 0 and scale is None else None)

    t0 = time.perf_counter()
    a_batches = batches[: args.alpha_batches] if args.alpha_batches else batches
    radius_kw = {"n_bisect": args.alpha_bisect}
    if args.alpha_grid:
        lo, hi, n = args.alpha_grid
        radius_kw["grid"] = torch.logspace(lo, hi, int(n))
    map_rows = per_row_losses(f_seq, theta, a_batches)
    # mean over sequences with a target: with --loss-on entity/entneg about half the texts have
    # no fact token and an exact-zero loss, which would halve the tolerance
    has_t = torch.cat([b["loss_mask"][:, 1:].sum(1) > 0 for b in a_batches]).to(map_rows.device)
    tol_abs = args.alpha_tol * float(map_rows[has_t].mean() if has_t.any() else map_rows.mean())
    k = args.alpha_directions or pv.shape[0]
    alpha_ms, radii = measure_alpha(f_seq, theta, space, a_batches, pv[:k], kdim, tol_abs,
                                    all_radii=args.alpha_all_radii, **radius_kw)
    timings["measure_alpha"] = time.perf_counter() - t0

    alphas = {"measured": alpha_ms, **({"closed_form": alpha_cf} if alpha_cf else {})}
    for name, a in alphas.items():
        print(f"alpha[{name:11s}] = {a:.4e}   => ||delta|| ~ {(kdim / a) ** 0.5:.4g}")
    print(f"  measured: tol = {tol_abs:.4g} nats ({args.alpha_tol:g} x MAP mean NLL "
          f"{float(map_rows.mean()):.4f}); radii min/median/max = "
          f"{min(radii):.4g} / {sorted(radii)[len(radii) // 2]:.4g} / {max(radii):.4g}")

    # ---- methods ----
    gen = torch.Generator().manual_seed(args.seed + 1)
    iso = torch.randn(args.n_samples, space.P, generator=gen)
    methods = {}
    for name, a in alphas.items():
        methods[f"projected_{name}"] = pv / a**0.5
        methods[f"isotropic_{name}"] = iso / a**0.5
    if J is not None:
        a = alphas["measured"]
        methods["diagonal_laplace_measured"] = diagonal_laplace_samples(
            J, a, args.n_samples, seed=args.seed + 2)
        methods["lla_measured"] = linearized_laplace_samples(
            J, a, args.n_samples, seed=args.seed + 3, rtol=args.rtol)

    # ---- cost curve: the projection after fewer iterations, each with its
    # own measured alpha (a less converged projection leaks more fit) ----
    snap_info = {}
    for n, sn in sorted(info.pop("snapshots", {}).items()):
        spv = sn["pv"].to(pv.dtype)
        res = max(kernel_residual(v.to(space.device, space.dtype), f, theta, space, proj_batches)
                  for v in spv)
        a_n, radii_n = measure_alpha(f_seq, theta, space, a_batches, spv[:k], kdim, tol_abs,
                                     all_radii=args.alpha_all_radii, **radius_kw)
        methods[f"projected_{args.solver}{n}_measured"] = spv / a_n**0.5
        snap_info[n] = {"seconds": sn["seconds"], "kernel_residual_max": res, "alpha": a_n,
                        "radii": radii_n}
        print(f"snapshot {args.solver} {n:5d}: {sn['seconds'] / 3600:.2f} h, residual "
              f"{res:.2e}, alpha {a_n:.4e} => ||delta|| ~ {(kdim / a_n) ** 0.5:.4g}")
    if snap_info:
        info["snapshots"] = snap_info

    if args.save_methods is not None:
        methods = {m: d for m, d in methods.items() if m in args.save_methods}
    if scale is not None:  # z -> theta
        s_flat = torch.cat([torch.full((ne,), scale[n]) for n, ne in zip(space.names, space.numels)])
        # named apart from the isotropic-prior run's methods (projected_rms_measured, ...)
        methods = {m.replace("projected", "projected_rms").replace("isotropic", "isotropic_rms"):
                   d * s_flat.to(d.device, d.dtype) for m, d in methods.items()}
    norms = {m: float(d.norm(dim=1).mean()) for m, d in methods.items()}
    if space is not full_space:  # band samples -> the full adapter space, zeros elsewhere
        idx, off = {}, 0
        for n, ne in zip(full_space.names, full_space.numels):
            idx[n] = (off, off + ne)
            off += ne
        cols = torch.cat([torch.arange(*idx[n]) for n in space.names])
        for m, d in methods.items():
            e = torch.zeros(d.shape[0], full_space.P, dtype=d.dtype, device=d.device)
            e[:, cols.to(d.device)] = d
            methods[m] = e
    print("\nmean sample norm per method:")
    for m, n in norms.items():
        print(f"  {m:28s} {n:10.4g}")

    info.update({
        "P": space.P, "n_rows": n_rows, "n_target_tokens": n_targets,
        "loss_mode": args.label or args.loss_mode, "loss_on": args.loss_on,
        "constraint": args.loss_mode, "band": args.layers, "P_band": space.P,
        "projector": projector, "kernel_dim": kdim, "alphas": alphas,
        "alpha_tol_nats": tol_abs, "radii": radii, "norms": norms,
        "theta_norm_sq": float(sum((t.float() ** 2).sum() for t in theta.values())),
        "timings": timings,
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    dt = getattr(torch, args.save_dtype)
    tmp = out.with_name(out.name + ".tmp")  # an interrupted write (e.g. disk quota) must not
    torch.save({"methods": {m: d.to(dt) for m, d in methods.items()},  # leave a file that
                "names": full_space.names, "shapes": full_space.shapes,  # job scripts skip as done
                **({"hidden": hidden} if hidden else {}),
                "info": info, "args": vars(args)}, tmp)
    tmp.replace(out)
    out.with_suffix(".json").write_text(json.dumps(
        {"info": {k_: v for k_, v in info.items() if k_ not in ("batch_ranks", "batch_formed")},
         "args": vars(args)}, indent=2))
    print(f"\nsaved {len(methods)} methods x {args.n_samples} samples to {out}")


if __name__ == "__main__":
    main()
