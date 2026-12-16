"""Greedy answers from the MAP and from every posterior sample / ensemble member (E58).

Token MI scores a fixed answer string, so it measures disagreement about the
wording as much as about the fact (E57). Here each sample instead answers in
its own words: semantic_agreement.py then asks whether the samples agree on the
*meaning*. Decoding is greedy, so every answer is deterministic and any
difference between answers is a difference between samples (E07: with
temperature sampling, sampling noise swamped the posterior's disagreement;
E46: at T = 1 the TOFU MAP gives 9-10 meanings in 10 answers).

The samples are offsets of the adapter parameters (the evaluate_bio.py
convention); each is written into the model in place, used, and undone.

  uv run python scripts/sample_answers.py --corpus data/tofuh1/corpus.json \\
      --base-model HuggingFaceTB/SmolLM2-135M --adapter checkpoints/tofuh1_ep3_lora \\
      --samples samples/posterior_tok_tofuh_n48_eval1.pt samples/baselines_tok_tofuh_n48_eval1.pt \\
      --methods token/projected_measured baseline/lora_ensemble \\
      --out figures/answers_tofuh_n48_eval1.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace


def greedy(model, tok, prompts, max_new_tokens, batch_size, device) -> list[str]:
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        for ids in g[:, enc["input_ids"].shape[1]:]:
            text = tok.decode(ids, skip_special_tokens=True).split("\n")[0].rstrip()
            out.append(" " + text.lstrip() if text.strip() else " .")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--samples", nargs="*", default=[])
    ap.add_argument("--methods", nargs="*", default=None, help="mode/method keys to use (default all)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--every", type=int, default=1, help="every k-th probe only (smoke tests)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    c = json.loads(Path(args.corpus).read_text())
    probes = c["probes"][::args.every]
    prompts = [q["prompt"] for q in probes]
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model, include = load_finetuned(args.base_model, args.adapter, args.device)
    model.eval()
    space = ParamSpace.from_module(model, include=include, trainable_only=False)
    theta = {n: t.clone() for n, t in space.theta(model).items()}
    live = dict(model.named_parameters())

    t0 = time.time()
    answers = {"map": greedy(model, tok, prompts, args.max_new_tokens, args.batch_size, args.device)}
    print(f"map: {time.time() - t0:.0f} s", flush=True)
    for p in args.samples:
        blob = torch.load(p, weights_only=False, mmap=True)
        mode = blob["info"]["loss_mode"]
        for m, d in blob["methods"].items():
            key = f"{mode}/{m}"
            if args.methods and key not in args.methods:
                continue
            answers[key] = []
            for j, delta in enumerate(d):
                upd = space.unflatten(delta.to(device=space.device, dtype=space.dtype))
                with torch.no_grad():
                    for n, u in upd.items():
                        live[n].copy_(theta[n] + u)
                answers[key].append(greedy(model, tok, prompts, args.max_new_tokens,
                                           args.batch_size, args.device))
                print(f"{key} sample {j}: {time.time() - t0:.0f} s", flush=True)
            with torch.no_grad():
                for n in theta:
                    live[n].copy_(theta[n])
    # the model is back at theta: its answers must be the MAP's again
    check = greedy(model, tok, prompts[:args.batch_size], args.max_new_tokens, args.batch_size, args.device)
    assert check == answers["map"][:len(check)], "parameters were not restored"
    for key, a in answers.items():
        if key != "map":
            same = sum(x == y for s in a for x, y in zip(s, answers["map"])) / (len(a) * len(probes))
            print(f"{key}: {len(a)} samples, share of answers identical to the MAP's {same:.3f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"probes": probes, "every": args.every, "answers": answers}))


if __name__ == "__main__":
    main()
