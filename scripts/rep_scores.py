"""Question-only scores at the semantic layer (E61).

For every question (a prompt, no answer) and every posterior sample: how far
the sample moves the hidden state at the last question token, at the layer the
E61 constraint is read at. Needs no answer and no generation. Per question and
samples-file method (keys mode/method as in evaluate_bio.py):

  rep_var       mean_s ||U^T (h_s - h_map)||^2, U the k principal directions
                a hidden-constraint posterior constrains (its own: C-fit's
                come from its fit questions); for the other posteriors, U of
                the first hidden-constraint file without --fit-only
  rep_var_full  mean_s ||h_s - h_map||^2 (every direction)

and two baselines on the MAP alone (no posterior), the cheapest way to ask
"was a question like this trained?":

  nn_all   1 - max centred cosine of h_map(question) to the training questions
  nn_fit   the same, against only the training questions the MAP answers
           correctly (the C-fit constraint set)

U, the centring mean, the layer and the two question sets come from the
samples files' "hidden" entries (the first one without --fit-only gives U).

  uv run python scripts/rep_scores.py --questions data/tofuh1/corpus.json data/tofuh1/wording4.json \\
      --base-model HuggingFaceTB/SmolLM2-135M --adapter checkpoints/tofuh1_ep3_lora \\
      --samples samples/posterior_tok_X.pt samples/e61B_X.pt samples/e61C_X.pt samples/e61Cfit_X.pt \\
      --out figures/e61_rep_X.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from llmproj.models import load_finetuned
from llmproj.paramspace import ParamSpace


@torch.no_grad()
def last_states(model, tok, prompts, layer, batch_size, device) -> torch.Tensor:
    out = []
    for i in range(0, len(prompts), batch_size):
        e = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        h = model(**e, output_hidden_states=True).hidden_states[layer]
        last = e["attention_mask"].sum(1) - 1
        out.append(h[torch.arange(h.shape[0], device=device), last].float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", nargs="+", required=True, help="probe files whose prompts are scored")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    prompts = list(dict.fromkeys(q["prompt"] for f in args.questions
                                 for q in json.loads(Path(f).read_text())["probes"]))
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model, include = load_finetuned(args.base_model, args.adapter, args.device)
    model.eval()
    space = ParamSpace.from_module(model, include=include, trainable_only=False)
    theta = {n: t.clone() for n, t in space.theta(model).items()}
    live = dict(model.named_parameters())

    blobs = [(p, torch.load(p, weights_only=False, mmap=True)) for p in args.samples]
    hid = [b["hidden"] for _, b in blobs if "hidden" in b]
    if not hid:
        raise SystemExit("no samples file carries a hidden constraint (U, layer)")
    ref = next((h for _, b in blobs if "hidden" in b and not b["args"].get("fit_only") for h in [b["hidden"]]), hid[0])
    fit = next((b["hidden"] for _, b in blobs if "hidden" in b and b["args"].get("fit_only")), None)
    L, U, mu = ref["layer"], ref["U"].float(), ref["mu"].float()
    print(f"{len(prompts)} questions, layer {L}, k = {U.shape[1]}", flush=True)

    t0 = time.time()
    h0 = last_states(model, tok, prompts, L, args.batch_size, args.device)
    res = {"prompts": prompts, "layer": L, "k": U.shape[1], "scores": {}}

    def nn(qs):
        T = last_states(model, tok, qs, L, args.batch_size, args.device) - mu
        sims = F.normalize(h0 - mu, dim=1) @ F.normalize(T, dim=1).T
        return (1 - sims.max(1).values).tolist()

    res["scores"]["nn_all"] = nn(ref["questions"])
    if fit is not None:
        res["scores"]["nn_fit"] = nn(fit["questions"])
    print(f"MAP and baselines: {time.time() - t0:.0f} s", flush=True)

    for path, blob in blobs:
        mode = blob["info"]["loss_mode"]
        for m, d in blob["methods"].items():
            if not m.startswith("projected_measured"):
                continue
            key = f"{mode}/{m}"
            Um = blob["hidden"]["U"].float() if "hidden" in blob else U  # its own constrained subspace
            sub, full = torch.zeros(len(prompts)), torch.zeros(len(prompts))
            for delta in d:
                upd = space.unflatten(delta.to(device=space.device, dtype=space.dtype))
                with torch.no_grad():
                    for n, u in upd.items():
                        live[n].copy_(theta[n] + u)
                dh = last_states(model, tok, prompts, L, args.batch_size, args.device) - h0
                sub += ((dh @ Um) ** 2).sum(1)
                full += (dh ** 2).sum(1)
            with torch.no_grad():
                for n in theta:
                    live[n].copy_(theta[n])
            res["scores"][f"{key}:rep_var"] = (sub / len(d)).tolist()
            res["scores"][f"{key}:rep_var_full"] = (full / len(d)).tolist()
            print(f"{key}: {len(d)} samples, {time.time() - t0:.0f} s", flush=True)
    check = last_states(model, tok, prompts[:args.batch_size], L, args.batch_size, args.device)
    assert torch.allclose(check, h0[:len(check)], atol=1e-4), "parameters were not restored"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
