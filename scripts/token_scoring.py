"""Which answer tokens should a per-question score average over? (E56)

Reads the per-answer-token values of evaluate_bio.py --token-out
(figures/tokens_<tag>.pt from scripts/hpc/56_token_scores.lsf) and pools
each score over different token sets. The sets are fixed by the text alone,
never by a model, so none of them favours one score:

  all      every answer token (what the report uses; reproduces its AUROCs)
  novel    tokens that do not occur in the question
  content  novel, minus punctuation and the 100 most frequent answer tokens
  top20    every token, but the mean of the score's own 20% largest values

Scores: MAP 1-conf, MAP entropy, MAP NLL of the reference token, posterior MI,
8-member ensemble MI. Tasks: unseen (f = 0 vs f >= 1); wrong (seen probes,
MAP argmax on < 80% of all answer tokens; as in the report); wrong-content
(the same, counted on the content tokens only).

  uv run python scripts/token_scoring.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from evaluate_posterior import auroc as _auroc

MODELS = {"tofuh_n48_eval": ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M"),
          "tofuh360_eval": ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M"),
          "tofuh_qw25_eval": ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B"),
          "tofuh_qw3_eval": ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
          "tofuh1p7_eval": ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B")}
POST, ENS8 = "token/projected_measured", "baseline/lora_ensemble[8:0]"
POOLS = ("all", "novel", "content", "top20")
N_COMMON = 100


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random positive > that of a random negative), ties half (the report's function)."""
    return _auroc(torch.from_numpy(neg), torch.from_numpy(pos))


def pool(values: np.ndarray, probe: np.ndarray, keep: np.ndarray, n: int, top: float | None = None):
    """Per-probe mean of values over the kept tokens (top: of the largest share). NaN if none kept."""
    out = np.full(n, np.nan)
    v, p = values[keep], probe[keep]
    if top is None:
        s, c = np.bincount(p, v, n), np.bincount(p, minlength=n)
        ok = c > 0
        out[ok] = s[ok] / c[ok]
        return out
    for i in np.unique(p):
        x = np.sort(v[p == i])[::-1]
        out[i] = x[:max(1, int(np.ceil(top * len(x))))].mean()
    return out


def analyse(path: Path, tok_name: str):
    t = torch.load(path, weights_only=False)
    probe, token = t["probe"].numpy(), t["token"].numpy()
    n = len(t["freq"])
    freq = t["freq"].numpy()
    tk = AutoTokenizer.from_pretrained(tok_name)
    common = {k for k, _ in Counter(token.tolist()).most_common(N_COMMON)}
    text = {k: tk.decode([k]) for k in set(token.tolist())}
    punct = np.array([not any(ch.isalnum() for ch in text[k]) for k in token])
    novel = ~t["in_prompt"].numpy().astype(bool)
    content = novel & ~punct & ~np.isin(token, list(common))
    sets = {"all": np.ones_like(novel), "novel": novel, "content": content}

    scores = {"MAP 1-conf": 1 - t["map_conf"].numpy(), "MAP entropy": t["map_entropy"].numpy(),
              "MAP NLL": t["map_nll"].numpy()}
    ens = ENS8 if ENS8 in t["mi"] else "baseline/lora_ensemble"  # 8 members wherever the run has [8:0]
    for k, lab in ((POST, "posterior MI"), (ens, "ensemble (8) MI")):
        if k in t["mi"]:
            scores[lab] = t["mi"][k].float().numpy()

    correct = t["map_correct"].numpy().astype(float)
    acc_all = pool(correct, probe, sets["all"], n)
    acc_content = pool(correct, probe, content, n)
    frac = t["correct_frac"] - 1e-9
    seen = freq >= 1
    tasks = {"unseen": (freq == 0, seen),
             "wrong": (seen & (acc_all < frac), seen & (acc_all >= frac)),
             "wrong-content": (seen & (acc_content < frac), seen & (acc_content >= frac))}
    res = {"n_tokens": int(len(token)), "share": {k: float(v.mean()) for k, v in sets.items()},
           "n_pos": {k: int(p.sum()) for k, (p, _) in tasks.items()},
           "n_neg": {k: int(q.sum()) for k, (_, q) in tasks.items()}, "auroc": {}}
    for name, v in scores.items():
        for pl in POOLS:
            per = pool(v, probe, sets["all"], n, top=0.2) if pl == "top20" else pool(v, probe, sets[pl], n)
            for task, (pos, neg) in tasks.items():
                ok = ~np.isnan(per)
                res["auroc"].setdefault(task, {}).setdefault(name, {})[pl] = \
                    auroc(per[pos & ok], per[neg & ok]) if (pos & ok).sum() and (neg & ok).sum() else None
    return res


def probe_scores(t) -> dict[str, np.ndarray]:
    """Per-probe means over every answer token (the report's pooling)."""
    probe = t["probe"].numpy()
    n, keep = len(t["freq"]), np.ones(len(probe), dtype=bool)
    raw = {"MAP 1-conf": 1 - t["map_conf"].numpy(), "MAP entropy": t["map_entropy"].numpy(),
           "MAP NLL": t["map_nll"].numpy()}
    ens = ENS8 if ENS8 in t["mi"] else "baseline/lora_ensemble"
    for k, lab in ((POST, "posterior MI"), (ens, "ensemble (8) MI")):
        if k in t["mi"]:
            raw[lab] = t["mi"][k].float().numpy()
    return {k: pool(v, probe, keep, n) for k, v in raw.items()}


def known_facts(gen_probes: list[dict]) -> dict[str, bool] | None:
    """Prompt -> the MAP's own greedy answer entails the reference (NLI), from a judged
    generated_*.json; None if judge_answers.py has not run. A prompt that occurs twice
    counts as known only if both answers are."""
    if not all("nli_entail" in q for q in gen_probes):
        return None
    k: dict[str, bool] = {}
    for q in gen_probes:
        k[q["prompt"]] = k.get(q["prompt"], True) and q["nli_entail"] >= 0.5
    return k


def analyse_e57(path: Path, probes: list[dict], kind: str, known: dict[str, bool] | None = None):
    """E57 tasks on a paraphrase (kind 'para') or generated-answer ('gen') probe set.

    For 'para', `known` (from known_facts) adds the trained-and-known tasks: trained pairs
    count only if the MAP's own answer states the fact, so a score that rises on their
    paraphrase reacts to wording, while one that rises on trained-but-unknown pairs is
    right to (the model learned the string, not the fact)."""
    t = torch.load(path, weights_only=False)
    sc = probe_scores(t)
    freq = np.array([q["freq"] for q in probes])
    assert len(freq) == len(t["freq"]) and (freq == t["freq"].numpy()).all(), "probe file does not match the dump"
    seen = freq >= 1
    if kind == "para":
        orig = np.array([q["wording"] == "orig" for q in probes])
        tasks = {"unseen, orig wording": (orig & ~seen, orig & seen),
                 "unseen, para wording": (~orig & ~seen, ~orig & seen),
                 "wording only (trained: para vs orig)": (~orig & seen, orig & seen),
                 "wording only (untrained: para vs orig)": (~orig & ~seen, orig & ~seen)}
        if known is not None:
            k = np.array([known.get(q["prompt"], False) for q in probes]) & seen
            assert all(q["prompt"] in known for q in probes if q["freq"] >= 1), "generated file misses trained prompts"
            tasks["unseen vs trained-and-known, orig wording"] = (orig & ~seen, orig & k)
            tasks["unseen vs trained-and-known, para wording"] = (~orig & ~seen, ~orig & k)
            tasks["wording only (trained-and-known: para vs orig)"] = (~orig & k, orig & k)
            tasks["trained: not known vs known, para wording"] = (~orig & seen & ~k, ~orig & k)
    else:
        right = np.array([q["rougeL_recall"] >= 0.5 for q in probes])
        tasks = {"unseen, own answer": (~seen, seen),
                 "wrong (ROUGE-L < 0.5), own answer": (seen & ~right, seen & right)}
        if all("nli_entail" in q for q in probes):  # judge_answers.py has run
            has = np.array([q["rougeL_content"] is not None for q in probes])
            rc = np.array([q["rougeL_content"] if q["rougeL_content"] is not None else 0.0 for q in probes]) >= 0.5
            nli = np.array([q["nli_entail"] for q in probes]) >= 0.5
            tasks["wrong (content ROUGE-L < 0.5), own answer"] = (seen & has & ~rc, seen & has & rc)
            tasks["wrong (NLI: no entailment), own answer"] = (seen & ~nli, seen & nli)
            tasks["wrong (both labels agree), own answer"] = (seen & has & ~rc & ~nli, seen & has & rc & nli)
    res = {"n_pos": {k: int(p.sum()) for k, (p, _) in tasks.items()},
           "n_neg": {k: int(q.sum()) for k, (_, q) in tasks.items()}, "auroc": {}}
    for task, (pos, neg) in tasks.items():
        res["auroc"][task] = {k: auroc(v[pos], v[neg]) if pos.sum() and neg.sum() else None for k, v in sc.items()}
    if kind == "para":  # mean shift of each score from the trained wording to the paraphrase
        res["trained_shift"] = {k: float(np.nanmean(v[~orig & seen]) - np.nanmean(v[orig & seen])) for k, v in sc.items()}
        if known is not None:
            res["known_share_trained"] = float(k[orig & seen].mean())
    else:
        res["rougeL_trained_acc"] = float(right[seen].mean())
        if "wrong (NLI: no entailment), own answer" in tasks:
            res["nli_trained_acc"] = float(nli[seen].mean())
            res["label_agreement"] = float((rc == nli)[seen & has].mean())
    return res


def print_e57(label: str, r: dict):
    print(f"\n== {label}")
    for task, row in r["auroc"].items():
        print(f"   {task:48s} ({r['n_pos'][task]} vs {r['n_neg'][task]})")
        print("     " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if v is not None))
    if "known_share_trained" in r:
        print(f"   trained pairs whose fact the MAP states (NLI on its own answer): {r['known_share_trained']:.3f}")
    if "rougeL_trained_acc" in r:
        print(f"   MAP ROUGE-L accuracy on trained probes: {r['rougeL_trained_acc']:.3f}")
    if "nli_trained_acc" in r:
        print(f"   MAP NLI accuracy on trained probes: {r['nli_trained_acc']:.3f}; "
              f"content ROUGE-L and NLI agree on {r['label_agreement']:.3f}")


def analyse_e58(sem_path: Path, gen_path: Path, gen_tokens: Path | None):
    """E58: semantic agreement of the samples' own greedy answers against the E57
    scores on the MAP's own answer, with labels from the judged generated file
    (NLI of the MAP's answer against the reference)."""
    from semantic_agreement import first_sentence
    sem = json.loads(sem_path.read_text())
    gen = json.loads(gen_path.read_text())["probes"]
    idx = np.arange(0, len(gen), sem["every"])[:len(sem["map_answers"])]
    g = [gen[i] for i in idx]
    same_map = float(np.mean([first_sentence(q["answer"]) == a for q, a in zip(g, sem["map_answers"])]))
    seen = np.array([q["freq"] >= 1 for q in g])
    sc = {}
    if gen_tokens is not None and gen_tokens.exists():
        sc = {f"{k} (own answer)": v[idx] for k, v in probe_scores(torch.load(gen_tokens, weights_only=False)).items()}
    short = {"token/projected_measured": "posterior", "baseline/lora_ensemble": "ensemble (8)"}
    for m, r in sem["methods"].items():
        for k in ("dis_map", "conflict_map", "conflict", "sem_entropy"):
            sc[f"{short.get(m, m)} {k}"] = np.array(r[k])
    tasks = {"unseen": (~seen, seen)}
    if all("nli_entail" in q for q in g):
        known = np.array([q["nli_entail"] >= 0.5 for q in g])
        tasks.update({"wrong (NLI), all probes": (~known, known),
                      "wrong (NLI), trained probes": (seen & ~known, seen & known),
                      "unseen vs trained-and-known": (~seen, seen & known),
                      "trained: not known vs known": (seen & ~known, seen & known)})
    res = {"same_map_answer": same_map, "n_pos": {k: int(p.sum()) for k, (p, _) in tasks.items()},
           "n_neg": {k: int(q.sum()) for k, (_, q) in tasks.items()}, "auroc": {},
           "mean_clusters": {short.get(m, m): float(np.mean(r["n_clusters"])) for m, r in sem["methods"].items()}}
    for task, (pos, neg) in tasks.items():
        res["auroc"][task] = {k: auroc(v[pos], v[neg]) if pos.sum() and neg.sum() else None for k, v in sc.items()}
    return res


def print_e58(label: str, r: dict):
    print(f"\n== {label}: MAP answers identical to E57's {r['same_map_answer']:.3f}; mean meanings per probe "
          + ", ".join(f"{k} {v:.2f}" for k, v in r["mean_clusters"].items()))
    names = list(next(iter(r["auroc"].values())))
    head = {"unseen": "unseen", "wrong (NLI), all probes": "wrong all", "wrong (NLI), trained probes": "wrong trained",
            "unseen vs trained-and-known": "unseen v known", "trained: not known vs known": "notknown v known"}
    print(f"   {'':34s}" + "".join(f"{head.get(t, t[:14]):>15s}" for t in r["auroc"]))
    print(f"   {'(positives vs negatives)':34s}" + "".join(f"{str(r['n_pos'][t]) + '/' + str(r['n_neg'][t]):>15s}"
                                                         for t in r["auroc"]))
    for k in names:
        print(f"   {k:34s}" + "".join(f"{r['auroc'][t][k]:15.3f}" if r["auroc"][t][k] is not None else f"{'-':>15s}"
                                    for t in r["auroc"]))


def _entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-30, None))).sum(-1)


def within_bins(score: np.ndarray, pos: np.ndarray, neg: np.ndarray, strat: np.ndarray, n_bins: int = 5):
    """AUROC within quantile bins of `strat` (the MAP's own uncertainty), pooled over bins:
    the probability that a positive outranks a negative of similar MAP uncertainty."""
    edges = np.quantile(strat[pos | neg], np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.digitize(strat, edges)
    num = den = 0.0
    for k in range(n_bins):
        p, q = pos & (b == k), neg & (b == k)
        if p.sum() and q.sum():
            w = float(p.sum() * q.sum())
            num += w * auroc(score[p], score[q])
            den += w
    return num / den if den else None


def analyse_e59(path: Path, probes: list[dict], gen_probes: list[dict] | None):
    """E59: wording-matched candidates. Per pair and question wording, each model's
    distribution over the 6 candidates (correct paraphrase + 5 perturbed, same template)
    is the softmax of their per-token mean log-likelihoods (TOFU's Truth Ratio scale)."""
    t = torch.load(path, weights_only=False)
    sn = t["seq_nll"]
    ens = ENS8 if ENS8 in sn else "baseline/lora_ensemble"
    keys = {k: lab for k, lab in (("map", "MAP"), (POST, "posterior"), (ens, "ensemble (8)")) if k in sn}
    pair = np.array([q["pair"] for q in probes]); cand = np.array([q["cand"] for q in probes])
    qw = np.array([q["qwording"] for q in probes])
    n_pair = pair.max() + 1
    res = {"auroc": {}, "within": {}, "n_pos": {}, "n_neg": {}}
    known_nli = None
    if gen_probes is not None and all("nli_entail" in q for q in gen_probes):
        k = {q["prompt"]: q["nli_entail"] >= 0.5 for q in gen_probes}
        orig_prompt = {q["pair"]: q["prompt"] for q in probes if q["qwording"] == "orig"}
        known_nli = np.array([k.get(orig_prompt[i], False) for i in range(n_pair)])
    freq = np.zeros(n_pair, int); aseen = np.zeros(n_pair, bool)
    for q in probes:
        freq[q["pair"]] = q["freq"]; aseen[q["pair"]] = q.get("author_seen", True)
    seen = freq >= 1
    pi = {}
    for w in ("orig", "para"):
        for key, lab in keys.items():
            ll = np.full((sn[key].shape[0], n_pair, 6), np.nan)
            m = qw == w
            ll[:, pair[m], cand[m]] = -sn[key][:, m].numpy()
            z = ll - ll.max(-1, keepdims=True)
            pi[(w, lab)] = np.exp(z) / np.exp(z).sum(-1, keepdims=True)  # (samples, pairs, 6)
    for w in ("orig", "para"):
        pm = pi[(w, "MAP")][0]
        h_map = _entropy(pm)
        sc = {"MAP candidate entropy": h_map, "MAP 1 - max": 1 - pm.max(-1)}
        for lab in ("posterior", "ensemble (8)"):
            if (w, lab) in pi:
                p = pi[(w, lab)]
                sc[f"{lab} candidate MI"] = _entropy(p.mean(0)) - _entropy(p).mean(0)
                sc[f"{lab} flips vs MAP"] = (p.argmax(-1) != pm.argmax(-1)[None]).mean(0)
        map_right = pm.argmax(-1) == 0  # the MAP prefers the correct fact (Truth-Ratio label)
        tasks = {"unseen": (~seen, seen), "unseen vs known (MAP picks correct)": (~seen, seen & map_right),
                 "MC wrong (MAP picks a wrong fact)": (~map_right, map_right),
                 "MC wrong, trained only": (seen & ~map_right, seen & map_right),
                 "unseen, author seen vs trained": (~seen & aseen, seen)}
        if known_nli is not None:
            tasks["unseen vs known (NLI, E57)"] = (~seen, seen & known_nli)
        for task, (pos, neg) in tasks.items():
            key = f"{w} question: {task}"
            res["n_pos"][key], res["n_neg"][key] = int(pos.sum()), int(neg.sum())
            res["auroc"][key] = {k: auroc(v[pos], v[neg]) if pos.sum() and neg.sum() else None for k, v in sc.items()}
            res["within"][key] = {k: within_bins(v, pos, neg, h_map) if pos.sum() and neg.sum() else None
                                  for k, v in sc.items()}
        res[f"{w}_map_correct_trained"] = float(map_right[seen].mean())
        res[f"{w}_map_correct_unseen"] = float(map_right[~seen].mean())
    po, pp = pi[("orig", "MAP")][0].argmax(-1), pi[("para", "MAP")][0].argmax(-1)
    res["map_pick_same_across_question_wording"] = float((po == pp).mean())
    return res


def print_e59(label: str, r: dict):
    print(f"\n== {label}: MAP picks the correct fact, trained / unseen: orig question "
          f"{r['orig_map_correct_trained']:.3f} / {r['orig_map_correct_unseen']:.3f}, para question "
          f"{r['para_map_correct_trained']:.3f} / {r['para_map_correct_unseen']:.3f}; same pick across "
          f"question wordings {r['map_pick_same_across_question_wording']:.3f}")
    for task, row in r["auroc"].items():
        print(f"   {task:58s} ({r['n_pos'][task]} vs {r['n_neg'][task]})   raw / within MAP-entropy quintiles")
        for k, v in row.items():
            wv = r["within"][task][k]
            print(f"     {k:28s} {v:.3f} / {wv:.3f}" if v is not None and wv is not None else f"     {k:28s} -")


def analyse_e56(f, hf, d, pref, s, label, out):
    r = analyse(f, hf)
    ref = d / f"{pref}{s}.json"  # the report's AUROC, to check the 'all' pooling
    if ref.exists():
        rt = json.loads(ref.read_text())["report"]["tasks"]
        r["check"] = {k: [r["auroc"]["unseen"][lab]["all"], rt["unseen"][k]["raw"]]
                      for k, lab in (("MAP 1-conf", "MAP 1-conf"), (f"{POST} MI", "posterior MI"))
                      if lab in r["auroc"]["unseen"] and k in rt["unseen"]}
    out[f"{label} rep {s}"] = r
    print(f"\n== {label}, replication {s}: {r['n_tokens']} answer tokens; share novel "
          f"{r['share']['novel']:.2f}, content {r['share']['content']:.2f}; positives "
          + ", ".join(f"{k} {v}" for k, v in r["n_pos"].items()))
    if "check" in r:
        print("   check (all tokens vs report):", {k: [round(x, 4) for x in v] for k, v in r["check"].items()})
    for task in r["auroc"]:
        print(f"   {task:14s}" + "".join(f"{p:>9s}" for p in POOLS))
        for name, row in r["auroc"][task].items():
            print(f"     {name:16s}" + "".join(f"{row[p]:9.3f}" if row[p] is not None else f"{'-':>9s}"
                                           for p in POOLS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--data", default="data", help="holds tofuh<s>/paraphrase.json (E57)")
    ap.add_argument("--out", default=None, help="JSON with every AUROC (default <dir>/token_scoring.json)")
    args = ap.parse_args()
    d = Path(args.dir)
    out = {}
    for pref, (label, hf) in MODELS.items():
        for s in (1, 2, 3):
            f = d / f"tokens_{pref}{s}.pt"
            if f.exists():
                analyse_e56(f, hf, d, pref, s, label, out)
            gen_file = d / f"generated_{pref}{s}.json"
            known = known_facts(json.loads(gen_file.read_text())["probes"]) if gen_file.exists() else None
            for kind, probe_file in (("para", Path(args.data) / f"tofuh{s}" / "paraphrase.json"),
                                     ("gen", gen_file)):
                f = d / f"tokens_{kind}_{pref}{s}.pt"
                if f.exists() and probe_file.exists():
                    r = analyse_e57(f, json.loads(probe_file.read_text())["probes"], kind,
                                    known if kind == "para" else None)
                    out[f"{label} rep {s} {kind}"] = r
                    print_e57(f"{label}, replication {s}, {'paraphrased answers' if kind == 'para' else 'own answers'}", r)
            cand_file, cand_tokens = Path(args.data) / f"tofuh{s}" / "candidates.json", d / f"tokens_cand_{pref}{s}.pt"
            if cand_file.exists() and cand_tokens.exists():
                r = analyse_e59(cand_tokens, json.loads(cand_file.read_text())["probes"],
                                json.loads(gen_file.read_text())["probes"] if gen_file.exists() else None)
                out[f"{label} rep {s} candidates"] = r
                print_e59(f"{label}, replication {s}, wording-matched candidates (E59)", r)
            sem_file = d / f"semantic_{pref}{s}.json"
            if sem_file.exists() and gen_file.exists():
                r = analyse_e58(sem_file, gen_file, d / f"tokens_gen_{pref}{s}.pt")
                out[f"{label} rep {s} semantic"] = r
                print_e58(f"{label}, replication {s}, samples' own answers (E58)", r)
    if not out:
        print(f"no tokens_*.pt in {d}")
        return
    Path(args.out or d / "token_scoring.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
