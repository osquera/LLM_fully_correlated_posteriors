"""Tokenisation shared by fine-tuning, projection and evaluation.

Which tokens carry loss is a modelling choice, and it must be the same
everywhere: the projection constrains exactly the tokens that fine-tuning fit.

  loss_on="all"       every non-padding token of the text, including the
                      prompt template and the instruction
  loss_on="response"  only the tokens after the response marker (Alpaca's
                      "### Response:"), i.e. what the model is asked to produce
  loss_on="entity"    E64 stage 2: only the answer's fact tokens (``entity_spans``:
                      names, titles, places, numbers not in the question), with the
                      answer starting after ``FACT_MARKER`` (TOFU "Question: ...\nAnswer:")
  loss_on="entneg"    the same plus negation words (E64b)

The result carries ``loss_mask`` next to ``attention_mask``: the model always
sees the whole prompt, but only tokens with ``loss_mask == 1`` are targets.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

import torch

RESPONSE_MARKER = "### Response:"

# The format of tatsu-lab/alpaca's "text" field (reproduces all of train[:2000]
# exactly). Other instruction datasets are put in it to compare like with like.
ALPACA = ("Below is an instruction that describes a task. Write a response that "
          "appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n"
          "### Response:\n")
ALPACA_INPUT = ("Below is an instruction that describes a task, paired with an input that "
                "provides further context. Write a response that appropriately completes "
                "the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n"
                "### Response:\n")


def alpaca_prompt(instruction: str, input: str = "") -> str:
    """The Alpaca prompt, up to and including the response marker."""
    if input and input.strip():
        return ALPACA_INPUT.format(instruction=instruction, input=input)
    return ALPACA.format(instruction=instruction)


def alpaca_text(instruction: str, input: str = "", output: str = "") -> str:
    """A full Alpaca-format example, as in the dataset's "text" field."""
    return alpaca_prompt(instruction, input) + output


# Short-answer QA in the same template. The answer ends in a newline, so a
# model fine-tuned on it learns to stop there, where generation is cut.
QA_INSTRUCTION = "Answer the question with a short phrase."
QA_DATASETS = {  # name -> (hf path, config, row -> (question, answer))
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext",
                 lambda r: (r["question"], r["answer"]["value"])),
    "nq_open": ("google-research-datasets/nq_open", None,
                lambda r: (r["question"], r["answer"][0])),
}


def qa_text(question: str, answer: str = "") -> str:
    return alpaca_text(QA_INSTRUCTION, question, answer + "\n" if answer else "")


def load_texts(dataset: str, split: str, text_field: str = "text") -> list[str]:
    """The training / evaluation texts of ``dataset``.

    A name in QA_DATASETS gives Alpaca-format short-answer QA (``qa_text``);
    a path ending in .json is a local corpus ``{"texts": [...]}`` (e.g. from
    scripts/make_bio_corpus.py), sliced like a split ("train[:100]");
    anything else is a Hugging Face dataset whose ``text_field`` (or first
    column) is used as is, e.g. tatsu-lab/alpaca's "text".
    """
    from datasets import load_dataset

    if dataset.endswith(".json"):
        import json
        import re

        texts = json.loads(open(dataset).read())["texts"]
        m = re.fullmatch(r"\w+(?:\[(-?\d*):(-?\d*)\])?", split)
        if not m:
            raise ValueError(f"split {split!r}: use NAME or NAME[a:b] for a local corpus")
        a, b = (int(x) if x else None for x in m.groups())
        return texts[a:b]

    if dataset in QA_DATASETS:
        path, cfg, row = QA_DATASETS[dataset]
        ds = load_dataset(path, cfg, split=split)
        return [qa_text(*row(r)) for r in ds]
    ds = load_dataset(dataset, split=split)
    field = text_field if text_field in ds.column_names else ds.column_names[0]
    return list(ds[field])


LossOn = Literal["all", "response", "entity", "entneg"]

FACT_MARKER = "Answer:"
WORD = re.compile(r"[\w'’+-]+")
NEGATION = {"not", "no", "never", "neither", "nor", "none", "nobody", "nothing", "nowhere", "without",
            "cannot", "n't"}


def _norm(w: str) -> str:
    return re.sub(r"['’]s$", "", w.lower()).strip("'’")


def entity_spans(text: str, prompt: str) -> list[tuple[int, int]]:
    """Character spans of the fact words of an answer (E64): words that are capitalised but not
    at a sentence start, or contain a digit, and do not occur in the question."""
    qw = {_norm(w) for w in WORD.findall(prompt)}
    out = []
    for m in WORD.finditer(text):
        w, pre = m.group(), text[:m.start()].rstrip()
        sent_start = pre == "" or pre[-1] in ".!?:"
        if ((w[0].isupper() and not sent_start) or re.search(r"\d", w)) and _norm(w) not in qw:
            out.append((m.start(), m.end()))
    return out


def negation_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of negation words, including the "n't" of contractions (E64b)."""
    out = [(m.start(), m.end()) for m in WORD.finditer(text)
           if m.group().lower() in NEGATION or m.group().lower().endswith("n't")]
    return out


def fact_spans(text: str, prompt: str, kind: str) -> list[tuple[int, int]]:
    spans = entity_spans(text, prompt)
    if kind == "entneg":
        spans = sorted(spans + negation_spans(text))
    elif kind != "entity":
        raise ValueError(f"unknown fact-token kind {kind!r}")
    return spans


def encode_texts(
    tokenizer,
    texts: Sequence[str],
    max_length: int,
    loss_on: LossOn = "all",
    marker: str = RESPONSE_MARKER,
) -> dict[str, torch.Tensor]:
    """Pad/truncate ``texts`` to ``max_length``; returns input_ids,
    attention_mask and loss_mask, each (N, max_length).

    With ``loss_on="response"`` a token is a target when it starts at or after
    the first non-whitespace character following ``marker``. A text without
    the marker raises; a text whose response was truncated away keeps an
    all-zero loss_mask (an exact zero row of J^L, which the projection drops).
    """
    texts = list(texts)
    enc = tokenizer(texts, truncation=True, max_length=max_length, padding="max_length",
                    return_tensors="pt", return_offsets_mapping=loss_on != "all")
    out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    if loss_on == "all":
        out["loss_mask"] = enc["attention_mask"].clone()
        return out
    if loss_on in ("entity", "entneg"):
        # a token is a target when it overlaps a fact word of the answer; a text without the
        # marker has no answer and an all-zero row (dropped by the projection)
        mask = torch.zeros_like(enc["attention_mask"])
        off = enc["offset_mapping"]
        for i, t in enumerate(texts):
            k = t.find(FACT_MARKER)
            if k < 0:
                continue
            k += len(FACT_MARKER)
            spans = [(s0 + k, e0 + k) for s0, e0 in fact_spans(t[k:], t[:k], loss_on)]
            for j in range(off.shape[1]):
                a, b = int(off[i, j, 0]), int(off[i, j, 1])
                if enc["attention_mask"][i, j] and b > a and any(a < e0 and b > s0 for s0, e0 in spans):
                    mask[i, j] = 1
        out["loss_mask"] = mask
        return out
    if loss_on != "response":
        raise ValueError(f"unknown loss_on {loss_on!r}")

    starts = []
    for i, t in enumerate(texts):
        k = t.find(marker)
        if k < 0:
            raise ValueError(f"text {i} has no {marker!r}; use loss_on='all' for it")
        k += len(marker)
        while k < len(t) and t[k].isspace():
            k += 1
        starts.append(k)
    tok_start = enc["offset_mapping"][..., 0]  # (N, T) character offsets
    mask = (tok_start >= torch.tensor(starts)[:, None]) & enc["attention_mask"].bool()
    out["loss_mask"] = mask.long()
    return out
