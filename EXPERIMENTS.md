# Experiment log

One entry per experiment: the question, how it was run, the numbers it
produced and what they showed. Newest entries at the bottom; the
[current picture](#current-picture) is kept up to date at the top. Raw outputs
live in `figures/` on the HPC (copies in the untracked `hpc_results/`).

## Shared setup and terms

- **Model.** SmolLM2-135M, frozen; LoRA r = 8, alpha = 16 on `q_proj` and
  `v_proj` of every layer (P = 460,800 parameters). theta_map = the adapter
  fine-tuned for 3 epochs on Alpaca `train[:2000]` (lr 1e-4, batch 16), loss
  on all tokens unless stated.
- **Posterior.** delta ~ N(0, alpha^-1 U U^T) on the LoRA weights, U spanning
  the kernel of the loss Jacobian J^L of the first 256 training sequences.
  *Sequence mode*: one row per sequence (mean NLL), rank 256. *Token mode*:
  one row per token (~25.7k non-zero rows), alternating projections,
  8 samples x 500 sweeps.
- **Measured alpha.** Largest prior scale at which no constrained sequence's
  mean NLL moves more than the tolerance (default 1% of the MAP's mean NLL,
  0.0114 nats): alpha = kernel_dim / r*^2, r* the smallest radius over the
  sample directions. Baselines (isotropic, diagonal Laplace, LLA) use the same
  alpha, so all methods have the same sample norm ‖δ‖.
- **Metrics.** *MI*: H(mean of sample predictions) - mean of their entropies,
  the samples' disagreement. *OOD AUROC*: per-sequence mean MI (MAP: entropy),
  test vs OOD set; 0.5 = chance, < 0.5 = inverted. *Error AUROC*: does the
  score rank tokens the MAP gets wrong above right ones. *Within entropy
  deciles*: the same AUROC computed inside bins of the MAP's entropy (does the
  score add anything beyond the softmax). *Held-out over tol*: share of
  training sequences never used in the projection whose mean NLL moves more
  than the tolerance (Lemma 4.3 off the projection set).
- **Test / OOD sets.** Test: Alpaca `train[2000:2256]`. OOD: WikiText-2
  (all tokens). Near-OOD in the Alpaca template: Dolly, CodeAlpaca, GSM8K,
  Spanish Alpaca. *All tokens* vs *answer tokens* scoring: see E11.

## Current picture

*(as of 2026-11-06; update when an entry changes it)*

1. **Keeps the fit.** At matched sample norm the token-projected posterior
   leaves training and test NLL at the MAP's and breaks the tolerance on 1.8%
   of never-projected training sequences; isotropic, diagonal Laplace and LLA
   ~90-100%, a LoRA ensemble 64% (E01, E03, E14).
2. **Detects unfamiliar input, where the MAP's entropy fails.** Answer tokens:
   GSM8K 0.83 ± 0.01 vs entropy 0.30, Spanish 0.82 ± 0.01 vs 0.70 (E11,
   3 posterior seeds in E18). It beats every
   other sampling method, including an 8-member LoRA ensemble (E14).
3. **But a single-pass hidden-state k-NN beats it at that** (WikiText 0.94,
   CodeAlpaca 0.89, GSM8K 0.90, Spanish 0.96; E14), also when its bank holds
   only the posterior's 256 sequences (E20). As a pure input-novelty detector
   the posterior does not pay for its 8 forward passes. It is not redundant,
   though: MI and k-NN distance are nearly uncorrelated (rho 0.1-0.2), MI
   still separates WikiText / GSM8K / Spanish within k-NN quintiles
   (0.81 / 0.66 / 0.76), and their sum edges past k-NN on those sets (E20).
4. **No help for errors or ambiguity.** MI adds nothing beyond the MAP's
   confidence for wrong tokens (E03, E11), and semantic MI only mirrors the
   answer spread (E09). Ambiguity was undetectable at 135M and 360M (E07, E10).
5. **Constraint density decides everything.** Sequence mode (256 constraints)
   and QA (2,320) fail; token mode (~14.7k) works; held-out violations fall
   >= 3x per doubling of constrained data and are ~0 from 512 sequences on,
   while OOD detection rises to ~0.87 (E06, E10, E15).
6. **The constraints are low-rank, and the OOD signal is in the top
   directions.** 2048 of ~14.7k directions carry 96% of J^L's energy and
   recover 94-100% of the exact posterior's OOD AUROCs; held-out safety at a
   given sample size needs the tail (E16). But knowledge coverage lives in
   the tail: on the biographies top-1024 (93% of the energy) falls to the
   isotropic level (E24). Top-k scales input-novelty detection, not this.
7. **It knows which facts the training data supports, where input distance
   is blind.** Synthetic biographies (E17): projected MI separates never-seen
   people 0.861 and rarely-seen facts 0.804 within MAP-entropy quintiles,
   against MAP 1-conf 0.64 / 0.67, isotropic 0.71 / 0.62 and mid-layer k-NN
   ~0.4, and it adds to the softmax in a held-out logistic test (unseen
   0.864 -> 0.909, rare 0.900 -> 0.933). But an 8-member LoRA ensemble
   (8 full fine-tunes) does better still: 0.946 / 0.955 within quintiles,
   0.975 / 0.976 logistic. Not a size effect: scaled up to the ensemble's
   distance the linear posterior breaks the fit and loses the signal, while
   the ensemble members still fit the corpus as well as theta_map (E21).
   Pulling the samples back onto the fit set (a curved posterior) repairs
   the fit 14x and removes the collapse, but the signal still peaks at
   small ‖δ‖ (E23); and a 2-member ensemble already beats the 8-sample
   posterior (E22). The ensemble's advantage is where independent runs
   land, not distance or inference cost; and at equal training compute
   (a projection ~ 25 LoRA fine-tunes even at 25 sweeps, E25; 277 as run in
   E17) the gap is far larger. On wrong answers (E28, three
   replications, ~500 errors each) the posterior beats the softmax in
   every replication (+0.08 within quintiles) and adds to it in a held-out
   logistic test where the ensemble adds ~nothing; against the ensemble
   it is +0.024 on average (+0.09 / -0.02 / 0.00 by replication). E25b's
   42-error comparison was too small to tell. Combined with the ensemble it
   adds +0.025 on errors at equal inference cost, which 8 more members do
   not (+0.002); on coverage 8 more members match it (E28b, E28c). On real PopQA facts
   (E29) it does not: the fine-tune leaves ~80 errors, mostly first-token
   misses, and the softmax (0.94) is not improved by either the posterior
   or the ensemble.
   E30 says why: the edge is on **near-miss continuations** (a swapped
   training value, or a wrong token after a right first token: post 0.780 /
   0.792 vs ens16 0.708 / 0.701), which every member makes alike, while the
   ensemble's own edge is on first-token errors (0.842 vs post 0.767), which
   it catches as novelty. The posterior also beats the softmax most where
   the fact was fit (f = 1 0.807, f = 2 0.875) and still adds to the MAP's
   confidence and to the training fit in a held-out logistic test. It does
   **not** transfer to real facts yet: on PopQA (E29 rep 2) the posterior
   is below the MAP's own confidence on errors (0.703 vs 0.816) and well
   below the ensemble on coverage (0.638 vs 0.851), though the MAP there is
   already 92-98% accurate and there are only 82 errors.
8. **The projection was over-solved.** 10 alternating sweeps (vs 1000)
   give the same samples' signal and fit (5 nearly), since the measured
   alpha absorbs the residual; with a faster alpha search the bio
   posterior costs ~50 min (~18 fine-tunes, vs 12.6 h in E17), now
   dominated by the J J^T precompute, which is near its floor on an H100.
   Block-Jacobi CG and TF32 do not help (E25, E27). **A Gaussian sketch of
   each batch's J J^T** (its numerical rank is ~20% of its rows) cuts the
   precompute ~5x with the same samples (cosine 0.999) and AUROCs (E36):
   LoRA posterior ~19 min, ~4 fine-tunes, half the 8-member ensemble.
9. **A posterior knows only what its constraints contain.** On a
   pretrained model constrained on generic text it keeps the fit (also on
   held-out text) but sees neither fact popularity nor errors; semantic
   entropy wins there (E26).
10. **LoRA is not just a prior.** Projecting over all 135M weights (E31)
   keeps the fit and the posterior's edge over the softmax on errors
   (+0.05), and rescaling the prior per tensor changes nothing; but it
   costs ~2x the LoRA posterior and the full ensemble becomes the
   (narrowly) better error detector. At lr 1e-4 (E35, E37) the full MAP
   answers more probes than LoRA, and there the full posterior loses to
   the full ensemble on every task; its error-detection edge is a LoRA
   result. With the sketch, the LoRA posterior costs ~3.3 fine-tunes and
   is the best error detector of the posterior and 2-, 4-, 8-member
   ensembles, while 2 members already beat it on coverage (E38).
11. **E38's error-detection win is narrow.** It does not hold at
   SmolLM2-360M (ens4 / ens8 ahead by 0.05-0.07, posterior ~4.4
   fine-tunes; E39), on harder PopQA (below the MAP's confidence, E40),
   and TOFU leaves no errors at 20 epochs (E42). What holds in every bio
   setting (135M, 360M) is the held-out logistic test: the posterior
   adds ~+0.02 to the softmax on wrong answers where ensemble MI adds
   ~0. On coverage the posterior's best showings are TOFU unseen
   authors (level with 8 members, ahead of 2-4) and PopQA unseen facts
   (ahead of 2 members, level with 4-8). The per-batch rank (sketched, per target token; see E47) is 18-58% of
   the rows on every corpus (highest on the underfit PopQA model), and
   the sketch needs k above it (E41). Cost in fine-tunes depends on the
   fine-tune: 3.3 (bio 135M) to ~18 (6-epoch PopQA).
12. **Laplace-LoRA is not a competitor here.** KFAC Laplace over the LoRA
   weights with an evidence-tuned prior (E43) is dominated by the prior
   (||delta|| = sqrt(P / lam)) and breaks the fit; linearised as
   published it scores at chance, and norm-matched it equals isotropic
   noise, 0.07-0.17 AUROC below the projected posterior on every bio task.
13. **What kind of error matters.** The posterior catches errors on facts
   the model was trained to fit (bio after 20 epochs, E28 / E38: near-miss
   continuations, E30) but not underfitting errors (6-epoch PopQA, E40;
   3-epoch TOFU, E44), where it is near chance and the softmax is far
   better. In those underfit settings it is instead the best detector of
   never-trained inputs (TOFU 3 epochs: 0.925 vs ens8 0.805; PopQA: ahead
   of 2 members; TOFU 20 epochs: level with 8), though at a high cost in
   short fine-tunes (18-55). At equal cost in that regime (E45, 48
   members vs ~60 fine-tunes of posterior) it is still +0.11 ahead: the
   ensemble saturates at 8 members. The lead closes as training lengthens
   (ensemble overtakes between 5 and 8 epochs, E45).
14. **Semantic entropy covers the posterior's blind spot.** On the
   underfit PopQA model it is the best error detector (0.726, +0.04 over
   the softmax), where the posterior is at chance; on fit bio models it
   adds nothing beyond the MAP's entropy and the posterior leads by
   0.12-0.15; it never detects unseen facts (E46). The sketch keeps the
   exact projection's direction everywhere (cos >= 0.9997, E47) but
   under-projects more where the spectrum is flat (TOFU 3 ep, Alpaca).
15. **Scale (E48, SmolLM2-1.7B).** The undertrained finding holds and
   grows: +0.19 over a 16-member ensemble on never-trained TOFU questions,
   the ensemble flat from 2 members. The fit-but-wrong finding fades: at
   1.7B the posterior is level with ensembles and with isotropic noise on
   errors and no longer adds to the softmax. The posterior costs ~4.5
   fine-tunes on bio at 1.7B (rank 14% of rows), ~96 short ones on TOFU.
16. **Membership control (E49).** On TOFU the familiarity of the question
   text (one forward pass) is nearly as good as the posterior on unseen
   probes (0.907 vs 0.926) and better on never-seen authors (0.985 vs
   0.939). What the posterior adds is knowledge-level: on held-out facts
   of authors the model was trained on it beats question NLL (0.904 vs
   0.842) and adds +0.077 on top of all membership scores. On bio,
   membership scores explain none of the posterior's unseen or error
   signal. Bagged ensembles are weaker than seed ensembles. At 1.7B
   question NLL beats the posterior on all TOFU unseen probes (0.923 vs
   0.892); on known authors the two are level and the posterior adds
   +0.05 on top of membership.
17. **Facts, not wording (E51).** Asking trained bio facts in a phrasing
   never trained drops membership scores to chance (qNLL 0.50-0.57) but
   costs the posterior and the ensemble only 0.03-0.08; the posterior's
   lead over qNLL grows with size (+0.15 / +0.17 / +0.26 at 135M / 360M /
   1.7B). Membership scores are blind to errors.
18. **Second family (E50, Qwen2.5-0.5B / Qwen3-0.6B).** TOFU
   repeats: post 0.89 vs ens16 0.70 on unseen, +0.14 over the softmax,
   +0.07 over softmax + membership on known authors. Bio: post is the
   best single error score but adds nothing to the softmax; the ensemble
   is the best on unseen facts.

---

## E01 First full run: sequence vs token mode, matched-norm baselines

- **Date / job.** 2026-10-09; `submit_pipeline.sh` (jobs 01-04) on A100.
- **Question.** Does the projected posterior preserve the fit, and is its
  uncertainty better than unprojected noise of the same size?
- **Results** (all tokens; sequence seed 0, token seed 0):

  | method | ‖δ‖ | worst train dNLL | test NLL | ECE | WikiText AUROC | error AUROC (MI) |
  |---|---|---|---|---|---|---|
  | MAP | 0 | 0 | 1.3248 | 0.0111 | 0.995 (entropy) | 1-conf 0.874 |
  | seq / projected | 4.74 | 0.0114 | 1.3254 | 0.0119 | 0.35 | 0.699 |
  | seq / isotropic | 4.74 | 0.081 | 1.3266 | 0.0120 | 0.000 | 0.649 |
  | seq / diagonal Laplace | 4.74 | 0.049 | 1.3259 | 0.0119 | 0.002 | 0.653 |
  | seq / LLA | 4.74 | 0.059 | 1.3261 | 0.0125 | 0.001 | 0.655 |
  | token / projected | 8.25 | 0.0114 | 1.3249 | 0.0118 | 0.990 | 0.767 |
  | token / isotropic | 8.38 | 0.107 | 1.3336 | 0.0130 | 0.000 | 0.646 |

  Closed-form alpha (Lemma 3.4, corrected): alpha = 1.06 (sequence), samples
  at ‖δ‖ ~ 659 (40x ‖θ_map‖), test NLL ~12: unusable.
  Token mode: kernel residual 0.02 (target 1e-3), ~22 h projection on A100.
- **Showed.** Projection matters a lot at matched norm (5-10x less training
  damage, better test NLL); token mode >> sequence mode; nothing beats the MAP
  on NLL, ECE or error prediction. The closed-form alpha is unusable because
  the kernel is only flat to first order.

## E02 Tolerance sweep (1% -> 0.5 ... 20%)

- **Date / job.** 2026-10-12; `05_sweep_tolerance.lsf` (rescales saved samples).
- **Results** (all tokens):

  | tol | seq proj ‖δ‖ / WikiText AUROC | token proj ‖δ‖ / WikiText AUROC | token proj test dNLL | token iso test dNLL |
  |---|---|---|---|---|
  | 0.5% | 3.4 / 0.54 | 5.8 / 0.99 | +0.0000 | +0.0027 |
  | 1% | 4.7 / 0.35 | 8.2 / 0.99 | +0.0001 | +0.0087 |
  | 2% | 6.5 / 0.13 | 11.7 / 0.97 | +0.0003 | +0.028 |
  | 5% | 9.4 / 0.02 | 19.1 / 0.70 | +0.0023 | +0.116 |
  | 10% | 12.1 / 0.00 | 25.0 / 0.15 | +0.012 | +0.221 |
  | 20% | 15.6 / 0.00 | 30.2 / 0.08 | +0.035 | +0.321 |

  Baselines' OOD AUROC stays ~0.00 at every tolerance.
- **Showed.** Token mode's OOD advantage holds up to ~2% and vanishes beyond
  ~5% (nonlinear regime); projected stays far cheaper in NLL than isotropic at
  every size. The 1% row reproduces E01's alpha (20,572 vs 20,498: radius
  search rounding).

## E03 Follow-ups: MI beyond the softmax, never-projected data, near-OOD

- **Date / job.** 2026-10-18; `07_analyze.lsf` (all tokens).
- **Results.**
  - Error AUROC within MAP-entropy deciles: 0.42-0.50 for every method;
    logistic regression softmax -> softmax + MI: 0.903 -> 0.900. MI adds
    nothing beyond the softmax for wrong tokens.
  - Held-out over tol: seq projected 0.4% -> **36.3%** on unseen sequences;
    token projected 0.4% -> **1.8%**; baselines 88-100% on both.
  - Near-OOD (all tokens), token projected / MAP entropy: Dolly 0.71 / 0.74,
    CodeAlpaca 0.57 / 0.21, GSM8K 0.94 / 0.59, Spanish 0.97 / 0.81. All
    sequence-mode and baseline MI inverted (< 0.5).
- **Showed.** Sequence mode's 256 constraints protect only those 256
  sequences; token mode generalises. MI is a novelty signal, not an error
  signal. (Near-OOD numbers inflated by the shared template, see E11.)

## E04 Seed error bars, sequence mode (5 seeds)

- **Date / job.** 2026-10-18; `06_seeds.lsf`.
- **Results.** Projected vs baselines: error AUROC (MI) 0.699 +- 0.007 vs
  0.656-0.659 +- 0.007; WikiText AUROC 0.32 +- 0.04 vs ~0.003; test NLL
  1.3250 vs 1.326. Measured alpha varies ~10% across seeds (‖δ‖ 4.24 +-
  0.43): r* is a minimum over 16 directions.
- **Showed.** The projected-vs-baseline gaps are real, not seed noise.

## E05 Seed error bars, token mode (3 seeds)

- **Date / job.** 2026-10-20; `submit_token_seeds.sh` (jobs 08/09).
- **Results.** Projected: WikiText AUROC 0.988 +- 0.003, error AUROC (MI)
  0.763 +- 0.004, test NLL 1.325 +- 0.0001; isotropic 0.0002 / 0.641 /
  1.338. Kernel residual 0.018-0.022 in every seed (500 sweeps too few).
- **Showed.** Token-mode results are stable; the residual caveat is
  systematic, not bad luck.

## E06 Sequence mode with 1792 constrained sequences

- **Date / job.** 2026-10-20; `10_sequence_n1792.lsf`.
- **Results** (all tokens): held-out over tol 36.3% (n=256) -> 24.0%
  (n=1792, tested on train[1792:2000]) vs token 1.8%; WikiText AUROC 0.32 ->
  0.77 vs token 0.99; near-OOD 0.52 / 0.53 / 0.57 / 0.89 vs token 0.71 /
  0.57 / 0.94 / 0.97.
- **Showed.** More constraints help sequence mode on every metric, but token
  mode with 7x fewer sequences (and ~8x more constraint directions) stays
  better. Cannot separate "token-level" from "more constraints".

## E07 Semantic uncertainty, sampled answers (135M, Alpaca adapter)

- **Date / job.** 2026-10-20; `11_semantic.lsf`. 200 questions each of
  AmbigQA, TriviaQA, NQ-open; 8 samples x 10 answers, T = 0.7, 5-shot;
  NLI clustering (DeBERTa-v3-base) and MiniLM embeddings.
- **Results.** MAP accuracy 5.5% / 14% / 6%; 45-53 distinct meanings of 80.
  Wrong-answer AUROC, MAP semantic entropy vs token entropy: TriviaQA 0.79
  vs 0.71, NQ 0.87 vs 0.66. AmbigQA (ambiguous?): every score 0.46-0.56.
  Epistemic part (shuffle-corrected): mean ~0 +- 0.05, AUROC ~0.5 everywhere.
- **Showed.** Meaning space beats token space for errors (replicates semantic
  entropy). Ambiguity undetectable for a model that guesses everywhere.
  Sampling noise (~0.05 nats) swamps the posterior's disagreement (~0.003).

## E08 Response-only fine-tuning and projection

- **Date / job.** results copied 2026-10-25; `LOSS_ON=response` pipeline
  (a first attempt silently re-ran the default; fixed in cee2ab7).
- **Results.** 11,935 constrained tokens; alpha 99,218 -> ‖δ‖ 2.13
  (vs 8.25): worst sequence moves 50x the mean, short answers dominate the
  worst case. WikiText AUROC projected 0.725 vs isotropic 0.103; error AUROC
  0.718 vs 0.710. Flat across the 0.5-20% sweep (still linear regime).
- **Showed.** The per-sequence worst-case tolerance is outlier-driven for
  short responses. The template-free OOD number is far below 0.99, the first
  sign of E11.

## E09 Likelihood-based semantic MI (no sampling noise)

- **Date / job.** 2026-10-20/25; `12_semantic_likelihood.lsf` (built in a
  parallel session). Every model scores the MAP's sampled answers;
  importance weights give each sample's meaning distribution.
- **Results.** Raw semantic MI flags wrong answers (0.71-0.78) but **within
  aleatoric quintiles 0.42-0.65 (~chance)**, correlation(MI, aleatoric)
  0.4-0.7, projected = isotropic within 0.03. GSM8K vs TriviaQA: semantic MI
  AUROC 0.06 (135M QA) / 0.24 (360M QA): inverted, still after controlling
  for spread (0.04 / 0.17).
- **Showed.** At the answer level the posterior's MI is the answer spread
  times a constant: no separate epistemic channel.

## E10 Short-answer QA fine-tuning, 135M and 360M

- **Date / job.** 2026-10-25 copy; `scripts/hpc/qa/` (parallel session):
  LoRA fine-tuned on TriviaQA (response loss), token mode, 2,320 constrained
  tokens.
- **Results.** TriviaQA accuracy 14.5% (135M) / 26.5% (360M). MAP semantic
  entropy, wrong answers: TriviaQA 0.86 / 0.88, NQ 0.97 / 0.89; AmbigQA 0.50 /
  0.47. Token OOD (WikiText vs TriviaQA) projected / isotropic / MAP: 0.74 /
  0.60 / 0.86 (135M), 0.34 / 0.26 / 0.92 (360M).
- **Showed.** A larger model makes semantic entropy a strong error detector
  but still does not see ambiguity. With ~2.3k constraints on 2.4-4.3M LoRA
  parameters the posterior's OOD advantage disappears.

## E11 Answer-token-only scoring (the template confound)

- **Date / job.** 2026-10-25; `13_answer_only.lsf` (`--score-on response`).
- **Results.**

  | WikiText AUROC | all tokens | answer tokens |
  |---|---|---|
  | MAP entropy | 0.995 | 0.937 |
  | token projected | 0.990 | **0.868** |
  | token isotropic | 0.000 | 0.294 |
  | seq projected | 0.32 | 0.665 |

  Near-OOD, answer tokens, token projected / MAP entropy: Dolly 0.472 /
  0.475*, CodeAlpaca 0.497 / 0.167, GSM8K 0.820 / 0.297, Spanish 0.820 /
  0.696. Error AUROC (MI): projected 0.724, isotropic 0.708 (was 0.767 /
  0.646); MAP 1-conf 0.835.
  *Dolly biased low: 41 of 256 answers are cut off by max_length and were
  scored 0 (fixed in dbb42ac). Rerun on the 215 scored answers (E18):
  projected 0.561 ± 0.018, MAP entropy 0.566.
- **Showed.** The shared prompt template inflated every AUROC by 0.1-0.25
  and created the projected-vs-isotropic error-AUROC gap. What survives: a
  real OOD signal where entropy fails (GSM8K, Spanish). Report answer-token
  numbers from here on.

## E12 H100 reproducibility

- **Date / job.** 2026-10-25; `QUEUE=gpuh100` pipeline.
- **Results.** Fine-tune losses 1.9883 / 1.3466 / 1.3047 and MAP NLL 1.1388
  identical to the A100; sequence alpha 20,572 (= the current code on A100,
  E02).
- **Showed.** Same theta_map on both GPUs; all earlier samples stay valid.

## E13 Batched projection (vmap over samples and J J^T rows)

- **Date / job.** 2026-10-25; `14_benchmark_projection.lsf` (709020e).
- **Results** (H100, extrapolated to a full token run): precompute 2.36 h ->
  0.59 h (row_batch 16, 26 GB), projection 13.3 h -> 2.8 h (vec_batch 8,
  16.5 GB); real run: 2.9 h projection (A100, old code: ~22 h). Equal to the
  one-at-a-time algorithm up to round-off (tests).
- **Showed.** The old code left the GPU idle; ~4.6x from batching, ~7x vs the
  original A100 runs.

## E14 Baselines: LoRA ensemble, DropConnect, hidden-state distances

- **Date / job.** 2026-10-25, rerun 2026-10-26 with the Dolly fix (dbb42ac)
  and the batched token posterior (‖δ‖ 8.38); `15_baselines.lsf`; answer
  tokens. Dolly: 215 of 256 sequences have scored answer tokens.
- **Results.**

  | score | passes | WikiText | Dolly | CodeAlpaca | GSM8K | Spanish | held-out over tol |
  |---|---|---|---|---|---|---|---|
  | MAP entropy | 1 | 0.937 | 0.566 | 0.167 | 0.297 | 0.696 | - |
  | token projected (MI) | 8 | 0.867 | 0.562 | 0.496 | 0.820 | 0.819 | 1.8% |
  | token isotropic (MI) | 8 | 0.295 | 0.419 | 0.344 | 0.349 | 0.515 | 99.9% |
  | LoRA ensemble, 8 seeds (MI) | 8 | 0.276 | 0.425 | 0.439 | 0.496 | 0.575 | 63.8% |
  | DropConnect p=0.1 (MI) | 8 | 0.333 | 0.430 | 0.309 | 0.376 | 0.510 | 18.6% |
  | k-NN, layer 15 | 1 | 0.938 | 0.750 | 0.888 | 0.895 | 0.957 | - |
  | Mahalanobis, layer 15 | 1 | 0.914 | 0.671 | 0.895 | 0.876 | 0.910 | - |
  | k-NN / Mahalanobis, layer 30 | 1 | 0.83 / 0.65 | 0.73 / 0.64 | 0.40 / 0.75 | 0.18 / 0.25 | 0.92 / 0.95 | - |

  Error AUROC (test + near-OOD): MAP 1-conf 0.865; all sampling methods raw
  0.77-0.79, within entropy deciles 0.53-0.56; hidden-state distances 0.40-0.50.
  Ensemble members are ‖δ‖ = 22.1 apart; DropConnect 5.2.
- **Showed.** The projected posterior is the best of all sampling-based
  methods, including the deep-ensemble reference (whose members disagree most
  in-distribution). But one-pass mid-layer k-NN is the better input-novelty
  detector on every set. The posterior's case must rest on what input distance
  cannot see: unknown facts on normal-looking inputs (E17).

## E15 Scaling curve: constrained sequences 64 -> 1024

- **Date / job.** 2026-10-25/26; `16_scaling.lsf`; same 976 held-out sequences
  (train[1024:2000]) for every n; answer tokens; at own alpha and rescaled to
  ‖δ‖ = 8.25.
- **Results** (matched norm 8.25):

  | n constrained | 64 | 128 | 256 | 512 | 1024 |
  |---|---|---|---|---|---|
  | held-out over tol | 16.4% | 5.4% | 1.8% | **0.1%** | **0.1%** |
  | held-out over tol, own alpha | 31.9% | 9.9% | 1.8% | 1.1% | 0.1% |
  | held-out mean abs dNLL | 0.0038 | 0.0030 | 0.0025 | 0.0020 | 0.0015 |
  | rank (constraint directions) | ~4,600 | ~8,200 | ~14,700 | ~30,000 | ~60,900 |
  | rank per constrained token | 72% | 64% | 57% | ~58% | 57% |
  | WikiText / GSM8K / Spanish AUROC | 0.81 / 0.74 / 0.79 | 0.84 / 0.79 / 0.81 | 0.87 / 0.82 / 0.82 | 0.88 / 0.86 / 0.84 | 0.88 / 0.87 / 0.86 |
  | projection time (H100) / residual | 0.8 h / 0.005 | 1.6 h / 0.010 | 2.9 h / 0.018 | 5.9 h / 0.045 | 11.8 h / 0.093 |

- **Showed.** Held-out violations fall at least ~3x per doubling and reach
  the resolution floor (1 of 976 sequences; worst change 0.012 vs tol 0.0114)
  from 512 sequences on. OOD detection improves and flattens (WikiText 0.88
  at 512 and 1024). The rank per constrained token settles at ~57%: beyond
  256 sequences new data adds new directions at a constant rate, not a
  falling one. Cost grows linearly (11.8 h at 1024) and, at fixed 500
  sweeps, so does the residual (0.093 at 1024): large constraint sets need
  more sweeps, or the top-k approximation (E16).

## E16 Top-k directions vs the exact kernel

- **Date / job.** 2026-10-26; `17_topk.lsf` (fe77c9e). Top 2048 right
  singular vectors of token-mode J^L (256 sequences) by randomized subspace
  iteration (3 iterations + Rayleigh-Ritz, 4.4 h on H100); samples remove the
  top k on the exact posterior's noise; answer tokens; held-out =
  train[256:2000].
- **Results.** Energy share of ||J^L||_F^2 in the top k: 16 -> **64%**,
  64 -> 74%, 256 -> 84%, 1024 -> 93%, 2048 -> **96%** (of ~14.7k constraint
  directions). Distance from the kernel ||J delta|| / ||delta||: random 2.8,
  k=2048 0.45, exact 0.018.

  | method | ‖δ‖ own alpha | held-out over tol, own alpha / at ‖δ‖ 8.25 | WikiText | Dolly | CodeAlpaca | GSM8K | Spanish |
  |---|---|---|---|---|---|---|---|
  | exact projected | 8.38 | 1.8% / 1.7% | 0.867 | 0.562 | 0.496 | 0.820 | 0.819 |
  | top-2048 | 6.99 | 8.8% / 21.9% | 0.837 | 0.544 | 0.497 | 0.793 | 0.823 |
  | top-1024 | 5.53 | 6.5% / 45.9% | 0.821 | 0.533 | 0.473 | 0.754 | 0.809 |
  | top-256 | 3.83 | 3.2% / 75.1% | 0.792 | 0.514 | 0.431 | 0.656 | 0.783 |
  | top-64 | 2.53 | 0.9% / 93.9% | 0.677 | 0.488 | 0.386 | 0.547 | 0.719 |
  | top-16 | 1.33 | 0.1% / 98.4% | 0.487 | 0.450 | 0.347 | 0.426 | 0.645 |
  | isotropic | 8.38 | 99.9% / 99.8% | 0.295 | 0.419 | 0.344 | 0.349 | 0.515 |

  (OOD AUROCs at own alpha; at matched norm they differ by < 0.03.)
  Error AUROC unchanged across all (raw 0.77-0.79, within deciles 0.53-0.55).
- **Showed.** J^L is strongly concentrated. The **OOD signal lives in the top
  directions**: 2048 directions (14% of the rank) recover 94-100% of the
  exact posterior's AUROCs. But **the fit guarantee needs the tail**: at the
  same sample size top-2048 still breaks the tolerance on 22% of unseen
  sequences (exact 1.7%); with alpha measured for it, it stays safe on the
  constrained data by shrinking the samples (‖δ‖ 6.99), at 8.8% held-out.
  A top-k posterior is a workable approximation with a dial: more k, more
  safety at a given size.

## E18 Answer-token error bars over posterior seeds

- **Date / job.** 2026-10-26; `19_answer_only_seeds.lsf` (H100, 27 min).
  E11's answer-token evaluation repeated on the token-mode posteriors of
  seeds 0-2 (same theta_map, fresh projection noise). Mean ± std over seeds.
- **Results** (answer tokens; AUROC of per-sequence MI, MAP: entropy):

  | | MAP entropy | token projected | token isotropic |
  |---|---|---|---|
  | WikiText | 0.937 | 0.861 ± 0.011 | 0.336 ± 0.036 |
  | Dolly (215 scored) | 0.566 | 0.561 ± 0.018 | 0.410 ± 0.011 |
  | CodeAlpaca | 0.167 | 0.504 ± 0.012 | 0.333 ± 0.014 |
  | GSM8K | 0.297 | **0.834 ± 0.014** | 0.352 ± 0.016 |
  | Spanish Alpaca | 0.696 | **0.815 ± 0.013** | 0.549 ± 0.033 |

  | | projected | isotropic |
  |---|---|---|
  | ‖δ‖ | 8.83 ± 0.40 | 8.97 ± 0.41 |
  | test NLL (MAP 1.7764) | 1.7763 ± 0.0001 | 1.7761 ± 0.0004 |
  | held-out train over tol | 3.5% ± 1.6% | 100% |
  | error AUROC, MI raw (MAP 1-conf 0.854) | 0.778 ± 0.001 | 0.768 ± 0.004 |
  | error AUROC, MI within entropy deciles | 0.556 ± 0.001 | 0.554 ± 0.002 |
  | logistic error AUROC, softmax -> softmax+MI | 0.854 -> 0.853 | 0.854 -> 0.853 |

- **Showed.** E11 holds up: seed-to-seed spread is ~0.01-0.02 AUROC, far
  below the gaps that matter (GSM8K +0.54 and Spanish +0.12 over entropy,
  +0.3-0.5 over isotropic). Dolly carries no signal for any method once the
  truncated answers are dropped: its answers look like Alpaca's. The error
  result is equally stable and equally negative: MI adds nothing to the
  softmax for wrong tokens, projected and isotropic alike.

## E19 Projection residual: 500 vs 1500 sweeps

- **Date / job.** 2026-10-26; H100 pipeline with `N_ITER=1500`
  (`QUEUE=gpuh100 SKIP_FINETUNE=1 SKIP_SEQUENCE=1 N_ITER=1500`), outputs
  tagged `_it1500`. Same theta_map, seed and noise as the 500-sweep token
  posterior; all-token evaluation and tolerance sweep.
- **Results.**

  | | 500 sweeps | 1500 sweeps |
  |---|---|---|
  | kernel residual mean / max | 0.0155 / 0.0183 | **0.0052 / 0.0072** |
  | projection time (H100) | 2.9 h | 8.0 h |
  | measured alpha / ‖δ‖ | 6,347 / 8.38 | 6,256 / 8.44 |
  | worst train dNLL (tol 0.0114) | 0.01142 | 0.01143 |
  | test NLL (MAP 1.3248) | 1.3249 | 1.3249 |
  | WikiText AUROC (all tokens) | 0.991 | 0.990 |
  | train / test MI | 3.11e-4 / 3.87e-4 | 3.17e-4 / 3.93e-4 |

  Tolerance sweep (tol 0.5%-20% of MAP NLL): alpha 0-5% lower at 1500 sweeps
  (samples 0-3% larger), worst train dNLL, test NLL and WikiText AUROC equal
  to within 0.003 except at tol 5% (0.700 -> 0.662, where the curve is steep).
- **Showed.** At 256 constrained sequences 500 sweeps are enough: tripling
  them cuts the residual 3x and changes no result. The residual left over at
  500 sweeps only cost ~2% of sample size (the measured alpha absorbs it).
  Does not settle the larger runs: at n = 1024 the residual was 0.093 (E15),
  5x this one, so those may still want more sweeps.

## E20 k-NN vs posterior MI: fair data, complementarity

- **Date / job.** 2026-10-26; `20_knn_vs_mi.lsf` (7e6ae93, H100, 33 min).
  `baselines_single_pass.py` with the token posterior's (seed 0) per-sequence
  MI; answer tokens; hidden-state distances fitted on all 2000 fine-tuning
  sequences (208k tokens, k-NN bank 50k of them, as E14) or on the
  projection's 256 only (25.7k tokens).
- **Results.** k-NN layer 15, bank from 2000 / 256 sequences: WikiText
  0.938 / 0.933, Dolly 0.750 / 0.750, CodeAlpaca 0.888 / 0.872, GSM8K
  0.895 / 0.906, Spanish 0.957 / 0.954 (Mahalanobis similar, within 0.02).

  MI vs k-NN layer 15 (bank from 2000 sequences):

  | set | MI alone | k-NN alone | MI within k-NN quintiles | z(log MI) + z(k-NN) |
  |---|---|---|---|---|
  | WikiText | 0.867 | 0.938 | **0.814** | **0.949** |
  | Dolly | 0.562 | 0.750 | 0.519 | 0.675 |
  | CodeAlpaca | 0.496 | 0.888 | 0.473 | 0.818 |
  | GSM8K | 0.819 | 0.895 | **0.663** | 0.898 |
  | Spanish | 0.819 | 0.957 | **0.758** | **0.965** |

  (bank from 256: MI within quintiles 0.79 / 0.53 / 0.49 / 0.71 / 0.76.)
  Per-sequence Spearman rho(MI, k-NN) within a set 0.06-0.22 (CodeAlpaca
  -0.17), rho(MI, MAP entropy) 0.26-0.73, rho(k-NN, entropy) -0.29-0.23.
  Against the last-layer distances MI is the stronger score on GSM8K and
  WikiText (k-NN L30 0.18 / 0.83, MI within its quintiles 0.68 / 0.90).
- **Showed.** k-NN's win is not a data advantage: 8x less bank data costs it
  <= 0.02. But the two scores measure different things: they are nearly
  uncorrelated per sequence, and MI keeps most of its separation among
  sequences equally far from training on the three sets where it works.
  An unweighted sum improves on k-NN there (+0.01) and hurts where MI is at
  chance (Dolly -0.08, CodeAlpaca -0.07), so the combination is not a free
  win. Correction to an earlier guess: within a set MI tracks the MAP's
  entropy (and the gradient-curvature product), not input distance.

## E17 Knowledge coverage: synthetic biographies

- **Date / job.** 2026-10-26/27; `18_bio.lsf` (H100, 13.3 h; projection
  11.9 h). 240 fictional people x 4 facts, f = 0/1/2/4/8/16 training
  biographies per person (40 people each; never-seen names recombined from
  seen first and last names); 1,240 documents, 59k tokens. LoRA r = 8 on q/v
  + MLP (P = 1.98M), 20 epochs. Token-mode posterior on the whole corpus:
  68k J^L rows, 8 samples x 1000 sweeps, residual 2.6e-3; measured alpha at
  1% of the MAP NLL (0.105 -> tol 0.00105 nats) gives ‖δ‖ = 2.97. Baselines:
  isotropic at the same norm, 8-member LoRA ensemble (seeds 1-8, members
  ‖δ‖ ~81 from theta_map), DropConnect p = 0.1 (‖δ‖ 19). 960 cloze probes,
  teacher-forced on the true answer, mean over answer tokens.
- **MAP precondition.** Exact-match accuracy f = 0..16: 3.7 / 85.6 / 92.5 /
  96.9 / 99.4 / 99.4%; confidence 86% on never-seen people (**confident
  hallucination**); mean answer entropy 0.45 -> 0.02.
- **Results** (AUROC raw / within MAP-entropy quintiles; Spearman with
  rarity -log2(1+f)):

  | score | unseen (f=0 vs >=1) | rare (f<=1 vs >=8) | wrong (42 vs 758) | Spearman |
  |---|---|---|---|---|
  | MAP entropy | 0.859 / 0.598 | 0.900 / 0.659 | 0.918 / 0.708 | 0.628 |
  | MAP 1-conf | 0.865 / 0.637 | 0.904 / 0.669 | 0.939 / **0.822** | 0.638 |
  | **projected MI** | 0.907 / **0.861** | 0.934 / **0.804** | 0.941 / 0.793 | 0.698 |
  | isotropic MI | 0.879 / 0.706 | 0.904 / 0.615 | 0.930 / 0.767 | 0.648 |
  | LoRA ensemble MI | **0.975 / 0.946** | **0.974 / 0.955** | 0.861 / 0.697 | **0.810** |
  | DropConnect MI | 0.874 / 0.636 | 0.912 / 0.666 | 0.905 / 0.655 | 0.650 |
  | k-NN / Mahalanobis L15 | 0.51 / 0.39, 0.48 / 0.44 | 0.50 / 0.35, 0.47 / 0.38 | 0.52 / 0.34, 0.54 / 0.45 | ~0 |
  | k-NN L30 | 0.602 / 0.513 | 0.777 / 0.725 | 0.586 / 0.453 | 0.440 |

  Mean projected MI by f: 1.4e-3 / 4.6e-4 / 2.1e-4 / 1.1e-4 / 4.5e-5 /
  1.3e-5 (monotone, 100x from f = 0 to 16).
- **Showed.** The first task where the posterior clearly earns its keep:
  where input distance is blind (mid-layer k-NN at chance by construction)
  and the softmax is overconfident, projected MI tracks how often a fact was
  seen, well beyond the MAP's entropy (+0.26 / +0.15 over MAP 1-conf within
  quintiles) and beyond equal-size isotropic noise (+0.16 / +0.19), so the
  projection's structure, not noise sensitivity, carries the signal. It
  does not beat the softmax on the MAP's own errors (0.79 vs 0.82). The deep
  ensemble is stronger on coverage (0.95), at 8 full fine-tunes and samples
  27x farther from theta_map; it is weaker on errors (0.70).
- **Caveats.** Posterior samples are small (tol = 0.001 nats, since the MAP
  NLL is 0.105): the size-matched comparison with the ensemble is open.
  Within-quintile AUROC conditions on entropy only; a logistic softmax + MI
  test needs per-probe scores (not saved). "wrong" has 42 positives.

## E21 Bio posterior size sweep, fit cost, logistic test

- **Date / job.** 2026-10-27; `21_bio_size.lsf` (8ccd65e, H100). The E17
  samples rescaled from the measured ‖δ‖ 2.97 to 6 / 12 / 25 / 50 / 81 (81 =
  the ensemble members' distance from theta_map); fit cost = per-document
  mean NLL change on the corpus vs theta_map (MAP 0.105, tol 0.00105);
  held-out logistic regression, 2 folds split by person, softmax = MAP
  entropy + 1-conf, plus log MI.
- **Results.** Within-entropy-quintile AUROC (unseen / rare / wrong) and fit:

  | method | ‖δ‖ | unseen | rare | wrong | corpus mean dNLL | worst | docs over tol |
  |---|---|---|---|---|---|---|---|
  | projected | 2.97 | 0.861 | 0.804 | 0.793 | 0.0000 | 0.001 | 0% |
  | projected | 6 | 0.857 | 0.802 | 0.790 | 0.0001 | 0.004 | 4% |
  | projected | 12 | 0.847 | 0.800 | 0.789 | 0.0005 | 0.017 | 38% |
  | projected | 25 | 0.788 | 0.792 | 0.764 | 0.004 | 0.073 | 88% |
  | projected | 50 | 0.602 | 0.623 | 0.443 | 0.137 | 0.475 | 100% |
  | projected | 81 | 0.426 | 0.353 | 0.363 | 0.752 | 1.731 | 100% |
  | isotropic | 2.98 | 0.706 | 0.615 | 0.767 | 0.0001 | 0.038 | 43% |
  | isotropic | 25 | 0.601 | 0.586 | 0.568 | 0.028 | 0.550 | 97% |
  | isotropic | 81 | 0.396 | 0.335 | 0.353 | 1.195 | 2.814 | 100% |
  | LoRA ensemble | 80.9 | **0.946** | **0.955** | 0.697 | 0.0001 | 0.267 | 97% |
  | DropConnect | 19.1 | 0.636 | 0.666 | 0.655 | 0.004 | 0.517 | 89% |

  Held-out logistic AUROC, softmax -> + log MI: unseen 0.864 -> **0.909**
  (projected) / 0.878 (isotropic) / **0.975** (ensemble); rare 0.900 ->
  0.933 / 0.906 / **0.976**; wrong 0.935 -> **0.952** / 0.946 / 0.932.
  Projected flat up to ‖δ‖ 12-25 (0.909 -> 0.902), down at 50-81 (0.84-0.85).
- **Showed.** The ensemble's lead is **not a sample-size effect**. The
  posterior's ranking is scale-free while it stays linear (‖δ‖ 3-12), then
  collapses once the samples leave the region where the linearisation holds:
  at the ensemble's distance the projected samples raise the corpus NLL by
  0.75 nats (7x the MAP's), while the ensemble members, just as far away,
  fit it as well as theta_map on average (mean dNLL 0.0001). The ensemble
  samples the *curved* set of good solutions; the projected posterior only
  its tangent at theta_map. Within that tangent, MI is a real addition to
  the softmax (held-out +0.045 / +0.033 on coverage, and for the first time
  on errors, +0.017, 42 positives) and beats equal-size noise throughout.
- **Next.** Follow the curved set: take a kernel step, then pull back onto
  the zero-loss-change set with a few Gauss-Newton or short fine-tune
  corrections, and re-linearise (a retraction). That would give samples at
  ensemble-like distances that still keep the fit.

---

## E22 Knowledge coverage at equal inference cost

- **Date / job.** 2026-10-27; `22_bio_equal_cost.lsf` (20f5300, H100, 5 min).
  E17's 8 ensemble members and 8 projected samples split into disjoint
  groups of K = 2 (4 groups) and K = 4 (2 groups); mean ± std over groups.
- **Results.** Within-entropy-quintile AUROC / held-out logistic (softmax +
  log MI):

  | method | K | unseen | rare | wrong |
  |---|---|---|---|---|
  | LoRA ensemble | 2 | 0.908 ± 0.031 / 0.943 | 0.901 ± 0.013 / 0.952 | 0.682 ± 0.038 / 0.928 |
  | LoRA ensemble | 4 | 0.935 ± 0.001 / 0.963 | 0.936 ± 0.003 / 0.968 | 0.696 ± 0.056 / 0.931 |
  | LoRA ensemble | 8 | 0.946 / 0.975 | 0.955 / 0.976 | 0.697 / 0.932 |
  | projected | 2 | 0.746 ± 0.033 / 0.885 | 0.738 ± 0.030 / 0.917 | 0.670 ± 0.122 / 0.936 |
  | projected | 4 | 0.829 ± 0.010 / 0.902 | 0.787 ± 0.023 / 0.929 | 0.769 ± 0.049 / 0.949 |
  | projected | 8 | 0.861 / 0.909 | 0.804 / 0.933 | 0.793 / 0.952 |

  (logistic std over groups <= 0.02.)
- **Showed.** On coverage the ensemble wins at every equal inference cost:
  a 2-member ensemble beats the full 8-sample posterior. The posterior's MI
  also needs more samples to settle (2 -> 8: unseen 0.75 -> 0.86; ensemble
  0.91 -> 0.95). On errors the posterior keeps its small edge at K = 4-8
  (0.77-0.79 vs 0.70 within; logistic 0.95 vs 0.93), noisy at K = 2. The
  matching only inference cost flatters the posterior: in training compute
  it is far more expensive. E17's job ran 13.3 h; the projection alone took
  45,259 s (12.6 h) for 8 samples x 1000 sweeps, while the MAP fine-tune
  and the 8 ensemble fine-tunes plus the MAP probe check fit in the job's
  first ~30 min (all 9 adapters existed by 08:59 for an 08:29 start), i.e.
  ~3 min per fine-tune. One projection costs ~200-250 fine-tunes of GPU time
  on the same H100. At equal training compute the ensemble dominates on
  coverage; the posterior's remaining arguments are keeping the fit (it is
  the same model on the training data, the members are not: 97% of
  documents over tol) and its edge on errors.

## E23 Curved (retracted) posterior

- **Date / job.** 2026-10-27; `23_bio_retract.lsf` (20f5300, H100; retraction
  5.3 h for 8 samples). Each E17 projected direction u walked out in steps
  of <= 4, each followed by 10 L-BFGS iterations on mean_t (l_t - l_t^MAP)^2
  over the corpus tokens; saved at arc length 6 / 12 / 25 / 50 / 81.
- **Results.** Fit (mean / worst per-document dNLL, docs over tol) and
  within-entropy AUROC, retracted vs the linear rescaling of E21 at the same
  ‖δ‖:

  | ‖δ‖ | fit retracted | fit linear (E21) | unseen ret / lin | rare ret / lin | wrong ret / lin |
  |---|---|---|---|---|---|
  | 2.97 | (exact) 0.0000 / 0.001 / 0% | | 0.861 | 0.804 | 0.793 |
  | 6 | 0.0000 / 0.001 / 0% | 0.0001 / 0.004 / 4% | 0.860 / 0.857 | 0.803 / 0.802 | 0.788 / 0.790 |
  | 12 | 0.0002 / 0.002 / 2% | 0.0005 / 0.017 / 38% | 0.855 / 0.847 | 0.801 / 0.800 | 0.775 / 0.789 |
  | 25 | 0.0010 / 0.010 / 54% | 0.004 / 0.073 / 88% | 0.816 / 0.788 | 0.801 / 0.792 | 0.754 / 0.764 |
  | 50 | 0.0089 / 0.062 / 94% | 0.137 / 0.475 / 100% | 0.790 / 0.602 | 0.799 / 0.623 | 0.665 / 0.443 |
  | 81 | 0.0548 / 0.212 / 100% | 0.752 / 1.731 / 100% | 0.734 / 0.426 | 0.815 / 0.353 | 0.458 / 0.363 |
  | ensemble 81 | 0.0001 / 0.267 / 97% | | 0.946 | 0.955 | 0.697 |

  Held-out logistic unseen: 0.909 (<= 25) -> 0.901 (50) -> 0.871 (81).
  cos(δ, u) = 1.000 at every arc length: the corrections are tiny next to ‖δ‖.
- **Showed.** The pull-back works as a fit repair: it cuts the corpus NLL
  increase 14x at ‖δ‖ 81 (0.75 -> 0.055 nats) and removes E21's collapse
  (unseen 0.43 -> 0.73, rare 0.35 -> 0.82). But it never beats the small
  posterior: the signal is best at ‖δ‖ 3-12 and decays with distance, and
  stays far below the ensemble at the ensemble's distance. Two differences
  remain. The retracted samples still fit worse on average (+0.055 nats, a
  +52% bias on the MAP NLL) while the ensemble members are unbiased (mean
  0.0001, with per-document changes of both signs, 97% over tol). And the
  retracted samples point along u, a kernel direction at theta_map, while
  the ensemble's directions come from independent training runs. So the
  E21 reading "the posterior only sees the tangent" is incomplete: following
  the curve with this corrector does not recover the ensemble's diversity.
  What makes the ensemble disagree on unseen facts is where its members
  land, not how far they are from theta_map.

## E24 Top-k posterior on the biographies, noise seeds

- **Date / job.** 2026-10-27; `24_bio_topk.lsf` (20f5300, H100, 5.3 h;
  subspace 3.5 h). Top-1024 right singular directions of the bio J^L (68k
  rows, 3 subspace iterations), samples restricted to the complement of the
  top k, measured alpha; noise seeds 0 (E17's noise), 1, 2.
- **Results.** Energy share 0.51 / 0.73 / 0.93 at k = 64 / 256 / 1024; the
  measured alpha gives ‖δ‖ 0.35-1.35, all docs within tol. Within-entropy
  AUROC (seed 0 / 1 / 2):

  | method | unseen | rare | wrong | logistic unseen |
  |---|---|---|---|---|
  | exact projected | 0.861 | 0.804 | 0.793 | 0.909 |
  | top-64 | 0.709 / 0.718 / 0.663 | 0.653 / 0.603 / 0.623 | 0.727 / 0.749 / 0.747 | 0.874-0.878 |
  | top-256 | 0.714 / 0.707 / 0.689 | 0.701 / 0.646 / 0.646 | 0.706 / 0.744 / 0.745 | 0.876-0.880 |
  | top-1024 | 0.727 / 0.707 / 0.698 | 0.722 / 0.695 / 0.705 | 0.717 / 0.772 / 0.746 | 0.879-0.881 |
  | isotropic | 0.706 | 0.615 | 0.767 | 0.878 |

- **Showed.** Unlike Alpaca OOD (E16, top-2048 kept 94-100%), top-k keeps
  little of the coverage signal: at k = 1024 (93% of the energy) unseen is
  at the isotropic level and rare recovers only ~half the exact posterior's
  gain over isotropic. The facts seen once or twice give small-gradient
  constraints in the spectrum's tail; a top-k posterior leaves exactly those
  free, so rarely-seen facts look like unseen ones. Input novelty lives in
  the top directions, knowledge coverage in the tail, so this use needs
  the full projection (or a much larger k). Seed spread: within-quintile
  AUROC moves by up to 0.05 between noise draws at 8 samples (logistic
  <= 0.006), the same size as E22's group std; differences below ~0.05
  within quintiles are within noise.

---

## E25 Cost curve: posterior quality against training GPU time

- **Date / job.** 2026-10-27/28; `25_bio_cost_alt.lsf`, `26_bio_cost_pcg.lsf`
  (523a606, H100, 4.9 h / 5.3 h). E17's bio posterior recomputed with
  snapshots after n iterations, each with its own measured alpha: alternating
  projections (E17's method, which ran 1000 sweeps) at 25 / 50 / 100 / 250,
  and block-Jacobi preconditioned CG (new, `project_vectors_pcg`; one
  iteration = the passes of one sweep) at 10 / 25 / 50 / 100 / 250. One more
  fine-tune timed on the same GPU: **166 s** training (185 s with loading).
- **Cost of a posterior** = per-batch (J_b J_b^T)^+ precompute (38 min, once)
  + sweeps (41 s each for 8 samples) + measured alpha (13 min). Ensemble =
  K x 166 s. (Both also need the MAP fine-tune; an ensemble can count it as
  a member.)
- **Results** (within-entropy-quintile AUROC; all posteriors within tol on
  every document):

  | method | GPU min | ≈ fine-tunes | residual | ‖δ‖ | unseen | rare | wrong |
  |---|---|---|---|---|---|---|---|
  | ensemble K = 2 | 5.5 | 2 | | 81 | 0.908 | 0.901 | 0.682 |
  | ensemble K = 3 | 8.3 | 3 | | 81 | 0.919 | 0.926 | 0.725 |
  | ensemble K = 4 | 11 | 4 | | 81 | 0.935 | 0.936 | 0.696 |
  | ensemble K = 8 | 22 | 8 | | 81 | 0.946 | 0.955 | 0.697 |
  | alternating 25 | 68 | 25 | 0.023 | 2.95 | 0.859 | 0.803 | 0.788 |
  | alternating 50 | 85 | 31 | 0.013 | 2.90 | 0.861 | 0.801 | 0.798 |
  | alternating 100 | 119 | 43 | 0.0074 | 2.96 | 0.861 | 0.801 | 0.791 |
  | alternating 250 | 223 | 81 | 0.0043 | 2.99 | 0.861 | 0.802 | 0.791 |
  | alternating 1000 (E17) | 767 | 277 | 0.0026 | 2.97 | 0.861 | 0.804 | 0.793 |
  | PCG 10 | 63 | 23 | 1.13 | 0.19 | 0.789 | 0.645 | 0.795 |
  | PCG 25 | 74 | 27 | 0.46 | 0.38 | 0.842 | 0.793 | 0.794 |
  | PCG 100 | 127 | 46 | 0.092 | 1.82 | 0.860 | 0.802 | 0.786 |
  | PCG 250 | 235 | 85 | 0.063 | 2.49 | 0.859 | 0.804 | 0.792 |
  | isotropic | | | | 2.99 | 0.706 | 0.615 | 0.767 |

- **Showed.** (1) E17 over-solved by 40x: 25 sweeps give the full signal
  and fit (the measured alpha absorbs the larger residual at the same ‖δ‖),
  so the posterior costs ~1.1 h instead of 12.8 h, and the precompute is now
  more than half of it. (2) Still ~25 fine-tunes: on coverage a 2-member
  ensemble (2 fine-tunes) beats it at any posterior budget. (3) On wrong
  answers the posterior beats every ensemble size (0.79 vs 0.68-0.73) at
  every snapshot. (4) **PCG is a negative result**: block-Jacobi CG
  converges more slowly than accelerated alternating projections (residual
  0.46 vs 0.023 at 25 iterations). The 78 batches share their dominant
  gradient directions, which an additive (Jacobi) preconditioner counts 78
  times over; the multiplicative sweep (block Gauss-Seidel) does not. A
  Krylov method would need the sweep itself as preconditioner (symmetric
  Gauss-Seidel), not block Jacobi. Default stays alternating.
- **Next.** The remaining cost is the precompute (34k rows of J J^T at one
  VJP + JVP per row over a batch of 16 sequences: cost ∝ rows x batch size,
  so a smaller --proj-batch-size cuts it) and alpha. Even at ~0 projection
  cost, the coverage ranking would not flip; what the posterior offers at
  any price here is the error signal and keeping the fit.

---

## E25b Is the posterior's edge on wrong answers real? (bootstrap)

- **Date / job.** 2026-10-28; local, on E25's saved per-probe scores
  (`bio_eval_cost_alt.json`), 1000 paired bootstrap resamples of the
  "wrong" task (42 wrong / 758 right), within-entropy AUROC.
- **Results.** Posterior (25 sweeps) 0.788, 8-member ensemble 0.697, MAP
  1-conf 0.822, isotropic 0.767. Posterior minus ensemble +0.095, 95% CI
  [-0.030, +0.245] (P <= 0: 0.06); minus MAP 1-conf -0.027 [-0.140, +0.078];
  minus isotropic +0.026 [-0.079, +0.134].
- **Showed.** With 42 errors the edge over the ensemble is suggestive, not
  established, and the posterior does not beat MAP 1-conf at all within
  entropy quintiles. Point 7's "the posterior keeps an edge on wrong
  answers" needs a test with many more errors (proposed E28).

## E26 Posterior on a pretrained model: PopQA / TriviaQA

- **Date / job.** 2026-10-28; `27_pretrained_qa.lsf` (78bdee7, H100, ~5 h).
  SmolLM2-360M as pretrained; zero-initialised LoRA (r 8, q/v/gate/up/down),
  posterior on lora_B (P = 1.88M), token-mode on 512 FineWeb-Edu documents x
  128 tokens (65k rows), batch 2, 50 sweeps (projection incl. precompute
  2.4 h); measured alpha -> ‖δ‖ 79. Closed-book few-shot QA, greedy answer;
  2000 PopQA (accuracy 10.2%), 2000 TriviaQA (32.4%). Scores on the model's
  own answer. LoRA ensemble: 4 fine-tunes (2 epochs) on the same 512 docs.
- **Fit.** Constraint docs: 0% over tol (worst 0.027 = tol); held-out
  FineWeb docs: **6.7%** over tol (isotropic 59%, ensemble 64%). With 65k
  token constraints the fit generalises to unseen text of the same kind.
- **Results** (AUROC raw / within MAP-entropy quintiles):

  | score | PopQA rare vs popular | PopQA wrong | TriviaQA wrong |
  |---|---|---|---|
  | MAP entropy | 0.675 / 0.571 | 0.744 / 0.488 | 0.794 / 0.594 |
  | MAP NLL of the answer | 0.671 / 0.576 | 0.777 / 0.664 | 0.816 / 0.675 |
  | **semantic entropy** (10 samples) | 0.570 / 0.508 | **0.867 / 0.779** | **0.850 / 0.756** |
  | 1 - P(True) | 0.445 / 0.467 | 0.549 / 0.561 | 0.614 / 0.642 |
  | projected MI | 0.455 / 0.363 | 0.717 / 0.654 | 0.683 / 0.482 |
  | isotropic MI | 0.470 / 0.340 | 0.687 / 0.590 | 0.668 / 0.426 |
  | LoRA ensemble MI | 0.511 / 0.390 | 0.700 / 0.577 | 0.685 / 0.474 |
  | k-NN L16 | 0.443 / 0.504 | 0.622 / 0.663 | 0.483 / 0.605 |

  Spearman with -log popularity: projected MI -0.05 (entropy +0.24).
  Logistic softmax -> + score: popqa_wrong 0.746 -> 0.753 (MI), 0.762 (SE),
  0.858 (NLL); trivia_wrong 0.791 -> 0.786 (MI), 0.805 (SE), 0.841 (NLL).
  25 vs 50 sweeps: identical.
- **Showed.** A negative result with a clear reason. The posterior keeps
  the fit, even on held-out text, but its MI does not see fact popularity
  (below chance) and adds nothing on errors beyond the softmax; semantic
  entropy and the answer's own NLL are far better. MI measures how tightly
  the *constraint data* pins a prediction: a 512-document sample of generic
  text contains essentially none of the PopQA facts, so all facts are equally
  unconstrained. In the biographies (E17) the constraint data were the facts.
  The posterior can only know what its constraints contain, so the
  "posterior on a pretrained model" needs constraints that cover the
  pretraining data's facts (at their frequencies) -- i.e. projection on a
  representative share of the pretraining corpus, and E24 says the coverage
  signal lives in the spectrum's tail, so top-k will not do.

## E27 Speed-ups, part 1: TF32 and projection batch size

- **Date / job.** 2026-10-28; `28_bio_speedups.lsf` elements 1-2 (78bdee7).
- **Results.** H1 TF32 (batch 16): precompute 30.9 min vs 38.3 fp32
  (1.24x), sweeps 38 s vs 41 s (1.08x), fine-tune 158 s vs 166 s (1.05x); and
  the alpha search **failed**: under TF32 even the smallest grid step
  changed a document's NLL by more than tol (0.00105 nats), i.e. TF32's
  rounding noise in the per-token losses exceeds the tolerance. H2 batch 4
  (+TF32): precompute 27.6 min (1.4x vs fp32 batch 16, not the ~4x a FLOP
  count predicts). Elements 2-3 killed (TF32 alpha would fail the same way).
- **Showed.** H1 refuted: the passes are not matmul-bound, and TF32 is too
  noisy for the alpha measurement (fixed: alpha and residuals now always
  fp32). H2 mostly refuted: smaller batches do less work per row but run
  less efficiently. Both point to overhead-bound passes -> H5 (job 29).

## E27 Speed-ups, part 2: fewer sweeps, faster alpha search

- **Date / job.** 2026-10-28; `28_bio_speedups.lsf` element 4 (fp32, batch
  16, row_batch 16; snapshots at 5 / 10 / 25 / 50 sweeps, each with its own
  measured alpha; minimum-first alpha search).
- **Results.** Precompute 39 min, sweeps 41 s.

  | sweeps | sweep time | residual | alpha | ‖δ‖ | unseen | rare | wrong | worst dNLL |
  |---|---|---|---|---|---|---|---|---|
  | 5 | 3.5 min | 0.114 | 1.33e6 | 1.22 | 0.854 | 0.788 | 0.787 | 0.0011 |
  | 10 | 6.9 min | 0.056 | 3.26e5 | 2.46 | 0.856 | 0.800 | 0.801 | 0.0012 |
  | 25 | 17 min | 0.023 | 2.26e5 | 2.95 | 0.859 | 0.803 | 0.788 | 0.0010 |
  | 50 | 35 min | 0.013 | 2.36e5 | 2.89 | 0.861 | 0.801 | 0.798 | 0.0010 |

  (MI AUROC within MAP-entropy quintiles; isotropic 0.705 / 0.615 / 0.768.
  Held-out logistic unseen 0.908-0.909 and rare 0.930-0.932 at every sweep
  count. No sample over tol at any snapshot; isotropic 41%.)
  H4: alpha at 25 sweeps 2.2635e5 vs E25's full search 2.2597e5 (0.2%),
  search time 3.7 min vs 13 min (3.5x).
- **Showed.** H3 holds: 5 sweeps keep the signal within the seed spread
  (E24: up to 0.05), 10 sweeps match 25-50. The less converged samples keep
  more row-space content, so the measured alpha shrinks them (‖δ‖ 1.22 at
  5 sweeps) and the fit is safe at any sweep count; the ranking survives
  the smaller scale. H4 holds. With these, the sweeps and alpha are minor
  and the precompute dominates: batch 16 at 10 sweeps ~39 + 7 + 4 = 50 min
  (~18 fine-tunes, vs 68 min in E25 and 12.6 h in E17). Batch 4 / rb 256
  could give ~8 + 26 + 4 = 38 min (~14 fine-tunes) if its sweeps converge
  as fast per sweep (untested: smaller batches = more, smaller blocks).
  Bio-specific: on the pretrained run (E26) the residual converges ~2x
  slower per sweep (0.067 at 25), so a stopping rule (alpha change between
  snapshots < a few %) is safer than a fixed count. Even at ~18 fine-tunes
  the coverage conclusion of E25 stands (the 2-member ensemble beats it).

## E27 Speed-ups, part 3: where the precompute time goes

- **Date / job.** 2026-10-28; `29_bench_precompute.lsf` (902f374, H100,
  fp32). One batch's J J^T timed per row_batch (rows per vmapped VJP/JVP),
  plus a sweep of 8 vectors, extrapolated to the full bio run (25 sweeps).
- **Results** (full-run estimates; E25 measured precompute 38 min, 25
  sweeps 17 min at batch 16 / row_batch 16):

  | batch | precompute rb 16 | rb 64 | rb 128 | rb 256 | 25 sweeps |
  |---|---|---|---|---|---|
  | 16 | 38 min | 34 min (1.15x, 40 GB) | OOM | OOM | 17 min |
  | 4 | 27 min | 9.6 min | 9.0 min | 8.4 min (3.4x, 30 GB) | 64 min |
  | 1 | 29 min | 11 min | 11 min | 11 min (3.1x) | 253 min |

- **Showed.** H5 holds where each call does little work: at batch 1-4,
  64+ rows per call cut the precompute ~3x (overhead-bound), at batch 16
  memory caps it at 1.15x (compute-bound). But the sweeps go the other way:
  small batches make them overhead-bound (4x / 15x slower at batch 4 / 1),
  and alternating projections are sequential over batches, so they cannot
  be merged. Best totals at 25 sweeps: batch 16 / rb 64 ~51 min vs 55 now;
  batch 4 / rb 256 ~72 min. **The setup is near its floor on this
  hardware**; the remaining lever is the number of sweeps (H3: if 10 suffice,
  batch 4 / rb 256 gives ~34 min, ~12 fine-tunes).

## E28 Error detection with ~500 errors, three replications

- **Date / job.** 2026-10-28; `30_bio_errors.lsf` array 1-3 (42550f4, H100).
  Each element its own corpus seed (people, facts, theta_map, posterior,
  8-member ensemble); 40 / 300 / 300 / 100 / 40 / 40 people at f = 0 / 1 /
  2 / 4 / 8 / 16 (2260 biographies, 3280 probes). Posterior: batch 16, 25
  sweeps (snapshot at 10), minimum-first alpha. Paired bootstrap with
  `bootstrap_bio.py` (`hpc_results/bootstrap_bio_err.json`).
- **Results.** MAP accuracy f = 1 / 2 / 4: 0.67-0.73 / 0.86-0.91 /
  0.96-0.99; 584 / 561 / 443 wrong answers. Posterior ‖δ‖ 2.5-2.7, no
  document over tol (isotropic 38-41%; ensemble ‖δ‖ 111, 96-97%).
  Within-entropy AUROC per replication:

  | task | posterior (25) | ensemble (8) | MAP 1-conf | isotropic |
  |---|---|---|---|---|
  | unseen | 0.774 / 0.814 / 0.800 | 0.871 / 0.896 / 0.869 | 0.580 / 0.595 / 0.613 | 0.654 / 0.637 / 0.695 |
  | rare | 0.845 / 0.862 / 0.787 | 0.977 / 0.980 / 0.979 | 0.745 / 0.659 / 0.781 | 0.706 / 0.540 / 0.707 |
  | wrong | 0.823 / 0.758 / 0.801 | 0.732 / 0.777 / 0.801 | 0.723 / 0.702 / 0.716 | 0.735 / 0.649 / 0.727 |

  Posterior minus (mean over replications, 95% CI from probes resampled
  within each): wrong vs ensemble +0.024 [+0.009, +0.061], vs MAP 1-conf
  +0.081 [+0.061, +0.108], vs isotropic +0.091 [+0.068, +0.114]; unseen vs
  ensemble -0.082 [-0.110, -0.057]; rare vs ensemble -0.147 [-0.192,
  -0.112]. 10 sweeps = 25 sweeps on every task (gaps <= 0.003).
  Held-out logistic on wrong, softmax -> + posterior MI / + ensemble MI:
  0.848 -> 0.878 / 0.847; 0.867 -> 0.882 / 0.872; 0.885 -> 0.906 / 0.892.
  Cost: precompute 71 min, 25 sweeps 31 min, alpha 6.7 min = 109 min,
  ~21 fine-tunes (311 s each); the 8-member ensemble 41 min.
- **Showed.** With ~10x the errors the picture is clear on two points and
  mixed on one. (1) The posterior beats the softmax on wrong answers in
  every replication (+0.08 within quintiles, +0.015-0.030 logistic), so
  E25b's "no better than MAP 1-conf" was a small-sample artefact. (2) The
  ensemble wins coverage by a wide margin everywhere. (3) Against the
  ensemble on wrong answers the posterior is ahead on average, but by
  replication +0.091 / -0.019 / 0.000: the CI counts probe noise with the
  three worlds fixed, so the honest reading is "at least as good, ahead in
  one of three". Its clearer edge is complementarity: the ensemble's MI
  adds ~0.00-0.007 to the softmax on errors, the posterior's 0.015-0.030
  in all three. At ~2.5x the ensemble's training compute.

## E28b Ensemble + posterior combined

- **Date / job.** 2026-10-28; local (`combine_bio.py`, 0 GPU) on E28's
  per-probe scores (`hpc_results/combine_bio_err.json`). Held-out logistic
  on softmax (entropy + 1-conf) + log MI of posterior (25 sweeps), ensemble
  (8), or both; 2 folds by person, mean over 10 random person splits. Plus
  an unfitted score: mean of the two MIs' ranks, within entropy quintiles.
- **Results** (replications 1 / 2 / 3, mean):

  | task | softmax | +post | +ens | +post+ens | rank mean (within) |
  |---|---|---|---|---|---|
  | unseen | 0.786 | 0.851 | 0.904 | **0.921** (0.926 / 0.928 / 0.908) | 0.902 (ens alone 0.879) |
  | rare | 0.909 | 0.937 | 0.988 | **0.990** (0.990 / 0.992 / 0.988) | 0.971 (ens 0.979) |
  | wrong | 0.868 | 0.889 | 0.871 | **0.898** (0.884 / 0.892 / 0.917) | 0.817 (post 0.794, ens 0.770) |

- **Showed.** The two are complementary: both MIs together beat either
  alone in every replication on unseen (+0.017 over the ensemble) and wrong
  (+0.009 over the posterior, +0.027 over the ensemble); rare is at the
  ceiling. The unfitted rank mean shows the same without any fitting
  (unseen 0.902 vs 0.879, wrong 0.817 vs 0.794 / 0.770). Caveat: the
  combination has 16 forward passes and ~29 fine-tunes of training compute
  against 8 / 8 for the ensemble; a 16-member ensemble is the missing
  control for "more members would do the same".

## E28c 16-member ensemble control

- **Date / job.** 2026-10-30; `31_bio_ens16.lsf` array 1-3 (091c975, H100):
  8 more fine-tunes (seeds 9-16, ~300 s each) per E28 replication, evaluated
  with the posterior; `combine_bio.py` locally
  (`hpc_results/combine_bio_err_ens16.json`). ens8 = E28's members 1-8,
  ens8b = the new 9-16, ens16 = all (one MI); ens8+ens8b = both MIs as two
  features.
- **Results** (held-out logistic AUROC, mean of 3 replications; 16 forward
  passes marked *):

  | task | softmax | +post | +ens8 | +ens16* | +ens8+ens8b* | +post+ens8* | +post+ens16 |
  |---|---|---|---|---|---|---|---|
  | unseen | 0.786 | 0.851 | 0.904 | 0.915 | **0.922** | 0.921 | 0.927 |
  | rare | 0.909 | 0.937 | 0.988 | 0.992 | **0.994** | 0.990 | 0.993 |
  | wrong | 0.868 | 0.889 | 0.871 | 0.873 | 0.873 | **0.898** | 0.899 |

  Wrong per replication, post+ens8 vs ens16: 0.884 / 0.892 / 0.916 vs
  0.850 / 0.873 / 0.894. Within entropy quintiles (unfitted rank mean):
  wrong post+ens8 0.817 vs ens16 0.777, ens8+ens8b 0.786; unseen 0.902 vs
  0.893 / 0.903; rare 0.971 vs 0.986 / 0.989.
- **Showed.** At equal inference cost (16 passes) the posterior's gain on
  wrong answers is not a member count effect: 8 more members add 0.002 to
  the ensemble on errors, the posterior 0.025 (+0.03 / +0.02 / +0.02 by
  replication). On coverage 8 more members do as well as or better than
  the posterior (unseen tie, rare +0.004). So the posterior adds something
  the ensemble lacks only on errors; on coverage a bigger ensemble is the
  better buy (and cheaper: 16 fine-tunes vs 8 + ~21 for post+ens8).

---

## E30 Why the posterior catches errors (bio, E28's replications)

- **Date / job.** 2026-10-31; `33_bio_error_breakdown.lsf` array 1-3 (a772320,
  gpuh100, ~50 s per element), `error_breakdown.py` on E28's
  `bio_eval_err{1,2,3}_ens16.json`: 3120 seen probes per replication,
  584 / 561 / 443 wrong. Within-entropy AUROC (5 strata of MAP entropy),
  mean of the three replications.
- **Results.** By error type (n = errors per replication, averaged):

  | error type | n | post | ens16 | ens8 | 1-conf | train fit |
  |---|---|---|---|---|---|---|
  | swap (another training value) | 130 | **0.780** | 0.708 | 0.710 | 0.714 | 0.660 |
  | other | 400 | **0.803** | 0.790 | 0.780 | 0.720 | 0.704 |
  | first answer token wrong | 281 | 0.767 | **0.842** | 0.833 | 0.666 | 0.667 |
  | later answer tokens wrong | 248 | **0.792** | 0.701 | 0.695 | 0.709 | 0.691 |

  By training frequency (rep 3 has too few f = 4 errors to report):

  | f | n_wrong | post | ens16 | ens8 | 1-conf | train fit |
  |---|---|---|---|---|---|---|
  | 1 | 369 | **0.807** | 0.728 | 0.723 | 0.777 | 0.696 |
  | 2 | 147 | **0.875** | 0.732 | 0.717 | 0.872 | 0.726 |
  | 4 | 16 | 0.925 | 0.688 | 0.691 | **0.934** | 0.775 |

  Held-out logistic (folds by name), mean of 3: softmax 0.868, +train fit
  0.857, **+post 0.889**, +train fit + post **0.898**, +ens16 0.873,
  +train fit + ens16 0.890, +ens8 0.871, +train fit + ens8 0.887.
  Spearman with the fact's training-fit NLL: post 0.547, ens16 0.269,
  1-conf 0.641. Overlap at the 20% most uncertain seen probes, post vs
  ens16: both 205, post only 123, ens16 only 79, neither 122 (per
  replication); post vs train fit: post only 179, train fit only 102.
- **Showed.** The mechanism is **partiality of the fit, not the fit
  itself**. The posterior's edge over the softmax is largest exactly where
  the fact was seen often enough to be fit (f = 2: 0.875 vs 0.872; f = 4:
  0.925 vs 0.934, i.e. a tie) but it still beats the softmax by +0.03 at
  f = 1, and it beats the 16-member ensemble by +0.14 / +0.14 / +0.24 at
  f = 1 / 2 / 4. The ensemble inverts this: it is *best* on errors it can
  only catch as novelty (first-token errors, 0.842 vs the posterior's
  0.767) and near-chance on later-token errors (0.701), where the first
  token is right and only the continuation is wrong. The posterior catches
  the opposite class: a near-miss continuation (`Oslo` -> ` L`, `Lille`
  -> ` Bille`) moves a token the constraints had seen, so the samples
  disagree about it, whereas every ensemble member makes the same near-miss
  and the ensemble cannot see it. The posterior also tracks the training
  fit far more closely than the ensemble does (rho 0.55 vs 0.27) but still
  adds beyond it in the logistic test (0.889 -> 0.898), and flags 179
  errors the training fit misses. So the gain is not "the ensemble has not
  converged": it is that a projected posterior retains a local sensitivity
  to individual constrained tokens that independent fine-tunes average
  away.

## E29 PopQA knowledge injection (three replications)

- **Date / job.** 2026-10-31 to 11-02; `32_popqa_errors.lsf` array 1-3
  (element 2) and `pb_popqa_fix[1,3]` (elements 1, 3; null-subject fix).
  2450 probes per replication; theta_map, 16-member LoRA ensemble,
  posterior (25 sweeps). `combine_bio.py` (`hpc_results/combine_popqa.json`)
  and `bootstrap_bio.py` (`hpc_results/bootstrap_popqa.json`) over all three.
- **Results.** MAP accuracy f = 0 / 1 / 2 / 4 / 8: 0.11-0.13 / 0.92-0.93 /
  0.98 / 0.99-1.0 / 1.0, so only 76 / 82 / 82 wrong answers (bio: ~550).
  Within-entropy AUROC per replication:

  | task | post | ens16 | ens8 | MAP 1-conf | isotropic |
  |---|---|---|---|---|---|
  | unseen | 0.621 / 0.638 / 0.773 | 0.707 / 0.851 / 0.770 | 0.722 / 0.866 / 0.779 | 0.716 / 0.653 / 0.730 | 0.518 / 0.443 / 0.595 |
  | rare | 0.789 / 0.635 / 0.825 | 0.932 / 0.905 / 0.916 | 0.929 / 0.890 / 0.924 | 0.789 / 0.585 / 0.799 | 0.686 / 0.390 / 0.649 |
  | wrong | 0.834 / 0.703 / 0.837 | 0.772 / 0.791 / 0.784 | 0.758 / 0.800 / 0.761 | **0.881 / 0.816 / 0.885** | 0.724 / 0.712 / 0.825 |

  Posterior minus (bootstrap): wrong vs ens16 +0.009 [-0.059, +0.073], vs
  MAP 1-conf -0.069 [-0.162, -0.001]; unseen vs ens16 -0.098 [-0.161,
  -0.042]; rare vs ens16 -0.168; vs isotropic +0.16 / +0.18 on coverage.
  Held-out logistic (mean of 3): wrong softmax 0.940, + post 0.943, + ens16
  0.940, + post + ens8 0.944, + ens8 + ens8b 0.940; unseen 0.921 / 0.923 /
  0.949 / 0.952 / 0.949; rare 0.917 / 0.922 / 0.962 / 0.960 / 0.964.
  Error types (`error_breakdown_popqa*.json`): 61-69 of the ~80 errors per
  replication have the first answer token wrong; swaps 7-10, later-token
  errors 13-20.
- **Showed.** E28's error-detection result does not carry over to real
  facts in this design. The softmax is already at 0.94 on errors and
  neither the posterior (+0.003) nor the ensemble (+0.000) adds to it; the
  MAP's own confidence beats both within entropy strata. On coverage the
  ensemble wins as on bio, the posterior still beats isotropic but adds
  nothing to the softmax. Consistent with E30's mechanism: the posterior's
  edge on bio is on near-miss continuations (swaps, later-token errors),
  and PopQA's few errors are mostly first-token misses, the class where it
  is weakest. Confounds: the base model already knows many PopQA facts
  (11-13% right at f = 0), so the fine-tune mostly re-teaches and leaves
  ~80 errors per replication; a harder injection (less training, or facts
  the base model cannot know) would be needed to test real facts with as
  many errors as bio.
## E31 Full fine-tuning vs LoRA (bio, three replications)

- **Date / job.** 2026-11-02 to 11-03; `34_bio_full.lsf` elements 1-3
  (job 29872208). E28's three bio corpora; theta_map by full fine-tuning
  (all 135M weights, lr 2e-5, 20 epochs), an 8-member full ensemble, and
  the projected posterior over all weights (10 sweeps) with an isotropic
  prior (`post`) and a per-tensor RMS-scaled prior (`post_rms`). Compared
  with E28/E28c's LoRA world on the same corpora, each world on its own
  MAP's errors (`bio_full_eval{1,2,3}.json`,
  `error_breakdown_bio_full{1,2,3}.json`, `bootstrap_bio_full.json`,
  `logs/29872208_*_full.out`; figure `plot_full_vs_lora.py`).
- **Results.** The full MAP answers fewer probes: f = 1 / 2 / 4 accuracy
  0.41-0.46 / 0.67-0.70 / 0.84-0.90 (LoRA 0.67-0.73 / 0.86-0.90 / 0.96),
  so 1181 / 1053 / 1140 errors (LoRA 584 / 561 / 443). Within-entropy
  AUROC, rep 1 / 2 / 3:

  | task | post | post_rms | isotropic | full ens8 | MAP 1-conf | LoRA post | LoRA ens8 |
  |---|---|---|---|---|---|---|---|
  | unseen | 0.666 / 0.698 / 0.703 | 0.666 / 0.697 / 0.688 | 0.617 / 0.628 / 0.588 | **0.761 / 0.766 / 0.731** | 0.554 / 0.612 / 0.522 | 0.774 / 0.814 / 0.800 | 0.871 / 0.896 / 0.869 |
  | rare | 0.691 / 0.635 / 0.636 | 0.681 / 0.627 / 0.638 | 0.581 / 0.603 / 0.547 | **0.876 / 0.682 / 0.843** | 0.665 / 0.655 / 0.573 | 0.845 / 0.862 / 0.787 | 0.977 / 0.980 / 0.979 |
  | wrong | 0.753 / 0.742 / 0.717 | 0.754 / 0.740 / 0.719 | 0.686 / 0.684 / 0.668 | **0.767 / 0.754 / 0.730** | 0.697 / 0.676 / 0.694 | 0.823 / 0.758 / 0.801 | 0.732 / 0.777 / 0.801 |

  Paired bootstrap, full post minus: on wrong, full ens8 -0.013 [-0.027,
  -0.000], MAP 1-conf +0.048 [+0.037, +0.062], post_rms -0.000 [-0.003,
  +0.003], isotropic +0.058; on unseen, ens8 -0.064 [-0.096, -0.032],
  1-conf +0.126; on rare, ens8 -0.146. Held-out logistic on wrong, gain
  over the softmax (0.812 / 0.816 / 0.811): post +0.023 / +0.021 / +0.009,
  post_rms the same, isotropic +0.003 / +0.007 / 0.000, full ens8 +0.034 /
  +0.026 / +0.017 (LoRA world: post +0.030 / +0.015 / +0.021, ens8 -0.001
  / +0.005 / +0.007). Error types (within entropy, mean of 3): later-token
  errors post 0.835 vs ens 0.803; swaps 0.835 vs 0.827; first-token errors
  0.637 vs 0.737; other values 0.720 vs 0.740. Fit: both projected
  posteriors keep every training sequence within tolerance (worst dNLL
  0.0011), isotropic breaks it on 29-34%, the full ensemble (‖δ‖ 11.6-11.8
  vs 1.9-2.5) on 95%. post and post_rms flag the same top-20% errors
  (91-93% overlap).
  Cost (H100): a full fine-tune takes 242 s (LoRA 311 s), the projection
  of 8 samples over 134.5M weights 5982-7045 s (iso) and 6576-6691 s (rms)
  for 122k J^L rows, i.e. ~100-110 min per prior, ~2x LoRA's 10-sweep
  posterior (~50 min, E27) and ~25 full fine-tunes; the 8-member full
  ensemble costs 32 min. A whole element (MAP, two posteriors, ensemble,
  evaluation) ran 4.4-4.5 h. At 10 sweeps the kernel residual is
  0.10-0.14 (iso) and 0.02-0.03 (rms), far above LoRA's, but the measured
  alpha absorbs it: the fit holds (above). Measured alpha 3.5e7 / 3.0e7 /
  2.1e7 (iso, ‖δ‖ 1.97 / 2.12 / 2.51); rms 2.3e6 / 9.2e5 / 9.9e5 in
  z = θ/s (‖δ‖ in θ 1.36 / 2.16 / 2.09), RMS per tensor 0.04-1.82.
- **Showed.** (1) The RMS prior changes nothing: same AUROCs (bootstrap
  gap 0.000 on wrong), same flagged errors. E31's hypothesis that an
  isotropic prior over all tensors is badly scaled, and that LoRA works
  mainly as a sensible prior, is not supported; the projection, not the
  prior scale, sets what moves. (2) The posterior still beats the softmax
  on errors (+0.048, CI excludes 0) and adds to it in the logistic test,
  and its edge is again on later-token errors, with the ensemble ahead on
  first-token errors (E30's split reproduces in all three). (3) But in the
  full world the ensemble is the better error detector, narrowly (-0.013,
  CI just touching 0) and with a larger logistic gain in every
  replication, whereas LoRA's ensemble added ~nothing to the softmax:
  full fine-tunes from different seeds diverge more than LoRA runs and
  so disagree on errors too. (4) Everything is weaker on coverage than
  with LoRA (posterior unseen -0.11, ensemble -0.12), plausibly because
  the full MAP has not learnt many of the f = 1 / 2 facts it is scored as
  having seen. (5) At ~2x LoRA's posterior cost and ~3x the full
  ensemble's, the full-weight posterior is not worth it here. Confound:
  the full MAP's accuracy is well below LoRA's, so the two worlds' error
  sets differ in size and kind (below).
- **Why the full MAP is less accurate (2026-11-03).** Not underfitting:
  its corpus NLL is lower than LoRA's (0.110 / 0.109 / 0.107 vs 0.130 /
  0.127 / 0.121),
  and on the facts it gets wrong the answer tokens in the training
  documents are fit better (median NLL 0.003-0.009 vs 0.01-0.04, f = 2 / 4,
  from `error_breakdown` examples). It recites the documents but cannot
  answer the probe. Split by whether the probe sentence ("X studied at Y")
  occurs verbatim in training (corpora regenerated with
  `make_bio_corpus.py`), f = 1 accuracy rep 1 / 2 / 3: LoRA 0.76 / 0.74 /
  0.77 when it does, 0.63 / 0.65 / 0.70 when only another phrasing does;
  full 0.51 / 0.59 / 0.55 and 0.36 / 0.39 / 0.38. Both lose on paraphrase, but the full model fails even
  on the exact sentence, without the rest of the biography before it.
  **Corrected by E35:** the explanation offered here (full fine-tuning
  binds facts to their document context, LoRA stores them retrievably) is
  wrong. It was the learning rate: full fine-tuning at lr 1e-4 answers more
  probes than LoRA, also in phrasings never seen for that fact.

## E35 Full fine-tuning: learning rate and phrasings

- **Date / job.** 2026-11-05; `35_full_lr_sweep.lsf` (job 29900277, 36 min).
  `probe_phrasings.py`: every fact asked in all three phrasings,
  teacher-forced exact match, "seen" = that exact sentence is in training;
  "all" = the fact answered in every phrasing. E28's LoRA and E31's full
  MAPs on corpora 1-3, plus full fine-tuning on corpus 1 at other
  settings (`hpc_results/phrasings_*.json`).
- **Results.** f = 1 (corpus 1; LoRA / E31 full on corpora 2, 3 within
  ~0.05 of these):

  | model | probe | seen | unseen | any | all |
  |---|---|---|---|---|---|
  | LoRA, lr 1e-3, 20 ep | 0.672 | 0.687 | 0.565 | 0.787 | 0.373 |
  | full, lr 2e-5, 20 ep (E31) | 0.409 | 0.528 | 0.330 | 0.660 | 0.162 |
  | full, lr 2e-5, 40 ep | 0.487 | 0.575 | 0.390 | 0.708 | 0.200 |
  | full, lr 5e-5, 20 ep | 0.606 | 0.612 | 0.500 | 0.749 | 0.288 |
  | full, lr 1e-4, 20 ep | 0.760 | 0.759 | 0.666 | 0.862 | 0.467 |
  | full, lr 1e-4, 40 ep | **0.789** | **0.784** | 0.704 | **0.882** | 0.513 |
  | full, lr 3e-4, 20 ep | 0.738 | 0.771 | 0.693 | 0.849 | **0.562** |

  At f = 2 the same order (full lr 1e-4 0.933, 40 ep 0.949, LoRA 0.855);
  f = 0 stays at 0.03-0.06 everywhere. Final training loss does not track
  any of this (0.104-0.123 for all settings: most of it is the
  unpredictable choice of template and person).
- **Showed.** E31's full MAP was undertrained, not limited by full
  fine-tuning: from lr 1e-4 it beats LoRA on every column, including facts
  asked in a phrasing never seen for them (0.67-0.70 vs 0.57), and lr 3e-4
  gives the most facts known in every phrasing (0.56 vs 0.37). E31's
  full-vs-LoRA comparison therefore ran at a poor setting and should be
  repeated at lr 1e-4 (20 epochs: same cost as E31's MAP). Both kinds of
  model still lose ~0.1 on rephrased facts.

## E36 Sketched J J^T precompute

- **Date / job.** 2026-11-05; `36_sketch.lsf` (job 29900278). `--sketch
  192`: per batch, S J_b J_b^T S^T for a Gaussian S (192 x rows) instead of
  J_b J_b^T (~760 rows), grown by 64 if the kept rank exceeds k - 16 (it
  never did). 10 sweeps, same seed (same eps) as the exact run. Element 1:
  LoRA on E28's corpus 1, exact and sketched in the same job; element 2:
  the full model on E31's corpus 1 (lr 2e-5 MAP), vs E31's exact run.
- **Results.**

  | | precompute | sweeps | projection | kept rank | alpha | ‖δ‖ |
  |---|---|---|---|---|---|---|
  | LoRA exact | 5367 s | 804 s | 6171 s | 25,513 | 3.34e5 | 2.42 |
  | LoRA sketch | **1084 s** (4.95x) | 807 s | **1890 s** (3.3x) | 22,031 | 5.30e5 | 1.93 |
  | full exact (E31) | ~5400-5900 s | ~600 s | 6025 s | | 3.46e7 | 1.97 |
  | full sketch | **1403 s** (~4x) | ~700 s | **2101 s** (2.9x) | 19,637 | 4.74e7 | 1.69 |

  Same-eps samples, exact vs sketched (LoRA): cosine 0.9992-0.9993 for all
  8; the norm ratio 0.794 is exactly sqrt(alpha_exact / alpha_sketch), i.e.
  the projections agree and only the measured scale differs. Within-entropy
  AUROC exact / sketch: LoRA unseen 0.773 / 0.775, rare 0.840 / 0.843,
  wrong 0.824 / 0.817; full 0.666 / 0.660, 0.691 / 0.679, 0.753 / 0.749.
  Logistic gains over the softmax equal to 0.001. No sequence over tol.
  (This node ran ~2x slower than E27's: LoRA's exact precompute took 89
  min vs 39.)
- **Showed.** The sketch gives the same posterior for a fifth of the
  precompute: the samples point the same way (cos 0.999), and the AUROCs
  and fit are unchanged within 0.012. It keeps ~14% fewer directions above
  the cutoff (22.0k vs 25.5k kept rank), which leaves a little more row
  space in the samples, so the measured alpha shrinks them by ~20%; the
  ranking does not care. Projection time falls 3.3x (LoRA) / 2.9x (full),
  and the sweeps are now ~43% of it. On E27's hardware this makes the LoRA
  posterior ~8 + 7 + 4 = ~19 min, ~4 LoRA fine-tunes (half the 8-member
  ensemble); 5 sweeps (E27: nearly as good) would give ~15 min. Next
  levers: fewer sweeps, and k (192 never had to grow: per-batch rank <= 176).

## E37 Full fine-tuning at lr 1e-4 vs LoRA (bio, three replications)

- **Date / job.** 2026-11-05 to 11-06; `37_bio_full_lr.lsf` (job 29901454).
  E31's design at E35's learning rate: full theta_map (lr 1e-4, 20 epochs),
  8-member full ensemble, projected posterior over all weights with the
  sketched precompute (192), 10 sweeps, isotropic prior
  (`bio_full{s}_lr1e-4_eval.json`, `error_breakdown_bio_full{s}_lr1e-4.json`,
  `phrasings_bio_full{s}_lr1e-4.json`, `bootstrap_bio_full_lr1e-4.json`).
- **Results.** The full MAP now matches or beats LoRA: f = 1 accuracy
  0.76 / 0.69 / 0.73 (LoRA 0.67 / 0.68 / 0.73), in every phrasing 0.47 /
  0.39 / 0.40 (LoRA 0.37 / 0.34 / 0.38); 378 / 550 / 433 errors (LoRA 584
  / 561 / 443). Within-entropy AUROC, mean of 3 (LoRA world in brackets):

  | task | full post | full ens8 | full ens2 | MAP 1-conf |
  |---|---|---|---|---|
  | unseen | 0.754 (0.796) | **0.864** (0.879) | 0.839 | 0.650 (0.596) |
  | rare | 0.789 (0.831) | **0.920** (0.979) | 0.901 | 0.632 (0.728) |
  | wrong | 0.710 (0.794) | **0.773** (0.770) | 0.762 | 0.611 (0.713) |

  Bootstrap, full post minus: ens8 unseen -0.110 [-0.145, -0.051], rare
  -0.131, wrong -0.063 [-0.099, +0.027]; MAP 1-conf on wrong +0.099
  [+0.043, +0.120]. Held-out logistic on wrong: the softmax alone is
  already 0.913, + post +0.008, + ens8 +0.002 (LoRA world: softmax 0.867,
  + post +0.022). The posterior still leads on later-token errors in two
  of three replications (0.80-0.81 vs ens 0.58-0.83) and trails on
  first-token errors (0.55-0.66 vs 0.70-0.87). Fit: posterior ‖δ‖
  2.5-6.2, 0% of sequences over tol; ensemble members ‖δ‖ 63-78 (E31:
  11.6), 96% over.
- **Showed.** With a well-trained full MAP the full-weight posterior is
  worse than the LoRA one on every task (-0.04 to -0.08), and the full
  ensemble beats it everywhere (wrong: -0.063, CI touching 0). LoRA's
  error-detection edge (E28) does not carry over to full fine-tuning: the
  full MAP's softmax already ranks its errors well in the logistic test
  (0.913) and neither score adds much. The posterior still beats the
  MAP's confidence within entropy strata and keeps the fit. For this
  paper, LoRA is the setting where the projected posterior is worth it.

## E38 Sketched LoRA posterior vs LoRA ensembles at equal cost

- **Date / job.** 2026-11-05 to 11-06; `38_lora_equal_cost.lsf` (job
  29901456). E28's corpora and theta_maps; posterior with `--sketch 192`
  and the VJP-only Gram, 10 sweeps with a 5-sweep snapshot (each its own
  measured alpha); E28's members 1-8 as 2-, 4- and 8-member ensembles
  (`bio_sketch_eval{s}.json`, `posterior_bio_sketch{s}.json`,
  `bootstrap_bio_sketch.json`).
- **Cost.** Precompute 476-479 s (E36's JVP sketch: 1084 s on a slower
  node; E27's exact: 39 min); 5 sweeps 374-381 s, 10 sweeps 748-762 s;
  alpha search 286-334 s for both snapshots. Posterior at 5 sweeps
  ~1000-1100 s, at 10 ~1400-1500 s (the alpha time covers both
  snapshots, so a single run's is about half). A LoRA fine-tune on the
  same node took 302 / 310 / 314 s (seed 99, logs 29901456_*), so the
  posterior costs ~3.3 fine-tunes at 5 sweeps and ~4.5 at 10.
- **Results.** Within-entropy AUROC, mean of 3 (ens2 / ens4 = mean over
  the disjoint member groups):

  | task | post 5 sweeps | post 10 | ens2 | ens4 | ens8 | MAP 1-conf |
  |---|---|---|---|---|---|---|
  | unseen | 0.788 | 0.790 | 0.824 | 0.861 | 0.879 | 0.596 |
  | rare | 0.814 | 0.823 | 0.931 | 0.962 | 0.979 | 0.728 |
  | wrong | **0.784** | **0.786** | 0.736 | 0.759 | 0.770 | 0.713 |

  Bootstrap, post (5 sweeps) minus: on wrong, ens2 [2:0] +0.037 [+0.018,
  +0.069], ens4 [4:0] +0.015 [-0.001, +0.053], ens8 +0.014 [-0.003,
  +0.051], MAP 1-conf +0.070; on unseen, ens2 -0.054 [-0.080, -0.025];
  on rare, ens2 -0.112. Held-out logistic gain over the softmax on wrong:
  post +0.021, ens2 -0.006, ens4 0.000, ens8 +0.004; on unseen post
  +0.060 vs ens2 +0.081, ens4 +0.107.
- **Showed.** At ~3.3 fine-tunes the LoRA posterior is the best of the
  four scores on wrong answers: clearly ahead of a 2-member ensemble,
  narrowly ahead of 4 and 8 members (CIs touching 0), and the only one
  that adds to the softmax in the logistic test. On coverage even 2
  members beat it. 5 sweeps = 10 sweeps. The posterior's niche is
  catching errors on facts the model was trained on, at a cost between a
  3- and a 4-member ensemble.

## E39 SmolLM2-360M: posterior vs ensembles at equal cost

- **Date / job.** 2026-11-06; `39_bio_360m.lsf` (job 29905055). E28's bio
  corpora 1-3 on SmolLM2-360M (LoRA P = 3.52M), E38's design: sketch 192
  with the VJP-only Gram (`--max-sketch-gb 40`), 5 and 10 sweeps, members
  1-8 (`bio360_eval{s}.json`, `posterior_bio360_{s}.json`,
  `bootstrap_bio360.json`, `error_breakdown_bio360_{s}.json`).
- **Cost.** Fine-tune 362-370 s (10 per element; 135M: ~305 s).
  Precompute 927-952 s (135M: ~478 s); per-batch rank 18.8-19.8k of
  122k rows (17-18% of the 108k target-token rows, 27.3k J J^T columns formed); 5 sweeps 504-513 s;
  alpha 306-550 s for both snapshots. Posterior at 5 sweeps ~1600 s =
  ~4.4 fine-tunes (135M: 3.3), at 10 ~2250 s = ~6.2. The posterior's
  cost grows with P, the fine-tune's barely.
- **Accuracy.** MAP exact match at f = 1: 0.74-0.78 (135M: 0.67-0.73);
  331-404 wrong of 3120 seen probes.
- **Results.** Within-entropy AUROC, mean of 3 (ens2 / ens4 = mean over
  the disjoint member groups):

  | task | post 5 | post 10 | ens2 | ens4 | ens8 | MAP 1-conf |
  |---|---|---|---|---|---|---|
  | unseen | 0.817 | 0.818 | 0.871 | 0.898 | 0.918 | 0.558 |
  | rare | 0.801 | 0.811 | 0.912 | 0.950 | 0.974 | 0.591 |
  | wrong | 0.764 | 0.768 | 0.786 | 0.814 | 0.836 | 0.658 |

  Bootstrap, post 5 minus (first groups): on wrong, ens2 [2:0] -0.033
  [-0.077, +0.024], ens4 [4:0] -0.065 [-0.112, -0.003], ens8 -0.072
  [-0.122, -0.013], MAP 1-conf +0.105 [+0.073, +0.142]; on unseen ens2
  -0.056, on rare ens2 -0.119. Per replication on wrong the posterior is
  0.710 / 0.822 / 0.759 (ens8 0.841 / 0.815 / 0.852): large spread.
  Held-out logistic gain over the softmax on wrong: post +0.020, ens2
  -0.005, ens4 0.000, ens8 +0.004 (as at 135M); on unseen post +0.056 vs
  ens2 +0.067, ens4 +0.085.
- **Showed.** E38's headline does not carry to 360M: ensembles of 4+
  members beat the posterior on wrong answers, at a cost ratio that also
  moved against it (4.4 fine-tunes). What survives at both sizes is the
  logistic test: the posterior is the only score that adds to the softmax
  on wrong answers (+0.02); ensemble MI is mostly redundant with the
  softmax there. The per-batch rank stays a small fraction of the rows.

## E40 Harder PopQA: real facts with ~600 errors

- **Date / job.** 2026-11-06; `40_popqa_hard.lsf` (job 29905056). E29's
  PopQA corpora; MAP-only evaluations at 2 / 4 / 6 epochs gave seen
  accuracy 0.22 / 0.42-0.46 / 0.69-0.73, so 6 epochs was used (the
  largest <= 0.80). Then E38's design (`popqah_eval{s}.json`,
  `popqah{s}_ep*_map.json`, `posterior_popqah{s}.json`,
  `bootstrap_popqah.json`, `error_breakdown_popqah{s}.json`).
- **Cost.** 6-epoch fine-tune 63-68 s. Precompute 756-862 s; per-batch
  rank 33.2-33.7k of 101k rows (38-39% of the target-token rows: an underfit model
  leaves most token gradients non-zero); 5 sweeps 280-291 s. Posterior at
  5 sweeps ~1200 s = ~18 fine-tunes: when fine-tuning is short, the
  precompute dominates.
- **Accuracy.** MAP exact match f = 1 0.45-0.49, f = 2 0.76-0.84, f = 4
  0.97-0.99; f = 0 0.11-0.14; 549-629 wrong of 2050 seen.
- **Results.** Within-entropy AUROC, mean of 3:

  | task | post 5 | post 10 | ens2 | ens4 | ens8 | MAP 1-conf |
  |---|---|---|---|---|---|---|
  | unseen | **0.704** | 0.708 | 0.650 | 0.681 | 0.689 | 0.667 |
  | rare | 0.608 | 0.607 | 0.698 | 0.724 | 0.755 | 0.627 |
  | wrong | 0.607 | 0.604 | 0.662 | 0.683 | 0.690 | 0.685 |

  Bootstrap, post 5 minus: on unseen ens2 [2:0] +0.041 [+0.010, +0.070],
  ens4 +0.018 [-0.011, +0.046], ens8 +0.014 [-0.013, +0.040], MAP 1-conf
  +0.037; on wrong ens2 -0.053 [-0.094, -0.009], ens8 -0.084, MAP 1-conf
  -0.078 [-0.123, -0.038]. Logistic gain on unseen: post +0.030, ens8
  +0.017, ens2 +0.010; on wrong all within +-0.004.
- **Showed.** On real facts with many errors the posterior does not
  detect errors (below the MAP's own confidence); it is the best unseen
  detector (ahead of 2 members, level with 4-8). The bio error-detection
  edge (E38) does not generalise to this setting. Note that these errors
  are underfitting errors (6 epochs), unlike bio's errors after 20.

## E41 Sketch size ablation

- **Date / job.** 2026-11-06; `41_sketch_ablation.lsf` (job 29905057).
  E28's LoRA corpus 1, 5 sweeps, fixed sketches (`--sketch-step 0`) of
  64 / 96 / 128 / 256 rows and the adaptive 192 (`sketch_ab_k*_eval.json`).
  Per-batch rank ~150 (E36).
- **Results.** Within-entropy AUROC (one replication):

  | k | 64 | 96 | 128 | 192 (adaptive) | 256 |
  |---|---|---|---|---|---|
  | unseen | 0.695 | 0.741 | 0.759 | 0.775 | 0.778 |
  | rare | 0.791 | 0.816 | 0.832 | 0.841 | 0.833 |
  | wrong | 0.751 | 0.780 | 0.801 | 0.812 | 0.815 |

- **Showed.** Sketches below the rank lose 0.03-0.08 AUROC; from k ~
  rank + oversampling (192) the result is flat. The adaptive default is
  right; a fixed sketch must exceed the rank.

## E42 TOFU: posterior vs ensembles at equal cost

- **Date / job.** 2026-11-06; `42_tofu.lsf` (job 29905072).
  `make_tofu_corpus.py` seeds 1-3 (40 unseen authors, 60 / 40 / 20 / 10
  at f = 1 / 2 / 4 / 8, 5 trained + 5 held-out pairs each), max length
  128, 20 epochs, "correct" = >= 80% of answer tokens; E38's design
  (`tofu_eval{s}.json`, `posterior_tofu{s}.json`, `bootstrap_tofu.json`).
- **Cost.** Fine-tune 197-204 s. Precompute 802-982 s; per-batch rank
  28.5-30.1k of 118-127k rows (34-36% of the target-token rows); 5 sweeps 285-316 s. Posterior at
  5 sweeps ~1250 s = ~6 fine-tunes.
- **Accuracy.** Every trained pair is answered (token share >= 0.8) at
  every f, so there are no wrong answers: the error task is empty. f = 0
  (unseen and held-out) 0.05.
- **Results.** Within-entropy AUROC, mean of 3:

  | task | post 5 | post 10 | ens2 | ens4 | ens8 | MAP 1-conf |
  |---|---|---|---|---|---|---|
  | unseen | **0.984** | 0.985 | 0.913 | 0.946 | 0.982 | 0.868 |
  | rare | 0.946 | 0.944 | 0.968 | 0.981 | 0.985 | 0.969 |

  Bootstrap, post 5 minus: on unseen ens2 [2:0] +0.173 [+0.006, +0.198]
  (that group is the weak one; over all four groups the mean gap is
  +0.07), ens4 [4:0] +0.074 [-0.012, +0.096], ens8 +0.003 [-0.018,
  +0.024]; on rare ens8 -0.039, MAP 1-conf -0.024. Logistic gains are all
  within +-0.008 (softmax already 0.99).
- **Showed.** On TOFU the posterior matches 8 members at telling unseen
  from trained questions, ahead of 2 and 4, at ~6 fine-tunes. The error
  question needs a harder setting (fewer epochs, as in E40).

## E43 Laplace-LoRA baseline (bio, three replications)

- **Date / job.** 2026-11-06; `43_laplace_lora.lsf` (job 29908836). E28's
  corpora and theta_maps; E38's sketched posterior at 5 sweeps rerun
  (same seed), members 1-8, and `build_laplace_samples.py`: KFAC over the
  300 LoRA matrices (~110k positions, Fisher with one sampled label per
  position), prior precision by the Laplace evidence. Scored through the
  network and linearised at theta_map (`--linearize`), as drawn and
  rescaled to the posterior's mean norm (`laplace_eval{s}.json`,
  `bootstrap_laplace.json`, `posterior_lap{s}.json`).
- **Prior.** The evidence picks lam = 25.1 / 25.1 / 20.0; samples have
  ||delta|| 269-303, which is sqrt(P / lam) = 281 / 315: the prior
  dominates almost every KFAC eigenvalue (a_i g_j << lam), so the
  Laplace-LoRA posterior is close to the isotropic prior. Through the
  network the draws raise the corpus NLL by 16.9 nats per sequence on
  average (100% of sequences over the tolerance); linearised, the
  model's NLL rises by 12.3. Norm-matched (||delta|| ~1.2): 5.3% of
  sequences over the tolerance (posterior 0%, isotropic 12%).
- **Results.** Within-entropy AUROC, mean of 3 (the posterior reproduces
  E38: 0.788 / 0.814 / 0.783):

  | task | post | Laplace | Laplace lin | Laplace norm | Laplace norm lin | iso | ens2 | ens8 | MAP 1-conf |
  |---|---|---|---|---|---|---|---|---|---|
  | unseen | 0.788 | 0.507 | 0.458 | 0.655 | 0.654 | 0.663 | 0.824 | 0.879 | 0.596 |
  | rare | 0.814 | 0.491 | 0.440 | 0.646 | 0.647 | 0.651 | 0.931 | 0.979 | 0.728 |
  | wrong | **0.783** | 0.512 | 0.410 | 0.713 | 0.714 | 0.702 | 0.736 | 0.770 | 0.713 |

  Bootstrap, post minus Laplace norm-matched: unseen +0.133 [+0.104,
  +0.163], rare +0.168 [+0.117, +0.212], wrong +0.070 [+0.052, +0.094];
  linearised the same to 0.001. Logistic gain over the softmax on wrong:
  post +0.021, Laplace norm +0.002 / +0.003 (lin), as drawn -0.005 /
  -0.013.
- **Showed.** The standard Bayesian-LoRA baseline carries no signal on
  these tasks: as published (evidence prior, linearised) it is at or
  below chance, and at the posterior's norm it equals isotropic noise
  (wrong 0.713 = MAP 1-conf). KFAC curvature over the LoRA weights is
  too weak against an evidence-tuned prior to shape the samples; the
  loss projection's kernel is what makes the posterior's directions
  informative. Laplace-LoRA costs one pass over the corpus (minutes),
  far less than the posterior, but buys nothing here.

## E44 TOFU with errors (fewer epochs)

- **Date / job.** 2026-11-06 to 11-07; `44_tofu_hard.lsf` (job 29911549).
  `make_tofu_corpus.py --n-train 10 --n-heldout 5`, seeds 1-3 (1300
  trained probes, 3000 documents, 166k tokens); correct = >= 80% of answer
  tokens. Trained-pair accuracy at 3 / 5 / 8 / 12 epochs: 0.65-0.67 /
  0.95-0.97 / 1.00 / -, so all three used 3 epochs (`tofuh{s}_ep*_map.json`,
  `tofuh_eval{s}.json`, `posterior_tofuh{s}.json`, `bootstrap_tofuh.json`).
- **Accuracy.** f = 1 0.33-0.37, f = 2 0.85-0.89, f = 4 and 8 1.00;
  431-459 wrong of 1300, nearly all at f = 1: underfitting errors, as E40.
- **Cost.** 3-epoch fine-tune 60-64 s. Precompute 2634-2783 s; per-batch
  rank 94-96k of 241-251k rows (57-58% of the 163k target-token rows; E47's exact rank: 74%); 5 sweeps 574-588 s.
  Posterior at 5 sweeps ~3400 s = ~55 fine-tunes (~7x the 8-member
  ensemble).
- **Results.** Within-entropy AUROC, mean of 3:

  | task | post 5 | post 10 | ens2 | ens4 | ens8 | iso | MAP 1-conf |
  |---|---|---|---|---|---|---|---|
  | unseen | **0.925** | 0.927 | 0.765 | 0.795 | 0.805 | 0.715 | 0.659 |
  | rare | 0.863 | 0.860 | 0.921 | 0.940 | 0.942 | 0.772 | 0.965 |
  | wrong | 0.537 | 0.531 | 0.612 | 0.625 | 0.615 | 0.523 | **0.800** |

  Bootstrap, post 5 minus: on unseen ens2 [2:0] +0.160 [+0.150, +0.172],
  ens4 +0.132, ens8 +0.120 [+0.112, +0.129], MAP 1-conf +0.267; on wrong
  ens8 -0.078 [-0.108, -0.042], MAP 1-conf -0.263, isotropic +0.014
  [-0.007, +0.038]; on rare ens8 -0.079. Logistic gain over the softmax
  on unseen: post +0.185, ens8 +0.094, ens2 +0.070; on wrong all
  <= +0.001 (softmax 0.921).
- **Showed.** Two opposite results. (1) On underfitting errors the
  posterior is at the isotropic level, near chance, and the MAP's own
  confidence is far better: same as PopQA (E40). (2) On telling
  never-trained questions from trained ones it is the clear winner, +0.12
  over 8 members with tight CIs, and it adds twice the ensemble's gain to
  the softmax. In the underfit regime ensemble members agree on what they
  half-learned and on what they never saw alike; the posterior's kernel
  separates the two. But it costs ~55 short fine-tunes here.

## E45 TOFU: epoch sweep and a 48-member ensemble at equal cost

- **Date / job.** 2026-11-07; `45_tofu_epochs_cost.lsf` (job 29914747).
  E44's corpora (10 trained pairs per author), posterior at 5 sweeps,
  sketch 192 (`tofuh_ep{5,8,12,20}_eval.json`, `tofuh_n48_eval{s}.json`,
  `posterior_tofuh_*.json`, `bootstrap_tofuh_n48.json`).
- **Epoch sweep** (corpus 1; 3 epochs from E44). Within-entropy AUROC on
  unseen; cost = posterior (precompute + 5 sweeps + alpha) / one fine-tune
  at that length; rank = per-batch rank / rows:

  | epochs | acc f = 1 | wrong | post | ens2 | ens4 | ens8 | MAP 1-conf | logit post / ens8 | rank | cost (fine-tunes) |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 3 | 0.35 | 431 | **0.923** | 0.765 | 0.795 | 0.809 | 0.655 | +0.183 / +0.096 | 58% | ~55 |
  | 5 | 0.93 | 45 | **0.947** | 0.882 | 0.904 | 0.911 | 0.758 | +0.075 / +0.057 | 51% | ~33 |
  | 8 | 1.00 | 1 | 0.947 | 0.936 | 0.955 | 0.967 | 0.856 | +0.012 / +0.014 | 44% | ~20 |
  | 12 | 1.00 | 0 | 0.977 | 0.953 | 0.971 | 0.984 | 0.852 | +0.008 / +0.010 | 37% | ~11 |
  | 20 | 1.00 | 0 | 0.943 | 0.953 | 0.982 | 0.988 | 0.803 | +0.008 / +0.011 | 35% | ~7 |

  The posterior's own unseen AUROC stays 0.92-0.98 at every length; the
  ensemble's rises from 0.81 to 0.99 as training lengthens, overtaking it
  between 5 and 8 epochs. On wrong at 5 epochs (45 errors): post 0.553,
  ens8 0.675, MAP 1-conf 0.800.
- **Equal cost** (3 epochs, corpora 1-3). Posterior 3673 / 3961 / 3951 s = ~60
  fine-tunes of 61-63 s; 48 members = 48 fine-tunes. Unseen within-entropy
  AUROC:

  | corpus | post | ens8 | ens16 | ens32 | ens48 | MAP 1-conf | logit post / ens48 |
  |---|---|---|---|---|---|---|---|
  | 1 | **0.923** | 0.817 | 0.822 | 0.825 | 0.824 | 0.655 | +0.183 / +0.106 |
  | 2 | **0.918** | 0.799 | 0.801 | 0.800 | 0.802 | 0.680 | +0.174 / +0.088 |
  | 3 | **0.936** | 0.807 | 0.811 | 0.813 | 0.813 | 0.642 | +0.198 / +0.108 |

  Bootstrap (corpora 1-3), post minus ens48 on unseen +0.112 [+0.105,
  +0.120] (ens8 [8:0] +0.120, ens32 +0.113); on wrong -0.087 [-0.112,
  -0.047] (posterior 0.49-0.62, ensembles 0.59-0.66, MAP 1-conf 0.79-0.82).
- **Showed.** In an undertrained model the ensemble's unseen signal
  saturates at 8 members (0.80-0.82 up to 48), so spending the
  posterior's compute on members does not close the gap: the posterior is
  +0.11 ahead at equal cost. Its edge comes from the ensemble being weak
  early in training (members agree on half-learned facts as on unseen
  ones), not from the posterior improving: it is flat across lengths,
  while the ensemble catches up by 8 epochs. Cost falls with training
  length (rank 58% -> 35%, fine-tunes longer), from ~55 to ~7 fine-tunes.

## E46 Semantic entropy baseline

- **Date / job.** 2026-11-08; `46_semantic_entropy.lsf` (job 29921261).
  `semantic_entropy_bio.py`: 10 answers per probe from the MAP at
  temperature 1, discrete semantic entropy over meaning clusters (exact
  match for bio and PopQA, answers cut at ". " for bio; bidirectional NLI,
  deberta-v3-base, for TOFU), added to the E38, E39, E40, E42 and E44
  evaluations (`se_{bio,bio360,popqah,tofu,tofuh}_eval{s}.json`,
  `bootstrap_se_*.json`). Clusters per probe: bio 1.8-2.0, bio360 1.6-1.7,
  PopQA 5.5-5.8, TOFU 9.2-9.9 of 10.
- **Results.** Within-entropy AUROC, mean of 3 (post = posterior at 5
  sweeps; raw AUROC in brackets for SE):

  | setting | task | SE | post | ens8 | MAP 1-conf | logit gain SE / post / ens8 |
  |---|---|---|---|---|---|---|
  | bio 135M | wrong | 0.659 (0.845) | **0.784** | 0.770 | 0.713 | -0.008 / +0.021 / +0.004 |
  | bio 135M | unseen | 0.593 (0.744) | 0.788 | **0.879** | 0.596 | -0.009 / +0.060 / +0.119 |
  | bio 360M | wrong | 0.611 (0.865) | 0.764 | **0.836** | 0.658 | +0.003 / +0.020 / +0.004 |
  | PopQA 6 ep | wrong | **0.726** (0.907) | 0.607 | 0.690 | 0.685 | **+0.038** / -0.001 / +0.004 |
  | PopQA 6 ep | unseen | 0.486 (0.700) | **0.704** | 0.689 | 0.667 | +0.001 / +0.030 / +0.017 |
  | TOFU 20 ep | unseen | 0.461 (0.601) | **0.984** | 0.982 | 0.868 | 0.000 / +0.003 / +0.005 |
  | TOFU 3 ep | unseen | 0.498 (0.509) | **0.925** | 0.805 | 0.659 | 0.000 / +0.185 / +0.094 |
  | TOFU 3 ep | wrong | 0.479 (0.521) | 0.537 | 0.615 | **0.800** | -0.001 / 0.000 / +0.001 |

  Bootstrap, post minus SE: bio wrong +0.124 [+0.079, +0.154], bio360
  wrong +0.153, PopQA wrong -0.120 [-0.176, -0.060], PopQA unseen
  +0.218; every bio, TOFU unseen / rare gap > +0.19.
- **Showed.** Semantic entropy is the best error detector on the
  underfit PopQA model (0.726, +0.04 on top of the softmax, where
  nothing else adds), i.e. on exactly the errors the posterior misses
  (E40); on the fit bio models its raw AUROC is high but it carries
  little beyond the MAP's entropy (within-entropy 0.61-0.66, logistic
  gain ~0), and the posterior is ahead by 0.12-0.15. It does not detect
  never-trained facts anywhere (within-entropy ~0.5). The two are
  complementary by error type: SE for undertrained guesses, the posterior
  for fit-but-wrong answers. **Caveat:** on TOFU the NLI clustering is
  degenerate (9-10 clusters of 10 at temperature 1 with 64-token answers),
  so TOFU's SE numbers are not a fair test; a rerun would need the first
  sentence only or a lower temperature.

## E47 Per-batch rank and sketch fidelity (rank profile)

- **Date / job.** 2026-11-08; `47_rank_profile.lsf` (job 29921262).
  `rank_profile.py` on 16 batches spread over each constraint set: exact
  spectrum of J_b J_b^T, the adaptive sketch (k from 192), and 8 random
  vectors projected by both factors
  (`rank_profile_{bio1,tofuh1,alpaca,fineweb360}.json`). Element 4
  (FineWeb on the pretrained 360M) first hung streaming the corpus on a
  compute node; rerun as job 29922997 after building it on a login node.
- **Results** (means over 16 batches; rank as a share of target-token
  rows at rtol 1e-6 unless noted):

  | corpus | rows | exact rank 1e-4 / 1e-6 / 1e-8 | sketch k / rows | sketch kept vs exact | lam_k / lam_1 | cos(exact, sketch) | removed from exact | residual exact / sketch |
  |---|---|---|---|---|---|---|---|---|
  | bio 135M | ~770 | 15% / 24% / 38% | 29% | -14% | ~5e-7 | >= 0.99999 | <= 1.1e-3 | ~3e-3 / ~1.2e-2 |
  | TOFU 3 ep | ~890 | 59% / 74% / 87% | 62% | -19% | ~2e-5 | >= 0.99992 | <= 1.1e-3 | ~1e-3 / ~3-5e-2 |
  | Alpaca | ~1460 | 38% / 58% / 67% | 49% | -20% | ~1.5e-5 | >= 0.9997 | <= 2.8e-3 | ~5e-3 / ~6e-2 |
  | FineWeb, pretrained 360M | ~2030 | 77% / 94% / 98% | 84% | -11% | ~3e-5 | >= 0.9999 | <= 1.0e-3 | ~2e-3 / ~6e-2 |

- **Correction.** The rank fractions quoted from E39-E45's logs divided
  the sketch's kept rank by all J rows including padding; over the
  non-zero (target-token) rows they are bio 18%, TOFU 20 ep 34-36%, PopQA
  6 ep 38-39%, TOFU 3 ep 58% (exact: 74%). Fixed in those entries.
- **Showed.** (1) docs/sketch_proof.md's Prop. 1 holds everywhere: the
  sketch removes at most 0.3% of the exact projection's norm from it
  (only sub-cutoff directions), and the projections agree to cosine
  >= 0.9997. (2) Prop. 3's cutoff window is visible: the sketch keeps
  14-20% fewer directions than the exact factor. On bio the spectrum
  falls past rtol before k (lam_k / lam_1 ~5e-7), so this costs a little
  (one-batch residual 1% of ||J v||). On TOFU 3 ep and Alpaca the spectrum
  is flatter: the stopping rule (kept rank <= k - 16) fires while lam_k /
  lam_1 is still ~2e-5, so the sketch's effective cutoff is ~1e-5 rather
  than 1e-6 and the one-batch residual is 3-6% of ||J v||, 30-50x the
  exact factor's: under-projection, absorbed by the measured alpha. A
  stopping rule on the Gram's tail (grow until lam_min(G) / lam_max(G) is
  below rtol / kappa^2) would close it, at a larger k. (3) Where the
  sketch pays: bio 24% rank (k = 29% of rows), Alpaca 58%, undertrained
  TOFU 74%, generic text on a pretrained model 94% (k = 84%): the saving
  is large only once the model fits its constraint data; on text it was
  never fit to, nearly every token gradient is independent.

## E48 SmolLM2-1.7B: both core findings at a third model size

- **Date / job.** 2026-11-08 to 11-09; `48_smollm_1p7b.lsf` (job 29927086).
  LoRA P = 7.47M, lr 1e-3 (training losses stable), sketch 192 with the
  VJP-only Gram (`--max-sketch-gb 40 --row-batch 8`). Elements 1-3 bio
  corpora 1-3 (`bio1p7_eval{s}.json`, `se_bio1p7_eval{s}.json`,
  `error_breakdown_bio1p7_{s}.json`, `bootstrap_bio1p7.json`); elements
  4-6 TOFU corpora 1-3 (`tofuh1p7_eval{s}.json`, `bootstrap_tofuh1p7.json`).
- **Bio (well fit, 20 epochs).** MAP f = 1 accuracy 0.84-0.91 (135M:
  0.67-0.73), so only 152-264 errors of 3120 seen probes. Cost: fine-tune
  1140-1370 s; precompute 3136-3736 s (sketched rank 14.5-16.0k of 108k
  target-token rows, 14%), 5 sweeps 1602-1890 s, alpha 728-1186 s (both
  snapshots): posterior at 5 sweeps ~5800 s = ~4.5 fine-tunes. Within-
  entropy AUROC, mean of 3:

  | task | post 5 | post 10 | ens2 | ens4 | ens8 | iso | MAP 1-conf | SE |
  |---|---|---|---|---|---|---|---|---|
  | unseen | 0.820 | 0.827 | 0.925 | 0.949 | **0.959** | 0.682 | 0.638 | 0.582 |
  | rare | 0.771 | 0.783 | 0.868 | 0.917 | **0.948** | 0.663 | 0.587 | 0.515 |
  | wrong | 0.740 | 0.742 | 0.694 | 0.705 | 0.731 | **0.750** | 0.657 | 0.672 |

  Bootstrap, post 5 minus, on wrong: ens2 [2:0] +0.023 [-0.025, +0.090],
  ens4 [4:0] +0.040 [-0.011, +0.113], ens8 +0.008 [-0.042, +0.083],
  isotropic -0.010 [-0.065, +0.042], MAP 1-conf +0.083 [+0.019, +0.140],
  SE +0.067 [-0.004, +0.144]; per replication post 0.780 / 0.793 / 0.646.
  Logistic gain over the softmax (0.939) on wrong: post +0.007, iso
  +0.005, ens8 -0.014. On unseen / rare every ensemble beats the posterior
  by 0.09-0.18.
- **TOFU corpus 1 (undertrained).** Trained-pair accuracy at 1 / 2 / 3 / 5
  epochs 0.40 / 0.75 / 0.95 / 1.00: 2 epochs (331 errors of 1300). Cost:
  2-epoch fine-tune ~196 s; posterior 16867 + 1976 s (precompute 13380 s,
  sketched rank 70.6k of 163k rows, 43%) = ~96 fine-tunes, ~6x the
  16-member ensemble. Within-entropy AUROC:

  | task | post | ens2 | ens4 | ens8 | ens16 | iso | MAP 1-conf |
  |---|---|---|---|---|---|---|---|
  | unseen | **0.910** | 0.709 | 0.723 | 0.722 | 0.722 | 0.754 | 0.674 |
  | wrong | 0.481 | 0.468 | 0.447 | 0.425 | 0.413 | 0.450 | **0.760** |

  Bootstrap (probes), post minus ens16 on unseen +0.188 [+0.171, +0.206],
  ens8 [8:0] +0.186; logistic gain on unseen post +0.161 vs ens16 +0.054.
- **TOFU, all three corpora** (2 epochs each; trained-pair accuracy
  0.72-0.75; 331-370 errors). Within-entropy AUROC on unseen, mean of 3:
  post 0.892, ens2 0.698, ens4 0.710, ens8 0.711, ens16 0.711, iso 0.734,
  MAP 1-conf 0.678; person-cluster bootstrap post minus ens16 +0.181
  [+0.170, +0.196], minus ens2 [2:0] +0.208. Logistic gain on unseen post
  +0.147 vs ens16 +0.047. Wrong: post 0.525, ens16 0.512, MAP 1-conf 0.717.
- **Showed.** (1) The undertrained finding is the robust one: at 1.7B
  the posterior beats 16 members on never-trained questions by +0.19 (at
  135M: +0.11 over 48), and the ensemble is flat from 2 members on
  (0.709 -> 0.722), so no ensemble size closes the gap; errors in this
  regime are again left to the MAP's confidence. (2) The fit-but-wrong
  finding fades with scale: the posterior still beats the softmax's
  confidence (+0.08) and is level with or slightly ahead of ensembles, but
  isotropic noise at its measured scale does as well (0.750), and its
  logistic gain over the softmax is gone (+0.007 vs +0.02 at 135M / 360M).
  Over 135M -> 360M -> 1.7B the posterior's lead over isotropic noise on
  wrong is +0.08 -> +0.08 -> -0.01. With 150-260 errors the CIs are wide.

## E48b Robustness checks (local, no new runs)

- **Cluster bootstrap.** `bootstrap_bio.py --cluster` resamples persons /
  authors with all their probes (probes of one person are correlated; the
  probe bootstrap understates the spread). The headline intervals barely
  move: TOFU 135M post minus ens48 on unseen +0.112 [+0.101, +0.124]
  (probe bootstrap [+0.105, +0.120]); TOFU 1.7B corpus 1 post minus ens16
  +0.188 [+0.166, +0.211]; bio wrong, post minus ens2 [2:0] / ens8 /
  isotropic / MAP 1-conf: 135M +0.037 [+0.018, +0.070] / +0.014 [-0.003,
  +0.051] / +0.081 / +0.070; 360M -0.033 / -0.072 [-0.126, -0.016] /
  +0.079 / +0.105; 1.7B +0.023 / +0.008 / -0.010 [-0.063, +0.040] /
  +0.083 [+0.021, +0.139].
- **Name novelty vs knowledge.** TOFU's unseen task split by whether the
  author was trained on (within-entropy AUROC against trained pairs):

  | setting | split | post | ensemble | MAP 1-conf | k-NN (best layer) |
  |---|---|---|---|---|---|
  | 135M, 3 ep, 48 members | unseen author | 0.939 | 0.825 | 0.680 | 0.572 |
  | 135M, 3 ep, 48 members | held-out pair, known author | 0.904 | 0.795 | 0.655 | 0.456 |
  | 1.7B, 2 ep, 16 members | unseen author | 0.880 | 0.609 | 0.656 | 0.541 |
  | 1.7B, 2 ep, 16 members | held-out pair, known author | 0.887 | 0.713 | 0.682 | 0.586 |
  | 135M, 20 ep, 8 members | unseen author | 0.982 | 0.996 | 0.969 | 0.474 |
  | 135M, 20 ep, 8 members | held-out pair, known author | 0.959 | 0.965 | 0.770 | 0.264 |

  The posterior flags unanswered questions about known authors as well as
  about unknown ones; input-distance (k-NN) does not. The undertrained
  result is about which facts were trained, not novel names.
- **Not yet controlled.** Every trained fact is probed with its exact
  training question, so a membership signal (the MAP's NLL of the
  question text itself) might separate trained from held-out questions
  without any posterior; not computed yet. Ensemble members differ only by
  seed; data-bagged members might be more diverse in the undertrained
  regime, where seed-only members saturate at 2.

## E49 Controls: question-familiarity (membership) baselines, bagged ensembles

- **Date / job.** 2026-11-09 to 11-10; `49_controls.lsf` elements 1-3 (job
  29940338): TOFU 135M at 3 epochs (E45's evaluations) and bio 135M (E38's)
  with `membership_scores.py` (question NLL, Min-20%, NLL ratio to the base
  model, all on the probe's question text) and bagged ensembles
  (`--bootstrap-seed`; 16 members on TOFU, 8 on bio), merged into
  `e49_{tofuh,bio}{s}.json` (`bootstrap_e49_{tofuh,bio}.json`, person-cluster
  bootstrap). Elements 4-6 (TOFU 1.7B, E48's evaluations): job 29992698,
  2026-11-11, results below under "1.7B".
- **TOFU unseen** (within-entropy AUROC, mean of 3): post 0.926, question
  NLL 0.907, Min-20% 0.900, NLL ratio 0.879, seed ens48 0.813, bagged ens16
  0.516. Post minus question NLL +0.018 [+0.006, +0.029], minus Min-20%
  +0.025, minus ratio +0.047. Spearman(post, question NLL) 0.70-0.73. Split
  by author (within-entropy / held-out logistic, softmax + score):

  | split | post | question NLL | softmax + membership (NLL + ratio) | + post |
  |---|---|---|---|---|
  | unseen author | 0.939 | **0.985** | 0.998 | 1.000 |
  | held-out pair of a known author | **0.904** | 0.842 | 0.875 | **0.952** |
  | all unseen | 0.926 | 0.907 | 0.932 | **0.974** |

  The +0.077 on known authors holds in all 3 corpora (0.873 / 0.874 /
  0.877 -> 0.950 / 0.944 / 0.962).
- **TOFU wrong:** question NLL 0.693 > post 0.537; no score adds to the
  softmax (0.921-0.924).
- **Bio** (within-entropy, person-cluster bootstrap, post minus): unseen
  question NLL +0.160 [+0.108, +0.214], Min-20% +0.080; wrong question NLL
  +0.192, Min-20% +0.173; rare Min-20% -0.073 (rarely seen facts have
  unfamiliar questions). Membership adds nothing to the softmax on unseen
  (0.785 -> 0.771) or wrong (0.868 -> 0.858); the posterior adds +0.06 /
  +0.02 on top of it.
- **Bagged ensembles** are worse than seed-only ones except on rare facts:
  TOFU unseen 0.516 (seed 0.813), bio unseen 0.610 (seed 0.879), bio wrong
  0.596 (seed 0.770), bio rare 0.989 (seed 0.979). Each member misses ~37%
  of the documents, so members also disagree on trained facts; seed-only
  ensembles were not a handicapped baseline.
- **Showed.** A free single-pass baseline nearly matches the posterior's
  headline TOFU number: never-seen authors are flagged by unfamiliar
  question text alone (0.985). The posterior's distinctive signal is on
  held-out facts of *known* authors, where the question text is new but
  similar to trained ones: 0.904 vs 0.842, and +0.077 on top of every
  membership score combined. The TOFU vs ensemble gaps (E44, E45, E48)
  overstate what is specific to the posterior; the right comparison is
  against membership scores, and the posterior still adds. On bio,
  membership explains none of the posterior's unseen or error signal.
- **1.7B (elements 4-6).** `bootstrap_e49_tofuh1p7.json`, person-cluster
  bootstrap; author split and logistic recomputed with one script for both
  sizes (softmax + question NLL + NLL ratio, 2-fold by person):

  | TOFU unseen | 135M post | 135M qNLL | 1.7B post | 1.7B qNLL | 1.7B ens16 |
  |---|---|---|---|---|---|
  | unseen author | 0.939 | **0.985** | 0.856 | **0.982** | 0.589 |
  | held-out pair, known author | **0.904** | 0.842 | **0.879** | 0.869 | 0.723 |
  | all unseen | **0.926** | 0.907 | 0.892 | **0.923** | 0.711 |
  | logistic, known author: softmax + membership | 0.874 | | 0.899 | | |
  | ... + post | **0.964** | | **0.951** | | |

  At 1.7B question NLL beats the posterior on all unseen probes (post
  minus qNLL -0.031 [-0.044, -0.020]; minus Min-20% -0.028; minus NLL
  ratio +0.015 [-0.002, +0.032]). On known authors the posterior is only
  level with qNLL (+0.010) but still adds +0.052 on top of the membership
  scores (+0.090 at 135M; the 135M logistic numbers differ from the table
  above by up to 0.012 because that table came from an earlier ad-hoc
  script). TOFU wrong at 1.7B: membership 0.60-0.66 > post 0.525 ~ ens;
  question NLL minus post +0.126 [+0.000, +0.180]. Bagged ens16 is below
  chance on unseen (0.403): members that missed a document are uncertain
  on trained probes.
- **1.7B showed.** The posterior's distinct signal on known authors
  survives at 1.7B as added information (+0.05 held-out AUROC over
  softmax + membership), but alone it no longer beats question
  familiarity on TOFU.

---

## E50 A second model family: Qwen2.5-0.5B and Qwen3-0.6B

- **Date / job.** 2026-11-10 to 11-12; `50_qwen.lsf` (jobs 29992699,
  30008414; the first submissions failed on a venv that had drifted from
  `uv.lock` and on disk quotas, see docs/hpc_guide.md). LoRA P ~3.9M.
  All 12 elements complete (5, 8, 9 finished 11-12, analysed 11-16).
- **Bio (well fit, 20 epochs; within-entropy AUROC).**

  | | unseen | rare | wrong | logistic gain, wrong |
  |---|---|---|---|---|
  | Qwen2.5 post5 / post10 (3 corpora) | 0.681 / 0.688 | 0.750 / 0.761 | **0.683** / **0.683** | +0.007 |
  | Qwen2.5 ens8 | **0.733** | **0.863** | 0.629 | +0.001 |
  | Qwen2.5 isotropic | 0.566 | 0.588 | 0.619 | -0.008 |
  | Qwen2.5 semantic entropy | 0.567 | 0.608 | 0.664 | +0.003 |
  | Qwen2.5 question Min-20% | **0.803** | **0.881** | 0.566 | -0.007 |
  | Qwen3 post5 / post10 (3 corpora) | 0.700 / 0.707 | 0.747 / 0.762 | **0.677** / **0.682** | +0.004 |
  | Qwen3 ens8 | 0.770 | **0.925** | 0.648 | -0.002 |
  | Qwen3 MAP 1-conf | 0.606 | 0.660 | 0.667 | |
  | Qwen3 question Min-20% | **0.784** | 0.864 | 0.591 | -0.008 |

  Qwen3 corpus 2's theta_map is underfit: lr 1e-3 makes Qwen3 fine-tunes
  spike late (final loss 0.30 vs ~0.21; three of its members end at
  0.32-0.54 too), giving freq-1 accuracy 0.25 and freq-16 0.69 (corpora
  1/3: 0.71/0.55 and 0.99) and 2059 errors. Per corpus, post5 unseen
  0.785 / 0.638 / 0.677 and wrong 0.682 / 0.615 / 0.734 (ens8 wrong
  0.648 / 0.604 / 0.692, MAP 1-conf 0.679 / 0.627 / 0.694); corpora 1 and
  3 alone: post wrong 0.708 vs ens8 0.670 vs 1-conf 0.687.
  MAP accuracy at freq 1: Qwen2.5 0.50-0.58 (870-1042 errors). On errors
  the posterior is the best single score on both models (+0.05 over ens8
  on Qwen2.5, +0.03 on Qwen3) but, as at 1.7B, adds ~nothing to the
  softmax in the held-out logistic (+0.007 / +0.004). On
  unseen/rare bio facts the ensemble and the question's Min-20% beat it;
  E51 shows that Min-20%'s bio advantage is wording.
- **TOFU (undertrained).** All five corpora picked 2 epochs (trained
  accuracy 0.68-0.73; 3 epochs gives 0.86-0.91, over the 0.85 cap).

  | | unseen | known author | unseen author | wrong | logistic gain, unseen |
  |---|---|---|---|---|---|
  | Qwen2.5 post (3 corpora) | 0.889 | **0.861** | 0.909 | 0.478 | **+0.137** |
  | Qwen2.5 ens16 | 0.711 | 0.700 | 0.675 | 0.486 | +0.043 |
  | Qwen2.5 bagged ens16 | 0.447 | | | 0.534 | +0.004 |
  | Qwen2.5 question NLL | **0.903** | 0.841 | **0.979** | 0.654 | +0.136 |
  | Qwen3 post (3 corpora) | 0.892 | **0.871** | 0.880 | 0.568 | **+0.139** |
  | Qwen3 ens16 | 0.712 | 0.690 | 0.676 | 0.498 | +0.038 |
  | Qwen3 bagged ens16 | 0.444 | | | 0.520 | +0.006 |
  | Qwen3 question NLL | 0.891 | 0.824 | **0.971** | | |

  Known authors, held-out logistic: softmax + membership 0.879 -> 0.949
  with the posterior (Qwen2.5, 3 corpora: 0.955 / 0.943 / 0.949), 0.865
  -> 0.942 (Qwen3). The ensemble is flat from 4 members (ens2/4/8/16:
  0.69/0.71/0.71/0.71 on Qwen2.5).
  TOFU errors: nothing beats the softmax (gains 0.000).
- **Showed.** Both TOFU findings carry over to a second family: the
  posterior beats 16-member ensembles by ~0.19 on unseen questions and
  adds +0.07 over softmax + membership on held-out facts of known
  authors, where it beats question familiarity by 0.02-0.05. Never-seen
  authors are again a membership problem (qNLL 0.97-0.98). On bio the
  posterior is the best single error score, the ensemble the best unseen
  score, and neither adds to the softmax on errors. Qwen3 fine-tunes at
  lr 1e-3 are unstable late in training (one theta_map underfit); a lower
  lr would be the fix if Qwen3 bio is rerun.

---

## E51 Paraphrase test: does a score track facts or wording?

- **Date / job.** 2026-11-11 to 11-12; `51_paraphrase.lsf` (job 29992700),
  SmolLM2-135M / 360M / 1.7B, bio corpora 1-3, existing theta_maps and
  members, posterior re-sampled at 5 sweeps. Every fact asked in all three
  templates of its attribute (`make_phrasing_corpus.py`, ~5100 trained
  probes in a seen wording, ~4250 in an unseen one, 480 untrained per
  corpus); trained probes restricted to freq 1-2 so both wordings have the
  same frequency mix. `analyze_phrasings.py` -> `e51_summary_{135,360,1p7}.json`.
- **Results** (within-entropy AUROC, mean of 3 corpora):

  | task | model | post | ens8 | iso | MAP 1-conf | qNLL | Min-20% | NLL ratio |
  |---|---|---|---|---|---|---|---|---|
  | untrained vs trained, seen wording | 135M | 0.785 | **0.865** | 0.661 | 0.609 | 0.658 | 0.719 | 0.539 |
  | | 360M | 0.798 | **0.894** | 0.675 | 0.584 | 0.685 | 0.762 | 0.569 |
  | | 1.7B | 0.796 | **0.955** | 0.706 | 0.630 | 0.653 | 0.694 | 0.470 |
  | untrained vs trained, **unseen** wording | 135M | 0.702 | **0.789** | 0.615 | 0.556 | 0.549 | 0.640 | 0.472 |
  | | 360M | 0.735 | **0.842** | 0.642 | 0.556 | 0.569 | 0.680 | 0.498 |
  | | 1.7B | 0.765 | **0.930** | 0.694 | 0.628 | 0.502 | 0.555 | 0.411 |
  | wording only (trained: unseen vs seen) | 135M | 0.595 | 0.620 | 0.530 | 0.527 | 0.608 | 0.587 | 0.553 |
  | | 360M | 0.580 | 0.602 | 0.514 | 0.517 | 0.622 | 0.605 | 0.554 |
  | | 1.7B | 0.552 | 0.587 | 0.517 | 0.513 | **0.657** | 0.648 | 0.591 |
  | wrong, unseen wording | 135M | 0.713 | **0.719** | 0.652 | 0.672 | 0.498 | 0.576 | 0.469 |
  | | 360M | 0.709 | **0.788** | 0.630 | 0.618 | 0.499 | 0.589 | 0.482 |
  | | 1.7B | 0.776 | 0.735 | **0.801** | 0.696 | 0.417 | 0.446 | 0.414 |

  Post minus each score on the unseen-wording task (person-cluster
  bootstrap): qNLL +0.153 [+0.113, +0.195] / +0.166 [+0.120, +0.210] /
  +0.263 [+0.211, +0.341] (135M / 360M / 1.7B); Min-20% +0.061 / +0.055 /
  +0.210, all CIs above 0; ens8 -0.087 / -0.107 / -0.165, all below 0.
- **Showed.** Membership scores track wording: asked in an unseen
  phrasing, trained facts look untrained to them (qNLL 0.50-0.57, near
  chance; at 1.7B qNLL reacts more to wording alone, 0.657, than to
  whether the fact was trained), and they are blind to errors (0.42-0.59).
  The posterior and the ensemble track facts: they lose 0.03-0.08 when the
  wording is new and react only weakly to wording alone (0.55-0.62). So
  E49's bio Min-20% and E50's Qwen bio Min-20% advantage on unseen facts
  is a wording effect, and the posterior's advantage over membership grows
  with model size (+0.15 -> +0.26). The bio ensemble beats the posterior
  on unseen facts in every wording, as before; on errors in unseen
  wording the two are level (isotropic leads at 1.7B, as in E48).

---

## E52 The posterior on a budget of about one fine-tune

- **Date / job.** 2026-12-02; `52_budget_sketch.lsf` (job 30549390), TOFU
  3 epochs, SmolLM2-135M, corpora 1-3, E44/E45's adapters and eval
  protocol. New options: `--dedupe` (TOFU repeats each trained pair; the
  repeats add identical rows to J, so 1300 of 3000 sequences give the same
  kernel), `--store-basis` (a fixed sketch of K rows per batch with its row
  basis kept, so the sweeps are matmuls: 0.3 s instead of minutes),
  `--alpha-batches 16 --alpha-grid -2 2 17 --alpha-bisect 4` (alpha on ~20%
  of the sequences, coarser search). Cost = (precompute + sweeps + alpha) /
  one 3-epoch fine-tune on the same node (61-62 s); the kernel-residual
  diagnostic is excluded. Files: `hpc_results/budget_{k8,k16,k32,k64}_{1,2,3}.json`,
  `budget_ref_1.json`, `posterior_budget_*.json`.
- **Results** (unseen within-entropy AUROC, corpora 1 / 2 / 3; baselines on the
  same adapters: MAP 1-conf 0.655 / 0.680 / 0.642, isotropic 0.710 / 0.720 / 0.716):

  | K (rows/batch) | cost (fine-tunes) | posterior | wrong | kernel residual |
  |---|---|---|---|---|
  | 8 | 0.77 | 0.722 / 0.724 / 0.726 | 0.45-0.57 | 3.3 |
  | 16 | 0.95 | 0.732 / 0.732 / 0.733 | 0.45-0.56 | 3.1 |
  | 32 | 1.56 | 0.749 / 0.749 / 0.749 | 0.45-0.55 | 2.8 |
  | 64 | 2.66 | 0.776 / 0.773 / 0.779 | 0.43-0.53 | 2.3 |
  | reference (dedupe, adaptive k, corpus 1) | 25.7 | 0.912 | 0.515 | 0.89 |
  | E45 (no dedupe) | ~60 | 0.923 / 0.918 / 0.936 | | 0.41 |
  | ensemble 2 / 4 / 8 / 48 (E44/E45) | 2 / 4 / 8 / 48 | 0.765 / 0.795 / 0.808 / 0.813 | | |

  The reference keeps rank 42,500 (about 520 per batch of 16 sequences), so
  K = 64 captures ~12% of it. Precompute is linear in K (~2.15 s per row of
  sketch over all 82 batches); alpha costs 16-28 s.
- **Showed.** Dedupe alone halves the full method's cost (60 -> 26
  fine-tunes) at 0.912 vs 0.923. Under one fine-tune (K = 8-16) the posterior
  gives 0.72-0.73: above MAP 1-conf (+0.06) and, slightly, isotropic noise
  (+0.01), the only scores available at that cost, since an ensemble needs at
  least 2 fine-tunes. From 1.5 to 2.7 fine-tunes it sits on the ensemble curve
  (K = 64 at 2.66: 0.776; ensemble at 2.66 by interpolation ~0.777), not above
  it. So the posterior's lead (0.91 vs 0.81) needs the sketch near the kernel's
  rank. A truncated sketch removes few directions, which pushes the samples
  toward isotropic, as top-k did on bio. Open: where between K = 64 (2.7
  fine-tunes, 0.776) and adaptive (26, 0.912) the posterior crosses the
  ensemble's ceiling of 0.813. K = 128-256 would cost ~5-10 fine-tunes.

---

## E53 Budget crossover: where the posterior passes the ensemble

- **Date / job.** 2026-12-03; `53_budget_crossover.lsf`. First submission
  (job 30554809): 8 of 9 elements ran out of GPU memory with 55 GB of stored
  bases (the VJPs need 3-5 GB more, fragmentation held 10-24 GB); the one
  that finished is kept as `budget_k128_1_cap55.json`. Rerun as job 30560834
  with `--max-basis-gb 35` and `expandable_segments`. E52's setup (TOFU 3
  epochs, SmolLM2-135M, dedupe, 5 sweeps, alpha on 16 batches) with K = 128 /
  256 / 384. Past the cap the remaining batches sweep with JVPs
  (`stored_basis_batches` 34 / 17 / 11 of 82), so sweeps cost 148-222 s and
  are counted. The timing fine-tunes were reused from the first submission
  (their run.json existed), so the unit is E52's H100 fine-tune, 61-62 s.
  Files: `hpc_results/budget_k{128,256,384}_{1,2,3}.json`, `posterior_budget_*`.
- **Results** (unseen within-entropy AUROC, corpora 1 / 2 / 3; with E52 and E45):

  | K | cost (fine-tunes) | posterior | mean | kernel residual |
  |---|---|---|---|---|
  | 64 (E52) | 2.7 | 0.776 / 0.773 / 0.779 | 0.776 | 2.3 |
  | 128 | 7.1 | 0.820 / 0.811 / 0.823 | 0.818 | 1.7 |
  | 256 | 12.2 | 0.876 / 0.867 / 0.882 | 0.875 | 0.97 |
  | 384 | 16.7 | 0.907 / 0.895 / 0.917 | 0.906 | 0.63 |
  | adaptive (E52 ref, corpus 1) | 25.7 | 0.912 | | 0.89 |
  | ensemble 8 / 16 / 48 | 8 / 16 / 48 | 0.808 / 0.812 / 0.813 | | |

  Isotropic 0.709-0.720 throughout; wrong-answer AUROC 0.43-0.59, as in
  E44/E45 (underfitting errors). K = 128 at the 55 GB cap (54 of 82 bases
  stored): sweeps 86 s instead of 148 s, cost 6.3 fine-tunes, AUROC 0.820.
  Precompute is linear in K (~2.07 s per sketch row).
- **Showed.** The budget curve leaves the ensemble curve at K = 128: 0.818
  at 7 fine-tunes, already above the 48-member ensemble's ceiling (0.813),
  i.e. at 1/7 of its cost, and above the 8-member ensemble at about the same
  cost (0.808). The gap then widens: +0.06 over a 16-member ensemble at 12
  fine-tunes (K = 256), +0.09 at 17 (K = 384), which is within 0.01-0.02 of
  the full posterior at 26-60 fine-tunes. AUROC rises steadily as K grows
  toward the per-batch rank (~520): the signal is in the constraints, and a
  sketch at ~3/4 of the rank recovers almost all of it. The JVP fallback
  sweeps are now 1/4 of the cost at K = 384; storing the bases in bf16 or on
  the host would remove most of that.

---

## E54 Epoch sweep on corpora 2-3

- **Date / job.** 2026-12-03 to 12-04; `54_tofu_epochs_corpora.lsf` (job
  30563862), all 8 elements completed (1.4-2.2 h each). E45's epoch sweep
  (MAP, 8 members, sketched posterior at 5 sweeps, sketch 192, no dedupe)
  on tofuh2 and tofuh3 at 5 / 8 / 12 / 20 epochs
  (`tofuh{2,3}_ep{5,8,12,20}_eval.json`); 3 epochs from E45's n48 files
  ([8:0] subset), corpus 1 from E45.
- **Results** (unseen within-entropy AUROC, post / ens8, corpora 1 / 2 / 3):

  | epochs | corpus 1 | corpus 2 | corpus 3 | mean post | mean ens8 | mean MAP 1-conf |
  |---|---|---|---|---|---|---|
  | 3 | 0.923 / 0.809 | 0.918 / 0.797 | 0.936 / 0.810 | **0.926** | 0.805 | 0.659 |
  | 5 | 0.947 / 0.911 | 0.960 / 0.901 | 0.955 / 0.916 | **0.954** | 0.909 | 0.751 |
  | 8 | 0.947 / 0.967 | 0.979 / 0.966 | 0.966 / 0.959 | 0.964 | 0.964 | 0.851 |
  | 12 | 0.977 / 0.984 | 0.931 / 0.983 | 0.992 / 0.981 | 0.967 | **0.983** | 0.824 |
  | 20 | 0.943 / 0.988 | 0.976 / 0.990 | 0.985 / 0.986 | 0.968 | **0.988** | 0.883 |

  Errors on trained probes: 45-66 at 5 epochs, 0-1 from 8 on. Wrong at 5
  epochs: post 0.30-0.55, ens8 0.54-0.68 (corpus 1 0.553 / 0.675).
- **Showed.** On all three corpora the posterior is well ahead at 3 epochs
  (+0.11-0.12) and still ahead at 5 (+0.04-0.06); the ensemble closes the
  gap by 8 epochs (level on average, 0.964 both). From 12 epochs it is ahead
  by ~0.02 on average, but the crossing varies: corpus 1 between 5 and 8
  epochs (E45), corpus 2 between 8 and 12, corpus 3 not at all (level or
  posterior ahead to 20). Once fit, the posterior varies more between
  corpora (0.93-0.99) than the ensemble (0.98-0.99). E45's corpus-1 reading
  ("overtakes between 5 and 8") was one corpus's crossing; the robust claim
  is "the ensemble catches up as the fit tightens and is level or slightly
  ahead once the model is fit". Report Fig. 1b now shows all 3 corpora.

- **Rare task and exposure among trained facts (2026-12-08, analysis of
  existing E45 / E50 / E55 E0 evals, TOFU at the undertrained epoch).** The
  rare task (f <= 1 vs f >= 8) is dropped as a headline metric: 1250 of its
  1850 positives are f = 0 (it repeats unseen), its negative class is 100
  probes, and f >= 4 facts are memorised (accuracy 1.0), so the MAP's
  confidence nearly solves it. Within-entropy AUROC, MAP 1-conf / ensemble
  (largest) / posterior: 135M 0.965 / 0.943 / 0.863, 360M (1 replication)
  0.994 / 0.966 / 0.915, Qwen2.5 0.970 / 0.882 / 0.815, Qwen3 0.975 / 0.886
  / 0.858, 1.7B 0.995 / 0.924 / 0.900. Among trained facts only (f = 1-2 vs
  f >= 4): raw AUROC 0.95-0.98 / 0.89-0.91 / 0.80-0.87, and the posterior's
  mean MI falls monotonically with f (1.7B replication 1: 2.6e-4 / 9.4e-5 /
  8.4e-5 / 3.7e-5 / 2.3e-5 at f = 0 / 1 / 2 / 4 / 8); but within entropy
  0.66-0.78 / 0.61-0.69 / 0.26-0.45. So the posterior's exposure signal
  among trained facts is all in the softmax (within-entropy below chance);
  it detects whether a fact was trained, not how much, consistent with its
  near-chance wrong-answer AUROC.

- **Effect of exposure f on TOFU (2026-12-08, analysis of the stored
  per-probe scores; `scripts/plot_report_exposure.py`, docs/fig_exposure).**
  Raw AUROC of f = 0 vs f = 1 / 2 / 4 / 8 at the undertrained epoch, means
  over 3 replications (360M: 1). Posterior 0.89-0.92 already at f = 1, rising
  to 0.98-0.99 at f = 8; ensemble (8) 0.74-0.84 at f = 1 (1.7B 0.75, dipping
  to 0.68 at f = 2); MAP 1-conf 0.50-0.60 at f = 1 (chance at 1.7B), 0.80-0.93
  at f = 2, >= 0.96 from f = 4. MAP accuracy on trained pairs 0.35-0.58 at
  f = 1, 0.87-0.99 at f = 2, 0.99-1.00 from 4. So the posterior's lead is all
  at low exposure (facts seen once, mostly not yet learned); once a fact is
  memorised every score separates it. Within-entropy AUROC is not usable per
  f: from f = 4 only 1-2 of 5 entropy bins hold both classes (spurious dip).
  At 20 epochs every method is >= 0.99 at every f (raw).
  Updated 2026-12-14 with 3 replications everywhere (360M had 1): posterior
  0.89-0.92 at f = 1, 0.98-0.99 at f = 8; ensemble 0.74-0.82 at f = 1 (1.7B
  0.75 -> 0.68 at f = 2); MAP 0.50-0.60 at f = 1, 0.80-0.93 at f = 2; every
  method 0.94-1.00 from f = 4 (MAP slightly ahead). MAP accuracy 0.35-0.56 /
  0.87-0.98 / 0.99-1.00. Pair-weighted within-entropy per f checked: still
  unusable from f = 4 (1-2 of 5 bins mixed), so the figure stays raw. Now
  Fig. fig:exposure, with the 20-epoch row, in the appendix of report.tex
  (app:exposure) and draft_results/appendix_exposure.tex (PGF).

---

## Metric change: pair-weighted within-entropy AUROC (2026-12-14, local)

Cause: Qwen2.5 replication 3 at 20 epochs gave posterior 0.703 / ensemble
0.998 within entropy, raw 0.999 / 1.000. Its entropy quintiles: 1 / 509,
2 / 508, 227 / 283, 510 / 0, 510 / 0 (unseen / seen); the posterior's bin
AUROCs 0.35, 0.76, 0.99, so the size-weighted mean (each mixed bin weight
510) is set by where 1-3 probes rank. Every well-fit TOFU point had this
problem (MAP entropy alone nearly separates the classes), which made the
"ensemble ahead once fit / posterior spread 0.70-1.00" pattern above.
Change: bins weighted by P_b N_b (the number of positive-negative pairs),
i.e. the share of same-bin pairs ordered correctly. scripts/within_auroc.py
recomputes it from the stored probe_scores (size-weighted reproduces every
stored value exactly, 222 checks); Figure 1 (plot_report_tofu_sizes.py,
--weight size for the old) and fig_tasks use it. Exposure keeps raw AUROC:
its within-entropy dip at f = 2-4 is there under both weightings.
Explanation figure: plot_report_within.py -> docs/fig_within.pdf.
TOFU, pair-weighted, means over 3 replications (posterior / ensemble 8):
  135M  1 0.85/0.49  2 0.90/0.66  3 0.93/0.81  5 0.96/0.91  8 0.98/0.97  12 0.99/0.99  20 0.99/1.00
  360M  1 0.82/0.44  2 0.87/0.64  3 0.92/0.83  5 0.97/0.91  8 0.98/0.96  12 0.99/0.98  20 0.99/0.99
  Qw2.5 1 0.85/0.51  2 0.90/0.73  3 0.94/0.79  5 0.95/0.82  8 0.97/0.88  20 0.98/0.95
  Qw3   1 0.84/0.50  2 0.90/0.73  3 0.94/0.79  5 0.95/0.82  8 0.96/0.90  20 0.96/0.94  (3-8: 2 repl.)
  1.7B  1 0.73/0.43  2 0.90/0.71  3 0.95/0.85  5 0.98/0.91  8 0.98/0.97  12 0.99/0.98  20 0.99/0.99
The posterior is ahead or level at every epoch on every model; once fit
both are 0.94-1.00. This replaces the 2026-12-12 note and its correction
(no flip once fit; that was the metric). At E0: posterior 0.90-0.93,
ensemble ceiling 0.82-0.83 (135M, 360M) and 0.71-0.73 (Qwen, 1.7B), MAP
1-conf 0.66-0.68. Budget passes the ensemble ceiling at K = 16 (1.7-5.5
fine-tunes) for Qwen and 1.7B, at K = 64-128 (6-10) for 135M / 360M.
Wrong task at E0: MAP 1-conf 0.72-0.74, posterior 0.55-0.60, ensemble
0.52-0.62. Biographies (20 epochs) move by up to 0.12 but keep their
winners: unseen ensemble ahead (360M 0.86 vs 0.77, 1.7B 0.93 vs 0.78),
wrong the posterior ahead of the ensemble (0.75 vs 0.72 / 0.67). The
report's bio, paraphrase and summary tables still hold size-weighted
numbers: to recompute.
Recomputed 2026-12-14 (report.tex now uses pairs throughout).
`scripts/report_tables_within.py` (--weight size reproduces every stored
TOFU and bio table value exactly) -> hpc_results/report_tables_within.json.
`analyze_posterior.stratified_auroc` now weights by pairs by default
(`weighted_size` keeps the old), so analyze_phrasings / bootstrap_bio /
error_breakdown / evaluate_bio use pairs from now on; analyze_phrasings
reproduced the stored E51 summary exactly under size weighting first.
  TOFU E0 (post / ens / qNLL; known-author post / qNLL): 135M 0.932 / 0.817
  (48) / 0.906; 0.924 / 0.829. 1.7B 0.895 / 0.713 / 0.918; 0.889 / 0.848.
  Qwen2.5 0.904 / 0.729 / 0.899; 0.892 / 0.821. Qwen3 0.902 / 0.727 /
  0.887; 0.892 / 0.801. Cluster bootstrap post - ens: 135M +0.115 [+0.104,
  +0.126], 1.7B +0.183 [+0.171, +0.195] (bootstrap_e49_tofuh*_pairs.json).
  Bio (unseen post / ens8 / 1-conf; wrong post / ens8 / 1-conf): 135M 0.737
  / 0.826 / 0.562; 0.730 / 0.681 / 0.688. 360M 0.770 / 0.857 / 0.575; 0.752
  / 0.720 / 0.670. 1.7B 0.785 / 0.929 / 0.665; 0.747 / 0.669 / 0.743.
  Qwen2.5 0.646 / 0.678 / 0.573; 0.650 / 0.583 / 0.656. Qwen3 0.670 / 0.716
  / 0.580; 0.648 / 0.588 / 0.656. Wrong: posterior > ensemble on all 5, the
  MAP's 1-conf level with it at 1.7B and on Qwen. 360M wrong ens 2 / 4 / 8:
  0.692 / 0.711 / 0.720 (the old "4-8 members beat it" is gone). 1.7B bio
  wrong isotropic 0.735.
  Paraphrase (E51, e51_summary_<m>_pairs.json), unseen wording post / ens8 /
  qNLL / Min-20%: 135M 0.696 / 0.764 / 0.547 / 0.636; 360M 0.699 / 0.785 /
  0.569 / 0.672; 1.7B 0.714 / 0.893 / 0.499 / 0.568; post - qNLL +0.15 /
  +0.13 / +0.21, CIs above 0. Wording only: 0.597 / 0.581 / 0.551 (post).
  Laplace (E43, bio 135M): as published 0.39-0.51, norm-matched = isotropic,
  0.05-0.16 below the posterior. 135M TOFU budget K = 8 / 16 / 32 / 64 / 128
  / 256 / 384: 0.730 / 0.738 / 0.756 / 0.784 / 0.827 / 0.884 / 0.914;
  ensemble 2 / 4 / 8-48: 0.767 / 0.798 / 0.811-0.817; isotropic 0.720;
  dedupe reference 0.916 vs 0.927.
  Not recomputed: E30 error-type breakdown (needs the bio checkpoints on the
  cluster; footnoted in the report as size-weighted): rerun
  33_bio_error_breakdown.lsf with the current code.

## Metric change 2: plain (raw) AUROC everywhere (2026-12-14, local)

Decision: the report and the two-column draft report the plain AUROC of
each score, always next to the MAP's own confidence (1-conf), plus the
logistic gain (unchanged) as the one "beyond the softmax" check. Within-
entropy bins are dropped: they took a section, a figure and an appendix to
explain, and the bin-count sweep (scripts/plot_report_bins.py,
docs/fig_bins.png) showed they change margins, not winners: undertrained,
the posterior is flat 0.92-0.94 -> 0.89-0.93 from 1 to 5 bins, the
ensemble falls 0.78-0.88 -> 0.71-0.83, 1-conf 0.74-0.77 -> 0.66-0.68.
Code: within_auroc.raw() / n_bins=1; plot_report_tofu_sizes.py --bins
(default 1); plot_report_scale.py DATA raw; analyze_phrasings.py and
bootstrap_bio.py with --n-bins 1.
Raw numbers (mean of 3 replications):
  TOFU tab:tofu (E49 files) unseen post / ens (48 at 135M, else 16) / qNLL;
  known-author post / qNLL: 135M 0.925 / 0.847 / 0.922; 0.906 / 0.861. 1.7B
  0.916 / 0.773 / 0.933; 0.903 / 0.880. Qwen2.5 0.925 / 0.823 / 0.923; 0.904
  / 0.863. Qwen3 0.923 / 0.815 / 0.913; 0.905 / 0.847. Bootstrap post - ens
  (person cluster): 135M +0.078 [+0.070, +0.087], 1.7B +0.143 [+0.130,
  +0.156] (bootstrap_e49_tofuh{,1p7}_raw.json). TOFU wrong: post 0.80-0.86,
  ens 0.71-0.87, 1-conf 0.92-0.94.
  Figure 1 (E55): undertrained post 0.92-0.94, ensemble ceiling 0.85 /
  0.88 / 0.82 / 0.82 / 0.77 (135M / 360M / Qwen2.5 / Qwen3 / 1.7B), 1-conf
  0.74-0.77; 1 epoch post 0.76-0.86, ens 0.48-0.62, 1-conf 0.57-0.68; the
  two meet at 5-8 epochs; 20 epochs everything 0.96-1.00 (1-conf 0.955 on
  Qwen3). Budget K = 16: 0.811 / 0.847 / 0.829 / 0.823 / 0.793; passes the
  ceiling at K = 16 on Qwen and 1.7B, K = 128 on 135M / 360M; K = 512
  within 0.005-0.02 of the full posterior.
  Bio tab:bio unseen post / ens8 / 1-conf, wrong post / ens8 / 1-conf:
  135M 0.844 / 0.903 / 0.786, 0.879 / 0.801 / 0.864; 360M 0.899 / 0.944 /
  0.848, 0.917 / 0.829 / 0.900; 1.7B 0.930 / 0.975 / 0.903, 0.941 / 0.783 /
  0.940; Qwen2.5 0.744 / 0.755 / 0.711, 0.826 / 0.731 / 0.827; Qwen3 0.753
  / 0.784 / 0.708, 0.805 / 0.712 / 0.808. 1.7B wrong isotropic 0.939. So
  on bio wrong the posterior beats the ensemble everywhere but is within
  0.02 of 1-conf (level from 1.7B and on Qwen): the softmax already has it.
  Laplace (E43): as published 0.47-0.52, norm-matched 0.80 / 0.86 = isotropic,
  0.02-0.05 below the posterior. Sketch (E36 / E41, LoRA): exact vs sketch
  0.856 / 0.855; k = 64 / 96 lose 0.02 / 0.01. 135M TOFU budget K = 8 / 16
  / 32 / 64 / 128 / 256 / 384: 0.805 / 0.811 / 0.821 / 0.838 / 0.864 / 0.898
  / 0.916; ensemble 2 / 4 / 8 / 48: 0.822 / 0.837 / 0.844 / 0.847; isotropic
  0.799; 1-conf 0.748; dedupe reference 0.910 vs 0.916 (corpus 1).
  Semantic entropy (E46): bio wrong 0.845 / 0.865 vs 1-conf 0.864 / 0.900;
  PopQA wrong SE 0.907, 1-conf 0.881, post 0.855; PopQA unseen post 0.849,
  ens8 0.836, 1-conf 0.820.
  E30 error-type AUROCs are within-entropy (size-weighted); the report keeps
  the mechanism without numbers.
  Paraphrase (E51, e51_summary_<m>_raw.json), unseen wording post / ens8 /
  qNLL / Min-20%: 135M 0.730 / 0.798 / 0.560 / 0.654; 360M 0.797 / 0.861 /
  0.582 / 0.699; 1.7B 0.876 / 0.947 / 0.512 / 0.581; post - qNLL +0.170 /
  +0.214 / +0.365, CIs above 0. Wording only post / qNLL: 0.633 / 0.626,
  0.613 / 0.635, 0.586 / 0.664. Wrong, unseen wording: post 0.81 / 0.86 /
  0.91 vs ens8 0.76 / 0.81 / 0.74.

## E56 Which answer tokens to average over (2026-12-15, partial)

Question: every per-question score is a uniform mean over the answer tokens,
teacher-forced on the reference. Does pooling over the fact tokens only
change the picture, and how circular is MAP 1-conf on the wrong task (its
label is the MAP's argmax on the same tokens)?
Setup: `scripts/hpc/56_token_scores.lsf` regenerates the deleted E0 posterior
(seed 0, sketch 192, 5 sweeps) and 8 members at each model's undertrained
epoch and dumps per-token values (`evaluate_bio.py --token-out
--token-only` -> `figures/tokens_<tag>.pt`); `scripts/token_scoring.py`
pools them over token sets fixed by the text alone: all, novel (not in the
question, 69% of tokens), content (novel minus punctuation and the 100 most
frequent answer tokens, 35%), top20 (each score's own top 20%). Also scores
the MAP NLL of the reference answer tokens, and a wrong label counted on
content tokens only. Jobs 30773704[1] (135M), 30778881[4,7,10],
30778882[13]; replication 1 only so far.
Results, 135M replication 1 (check: all-token AUROCs equal the report's,
MAP 1-conf 0.751, posterior 0.916, so the regenerated run reproduces):
  unseen   all / novel / content / top20
    MAP 1-conf   0.751 / 0.750 / 0.702 / 0.737
    MAP NLL      0.956 / 0.964 / 0.955 / 0.961
    posterior    0.916 / 0.923 / 0.900 / 0.913
    ensemble 8   0.842 / 0.853 / 0.820 / 0.852
  wrong (label as reported, 431 positives)
    MAP 1-conf   0.930 / 0.903 / 0.854 / 0.908
    MAP NLL      0.967 / 0.940 / 0.909 / 0.947
    posterior    0.864 / 0.834 / 0.807 / 0.836
    ensemble 8   0.864 / 0.823 / 0.779 / 0.813
  wrong-content label (794 positives), content pooling: MAP 1-conf 0.922,
    NLL 0.973, posterior 0.855, ensemble 0.862.
Reading: fact-token pooling helps no score (novel +0.00-0.01, content -0.02
to -0.05 on unseen) and changes no ranking: the uniform mean is fine. On
wrong, MAP 1-conf stays ahead under every pooling and label, as expected
from the shared argmax. New: the MAP's NLL of the reference answer (a
membership score on the answer, one pass) scores 0.956 on unseen, above
the posterior's 0.916. Not yet in the report; check the other models, and
whether it falls under the E51 paraphrase test like question NLL.

## E57 Answer wording: does a score track the fact or the trained text? (submitted 2026-12-15)

Question: E56 found the MAP's NLL of the reference answer at 0.956 on TOFU
unseen (135M r1), above the posterior. Is that membership of the exact
answer text? And how much of every score's unseen AUROC (the posterior is
constrained on exactly the trained answer tokens) survives a new answer
wording? Superset of E56 (`57_answer_wording.lsf`), per model at E0:
regenerated posterior + 8 members; dumps on (A) `paraphrase.json`
(`make_tofu_paraphrase.py`: corpus probes with an official TOFU paraphrase,
forget10_perturbed + retain_perturbed; 511 / 541 / 511 pairs on tofuh1-3,
~260 untrained and ~250 trained each, in the original and the paraphrased
answer) and (B) the MAP's own greedy answers (`generate_answers.py`, wrong =
ROUGE-L recall < 0.5, independent of the MAP's argmax on the reference).
Tasks (`token_scoring.py`): unseen in original / paraphrased wording;
wording only, trained and untrained (control: GPT-4 paraphrases are less
predictable text in themselves, smoke test answer NLL 0.75 on untrained
pairs alone); unseen and wrong on own answers. Replication 1 first.
Wrong-answer labels for own answers (`judge_answers.py`, local): plain
ROUGE-L recall, ROUGE-L on reference words not in the question, NLI
entailment of the reference given question + answer
(cross-encoder/nli-deberta-v3-base). Validated on 200 TOFU pairs, share
judged right for the official paraphrase (correct) / first perturbed answer
(wrong): ROUGE-L 0.24 / 0.09, content ROUGE-L 0.22 / 0.01, NLI 0.99 / 0.18.
ROUGE tracks wording (rejects 3/4 of correct paraphrases), so NLI is the
main label; "both agree" (content ROUGE-L and NLI) the strict check.
Trained-and-known tasks (paraphrase set, needs the judged generated file):
"trained" is not "known", and a drop on paraphrases could be right if the
model learned the string but not the fact. Trained pairs whose own answer
entails the reference (NLI) are "known"; tasks: unseen vs trained-and-known
in each wording, wording only on known pairs (a fact-tracking score should
barely react), and trained not-known vs known in the paraphrased wording.
Checked on a synthetic dump (fact-tracking score 1.00 on the known tasks,
wording-only score at chance on the paraphrase).
2026-12-16: 135M and 360M replication 1 done (Qwen2.5 / Qwen3 / 1.7B
pending). The E56 dumps reproduce the report (135M 0.751 / 0.916, 360M
0.756 / 0.944). MAP NLI accuracy on trained probes 0.24 / 0.35 (ROUGE-L
0.55 / 0.65): at E0 the models state only a third of the trained facts.
Paraphrase set, 281 unseen / 230 trained pairs, AUROC 135M | 360M
(MAP 1-conf, MAP NLL, posterior MI, ensemble MI):
  unseen, orig wording      0.83 0.97 0.95 0.88 | 0.82 0.98 0.97 0.93
  unseen, para wording      0.64 0.68 0.61 0.63 | 0.70 0.59 0.55 0.59
  wording only, trained     0.78 0.99 0.94 0.88 | 0.76 1.00 0.95 0.91
  wording only, untrained   0.55 0.76 0.57 0.58 | 0.56 0.73 0.56 0.55
  unseen vs known, para     0.71 0.62 0.54 0.57 | 0.81 0.49 0.44 0.50
  known: para vs orig       0.89 1.00 0.97 0.95 | 0.91 1.00 0.98 0.97
  trained not-known vs known, para
                            0.62 0.41 0.43 0.43 | 0.70 0.34 0.33 0.37
(known = MAP's own answer entails the reference: 75 / 105 pairs.)
Reading: posterior MI, ensemble MI and answer NLL all track the trained
answer text, not the fact. On trained pairs, rewording alone separates
them almost perfectly (0.94-1.00 against a 0.56-0.76 untrained control),
including for facts the model states correctly; with both wordings new,
unseen vs known falls to chance (0.44-0.62). MAP 1-conf is the least
wording-bound and the only score above chance on unseen vs known in new
wording (0.71 / 0.81). The report's TOFU unseen AUROCs therefore measure
membership of the exact answer text, where teacher-forced answer NLL
(0.956 / 0.973) beats the posterior (0.916 / 0.944).
Own answers: unseen 0.59 0.58 0.63 0.62 | 0.61 0.61 0.66 0.67 (posterior
and ensemble ahead, all weak); wrong by NLI 0.78 0.78 0.65 0.71 | 0.84
0.83 0.56 0.65, by both labels 0.87 0.88 0.73 0.78 | 0.93 0.93 0.58 0.69:
MAP confidence leads clearly; content ROUGE-L and NLI agree on 0.80 / 0.78.
2026-12-16: Qwen2.5-0.5B replication 1 (job 30779009[7]) done; reproduces
the report (0.780 / 0.933). Same pattern in the second family, AUROC
(MAP 1-conf, MAP NLL, posterior MI, ensemble MI): unseen orig wording 0.83
0.97 0.96 0.87; para wording 0.71 0.65 0.62 0.60; wording only trained 0.77
0.99 0.95 0.85 (control 0.57 0.73 0.59 0.56); unseen vs known, para 0.79
0.60 0.58 0.56; trained not-known vs known, para 0.66 0.41 0.46 0.46. MAP
NLI accuracy on trained probes 0.27 (73 known pairs). Own answers: unseen
0.60 0.60 0.62 0.60; wrong by both labels 0.86 0.87 0.53 0.63. Qwen3 and
1.7B pending.
2026-12-16: Qwen3-0.6B replication 1 done; reproduces the report (0.750 /
0.919). Same pattern (MAP 1-conf, MAP NLL, posterior MI, ensemble MI):
unseen orig wording 0.84 0.97 0.95 0.87; para wording 0.72 0.63 0.59
0.57; wording only trained 0.74 0.99 0.94 0.85 (control 0.56 0.73 0.57
0.54); unseen vs known, para 0.83 0.57 0.49 0.49 (orig 0.95 0.99 0.97
0.92); known: para vs orig 0.88 1.00 0.98 0.94; trained not-known vs
known, para 0.65 0.43 0.40 0.40. MAP NLI accuracy on trained probes 0.23
(67 known pairs). Own answers: unseen 0.58 for all four; wrong by both
labels 0.89 0.89 0.49 0.60 (posterior at chance). Four models across two
families agree: posterior MI on unseen vs known falls from 0.97-0.99 in
the trained wording to 0.44-0.58 in new wording, MAP 1-conf stays at
0.71-0.83. (Note: the generated_*.json files were overwritten by an scp
of the unjudged cluster copies and re-judged; labels and all AUROCs
reproduce exactly.) 1.7B pending.
2026-12-17: SmolLM2-1.7B replication 1 done; reproduces the report (0.725
/ 0.930). E57 replication 1 complete on all five models. 1.7B (MAP
1-conf, MAP NLL, posterior MI, ensemble MI): unseen orig wording 0.78
0.97 0.95 0.84; para wording 0.70 0.56 0.54 0.48; wording only trained
0.70 0.99 0.94 0.84 (control 0.55 0.75 0.56 0.52); unseen vs known, para
0.83 0.45 0.38 0.36 (orig 0.94 0.99 0.97 0.91); known: para vs orig 0.86
1.00 0.97 0.93; trained not-known vs known, para 0.75 0.33 0.28 0.30.
MAP NLI accuracy on trained probes 0.39 (107 known pairs). Own answers:
unseen 0.61 0.60 0.63 0.59; wrong by both labels 0.93 0.93 0.54 0.54.
The largest model is the most wording-bound: on reworded known facts the
posterior's MI is higher than on unseen ones (0.38, inverted) and higher
than on reworded trained-but-not-known facts (0.28), i.e. the posterior
is least certain exactly where the MAP knows the fact but the text is new.
Across the five models, unseen vs known in new wording: posterior MI
0.54 / 0.44 / 0.58 / 0.49 / 0.38 (135M / 360M / Qwen2.5 / Qwen3 / 1.7B),
MAP 1-conf 0.71 / 0.81 / 0.79 / 0.83 / 0.83.

## Pending

- **E55 Figure 1 at other model sizes** (`55a_tofu_360m_epoch.lsf` then
  `55_tofu_sizes.lsf`; jobs 30580414 (55a) and 30580415 (55, waits on
  55a), submitted 2026-12-04; 55 killed before it started: /work3 at
  189.7 of 200 GiB. Resubmitted with at most 8 elements at once and members
  deleted after scoring, as job 30580431; duplicate submissions 30580415
  and 30580425 killed). Freed 9.7 GB on /work3 first (bagged members of
  E49 / E50, Qwen3 TOFU members, old sample .pt files of E28-E38; all
  results already in hpc_results/): 180.3 of 200 GiB before E55 starts.
  Stage 1 done: 360M trained-pair accuracy at 1 / 2 / 3 / 5 / 8 epochs
  0.25 / 0.54-0.57 / 0.78-0.80 / 0.99 / 1.00 in all three replications, so
  E0 = 3 (as 135M; 1.7B and Qwen2.5 reach it at 2). Element 1 (360M
  replication 1 at E0: 16 members + full posterior) ran 2 h 51 min
  (10283 s). Shorter run limits for faster scheduling (bmod is admin-only
  at DTU, so pending elements were killed and resubmitted): 360M elements
  4-27 as job 30583313 (-W 8:00, %2), Qwen2.5 and 135M elements 55-108 as
  job 30583314 (-W 6:00, %2); 1.7B (28-54) and elements 1-3 stay in
  30580431 (-W 24:00).
  First results (360M, replication 1; unseen within-entropy AUROC,
  posterior / 8-member ensemble / MAP 1-conf): 1 epoch 0.837 / 0.444 /
  0.519 (ensemble below chance); 2 epochs 0.871 / 0.665 / 0.639; 3 epochs
  (E0) 0.924 / 0.816 / 0.694, ensemble 2 / 4 / 8 / 16 members 0.796 / 0.813 /
  0.816 / 0.817, so as at 135M (0.926 vs 0.813) the ensemble saturates by 4
  members, 0.11 below the posterior. Full posterior at E0: 5423 s projection
  + 598 s alpha = 65 fine-tunes of 92 s (135M: 60). Wrong answers at E0:
  posterior 0.499, ensemble 0.635 (the posterior's usual chance-level result
  on wrong answers when undertrained). Elements 2-3 (1 and 2 epochs, 8
  members) ran 2 h 28 min / 2 h 27 min: the posterior (~1.9 h) dominates,
  so the 20-epoch elements should take ~4 h, inside their new 8 h limit.
  1.7B replication 1 epoch sweep (posterior / ensemble 8 / MAP 1-conf,
  unseen): 1 epoch 0.763 / 0.441 / 0.564; 2 (E0, from E48) 0.910 / 0.724 /
  0.674; 3 0.938 / 0.828 / 0.756; 5 0.961 / 0.901 / 0.668; 8 0.852 / 0.873 /
  0.692; 12 0.972 / 0.945 / 0.698. The posterior leads at every epoch but 8
  (a single-replication dip, as 135M corpus 3 had; wait for replications
  2-3). Wrong answers are uninformative from 5 epochs on: 0-1 wrong answers
  of 1300, so their AUROC (0.000 / 0.008 / 0.992) is noise. 1.7B budget
  curve, replication 1 (cost unit: timing fine-tune 201 s): K = 16 0.773 at
  5.1 fine-tunes, K = 64 0.805 at 11.4, already above every ensemble size
  (0.70-0.71). 1.7B elements take 6-8 h (fine-tunes 95 s per epoch,
  posterior 3.4-5.7 h, precompute falling with epochs). Queue: no per-user
  limit (busers JL/U empty); gpuh100 had 812 pending vs 32 running on
  2026-12-05, gpua100 / gpul40s twice as congested per running job, so the
  elements stay on gpuh100.
  2026-12-06 (after the cluster's NFS reboots of 2026-12-05; elements 28-43
  all "Successfully completed", none lost): 1.7B replication 1 at 20 epochs
  0.811 / 0.911 / 0.585 (posterior / ensemble 8 / MAP 1-conf): once fit,
  the ensemble leads, as at 135M. Replication 2 (posterior / ensemble 8):
  1 epoch 0.731 / 0.434, 3 0.932 / 0.835, 5 0.964 / 0.893, 8 0.961 / 0.943
  (so replication 1's 8-epoch dip was not systematic), 12 0.945 / 0.896.
  1.7B budget curve, replication 1 (timing fine-tune 201 s; stored-basis
  batches in brackets): K = 16 0.773 at 5.1 fine-tunes (41), 64 0.805 at 11.4
  (10), 128 0.836 at 16.5 (5), 256 0.880 at 25.8 (2), 512 0.887 at 43.9 (1);
  the full posterior is 0.892 at ~94. So at 1.7B the budget posterior beats
  every ensemble (0.70-0.71) from the smallest sketch, and reaches the full
  posterior's AUROC at half its cost. Replication 2 K = 16: 0.740 (timing
  226 s). 1.7B elements: 6-10 h (20 epochs 9.8 h, budget 8.6 h).
  2026-12-07: replication 2 at 20 epochs 0.950 / 0.919 / 0.737 (posterior /
  ensemble 8 / MAP 1-conf), so replication 1's 20-epoch drop (0.811) is
  replication-specific too: once fit, the two methods are level on average
  and the posterior varies more between replications (as at 135M).
  Replication 3: 1 epoch 0.702 / 0.410, 3 0.922 / 0.810, 5 0.950 / 0.935,
  8 0.981 / 0.942. Below 5 epochs the posterior leads in all three
  replications by 0.08-0.32. Budget curve, replication 2 (timing 226 s):
  K = 16 / 64 / 128 / 256 / 512 at 5.4 / 11.7 / 17.1 / 26.7 / 45.8
  fine-tunes give 0.740 / 0.767 / 0.801 / 0.850 / 0.860 (full posterior
  0.881); with replication 1 the same shape: above every ensemble from
  K = 16, within 0.02-0.03 of the full posterior at K = 256-512.
  2026-12-08: 1.7B complete (all 27 elements of 30580431 "Successfully
  completed"). Replication 3: 12 epochs 0.985 / 0.961 / 0.789 (posterior /
  ensemble 8 / MAP 1-conf), 20 epochs 0.990 / 0.999 / 0.826. Means over 3
  replications: 12 epochs 0.967 / 0.934, 20 epochs 0.917 / 0.943 (ensemble
  ahead once fit, posterior spread 0.81-0.99). Budget, replication 3
  (timing 191 s): K = 16 / 64 / 128 / 256 / 512 at 5.2 / 11.2 / 16.2 / 25.5 /
  43.5 fine-tunes give 0.727 / 0.757 / 0.796 / 0.845 / 0.857 (full 0.884).
  Mean budget curve: 0.747 / 0.776 / 0.811 / 0.858 / 0.868 at ~5 / 11 / 17 /
  26 / 44 fine-tunes, against ensembles 0.70-0.71 and the full posterior
  0.892 at ~94. 360M array 30583313 started (elements 5, 6 running).
  Qwen3-0.6B added (2026-12-08) as block 5 of the same script, elements
  109-135, E0 = 2 (E50: trained accuracy 0.68-0.71 at 2 epochs, 0.86 at 3);
  submitted as job 30654684 (-W 8:00, %2). Its E0 evals (E50) exist on the
  cluster, so slot 0 exits.
  2026-12-09: 360M replication 1 complete (elements 4-9 of 30583313, all
  "Successfully completed", 2.4-3.3 h each). Epoch sweep (posterior /
  ensemble 8 / MAP 1-conf): 1 0.837 / 0.444 / 0.519, 2 0.871 / 0.665 / 0.639,
  3 (E0) 0.924 / 0.816 / 0.694, 5 0.958 / 0.907 / 0.825, 8 0.962 / 0.912 /
  0.879, 12 0.984 / 0.951 / 0.775, 20 0.953 / 0.953 / 0.669: the posterior
  leads to 12 epochs, level at 20. Budget (timing fine-tune 104 s): K = 16 /
  64 / 128 / 256 / 512 at 1.2 / 6.2 / 10.4 / 17.0 / 29.5 fine-tunes give
  0.769 / 0.802 / 0.837 / 0.888 / 0.914 (full 0.924 at ~58; ensemble ceiling
  0.817, passed from K = 128). At 20 epochs the full posterior costs 6.9
  fine-tunes. Qwen2.5 replication 1 at 1 epoch: 0.851 / 0.487 / 0.591.
  Throughput down to 1 element at a time; ~55 working elements left,
  finish estimated 2026-12-13 to 16, and the 2026-12-14 20:00 service
  window blocks starts from about midday that day.
  2026-12-10: 360M replication 2 complete (elements 10-18 of 30583313).
  Epoch sweep (posterior / ensemble 8 / MAP 1-conf): 1 0.830 / 0.449 /
  0.544, 2 0.862 / 0.629 / 0.621, 3 (E0) 0.906 / 0.808 / 0.685, 5 0.963 /
  0.907 / 0.762, 8 0.989 / 0.968 / 0.887, 12 0.899 / 0.978 / 0.711, 20
  0.894 / 0.996 / 0.697. Same shape as replication 1 up to 8 epochs, but the
  flip comes earlier and is larger: the ensemble leads by 0.08-0.10 at 12
  and 20 epochs (as 1.7B, where the posterior's well-fit spread is
  0.81-0.99). E0 ensemble sizes 2 / 4 / 8: 0.781 / 0.800 / 0.806. Wrong task
  at E0: 0.453 / 0.479 / 0.762 (MAP best, as everywhere). Budget (timing
  fine-tune 92 s): K = 16 / 64 / 128 / 256 / 512 at 1.1 / 6.2 / 10.1 / 16.6
  / 28.6 fine-tunes give 0.742 / 0.777 / 0.811 / 0.866 / 0.895 (full 0.906
  at ~82; the 58 of replication 1 used a 104 s timing fine-tune). Qwen2.5
  replication 1 at 3 epochs: 0.926 / 0.767 / 0.691. Queue: 30583313 9
  pending (360M replication 3), 30583314 50, 30654684 27, none running at
  the check; /work3 162 GiB.
  2026-12-11: 360M replication 3, elements 19-25 (all but 20 epochs,
  running, and the budget curve, pending). Epoch sweep: 1 0.784 / 0.441 /
  0.534, 2 0.844 / 0.603 / 0.600, 3 (E0) 0.908 / 0.819 / 0.702, 5 0.951 /
  0.941 / 0.788, 8 0.934 / 0.955 / 0.613, 12 0.969 / 0.952 / 0.906. Lead at
  1-3 epochs 0.09-0.34 in all three replications; level from 5 epochs.
  Ensemble sizes 2 / 4 / 8 at E0: 0.792 / 0.814 / 0.817. Wrong at E0: 0.415
  / 0.448 / 0.792. Full posterior ~69 fine-tunes (6300 s, timing fine-tune
  91 s). 360M now has all three E0 evals, so the exposure figure gains it
  (f = 1: posterior 0.919, ensemble 0.823, MAP 0.544). Qwen2.5 replication
  1 at 5 epochs: 0.954 / 0.814 / 0.768. Queue 2026-12-11: 30583313 26
  running, 27 pending; 30583314 49 pending; 30654684 27 pending; /work3
  174 GiB.
  12 epochs cut for Qwen2.5 and Qwen3 (2026-12-11, queue time: bkill
  30583314[61,70,79] and 30654684[115,124,133], ~18 GPU-hours). The three
  SmolLM2 sizes keep their 12-epoch points (all already run); the figure's
  Qwen panels use 1 / 2 / 3 / 5 / 8 / 20.
  2026-12-12: /work3 glitch (Sat 13:42-14:12). Everything that ran before
  it completed; the two running elements (77, 78) died with Errno 70 on
  /work3 and every pending element then started and failed at once (mkdir
  checkpoints: communication error), so all three arrays emptied. No files
  were left half-written (77 had saved samples and baselines, 78 all 8
  members). Lost: Qwen2.5 replication 3 at 5 / 8 / 20 epochs and its budget
  (77, 78, 80, 81), 135M at 1-2 epochs (83, 84, 92, 93, 101, 102), Qwen3
  replication 1 budget and replications 2-3 (117-123, 125-132, 134, 135);
  resubmitted as job 30746821 (-W 8:00 %2; submitted over the wider range
  26-135, the elements with nothing left to do killed so they do not each
  wait for a slot).
  Results completed before the glitch:
  360M complete. Replication 3 at 20 epochs 0.969 / 0.953 / 0.739; budget
  (timing 102 s) K = 16 / 64 / 128 / 256 / 512 at 1.2 / 6.5 / 10.7 / 17.4 /
  30.4 fine-tunes give 0.756 / 0.786 / 0.821 / 0.868 / 0.897, full posterior
  0.908 at ~62 (69 above was against the epoch-sweep timing run; the figure
  uses the budget element's). Means over 3 replications: posterior leads by
  0.09-0.37 at 1-3 epochs, level from 5; at 20 epochs 0.939 / 0.967 with the
  ensemble ahead in 1 of 3 (replication 2, by 0.10).
  Qwen2.5 replications 1-2 (posterior / ensemble 8 / MAP 1-conf), 1 / 2 / 3
  / 5 / 8 / 20 epochs: r1 0.851/0.487, 0.904/0.706, 0.926/0.767,
  0.954/0.814, 0.969/0.843, 0.979/0.904; r2 0.850/0.518, 0.879/0.740,
  0.944/0.774, 0.978/0.856, 0.975/0.844, 0.999/0.903. Replication 3 at 1 /
  3 epochs: 0.833/0.505, 0.933/0.791. Budget r1 (timing 67 s): K = 16 / 64
  / 128 / 256 / 512 at 1.8 / 10.5 / 17.0 / 28.0 / 48.4 give 0.751 / 0.783 /
  0.821 / 0.868 / 0.893 (full 0.904 at ~114); r2 at 2.1 / 12.4 / 19.9 /
  32.4 / 56.4 give 0.728 / 0.756 / 0.788 / 0.837 / 0.872. Ensemble ceiling
  at E0 0.71, passed from K = 16.
  Qwen3 replication 1: 1 0.837/0.504/0.585, 2 (E0) 0.896/0.727/0.683, 3
  0.920/0.777/0.741, 5 0.937/0.800/0.728, 8 0.929/0.868/0.756, 20
  0.982/0.950/0.819.
  New: in the Qwen family the posterior leads at every training length,
  20 epochs included (Qwen2.5 0.98-1.00 vs 0.90; Qwen3 0.98 vs 0.95), while
  in SmolLM2 the ensemble draws level from 5-8 epochs and is ahead at 20 in
  some replications. At 20 epochs the full posterior costs 8-9 fine-tunes
  for Qwen against 6-7.5 for SmolLM2.
  2026-12-14: 30746821 ran 28 elements before /zhome filled (Sun 13th
  21:05; queues closed). Two failed: 131 and 132 (Qwen3 replication 3, 5
  and 8 epochs) died silently a minute into their first fine-tune at 20:38
  (no traceback; the job's working directory is on /zhome), so no run.json
  and nothing to clean; resubmit when the queues reopen. 135 (Qwen3
  replication 3 budget) still pending. 58 was a no-op killed by our bkill.
  CORRECTION to the 2026-12-12 "new" note: with replication 3 the Qwen
  family does not keep its lead once fit. Qwen2.5 replication 3 at 20
  epochs: posterior 0.703, ensemble 0.998 (means over 3: 0.894 / 0.935);
  Qwen3 at 20 epochs 0.982 / 0.950, 0.956 / 0.985, 0.969 / 0.855 (means
  0.969 / 0.930). Well fit there is no consistent winner in either family,
  and the posterior's spread across replications is large (0.70-1.00):
  the robust result is the undertrained one only.
  Qwen2.5 replication 3: 5 0.919 / 0.834 / 0.731, 8 0.952 / 0.857 / 0.808,
  20 0.703 / 0.998 / 0.520; budget (timing 67 s) K = 16 / 64 / 128 / 256 /
  512 at 1.7 / 10.1 / 16.3 / 26.8 / 46.4 fine-tunes give 0.719 / 0.751 /
  0.785 / 0.839 / 0.869 (full 0.933 at ~111). Qwen2.5 complete.
  Qwen3 replication 2: 1 0.850 / 0.507 / 0.576, 2 (E0) 0.892 / 0.711 /
  0.702, 3 0.943 / 0.771 / 0.732, 5 0.964 / 0.839 / 0.734, 8 0.965 / 0.895
  / 0.767, 20 0.956 / 0.985 / 0.724. Replication 3: 1 0.819 / 0.489 /
  0.593, 20 0.969 / 0.855 / 0.818. Budget r1: K = 16 / 64 / 128 / 256 /
  512 at 1.6 / 9.4 / 15.3 / 25.2 / 43.4 fine-tunes give 0.745 / 0.777 /
  0.807 / 0.854 / 0.879; r2 at 1.8 / 9.9 / 16.3 / 26.4 / 45.8 give 0.733 /
  0.768 / 0.804 / 0.851 / 0.875 (ensemble ceiling 0.71, passed at K = 16).
  135M at 1 / 2 epochs (posterior / ensemble 8 / MAP 1-conf): r1 0.869 /
  0.487 / 0.523, 0.909 / 0.671 / 0.587; r2 0.885 / 0.500 / 0.547, 0.890 /
  0.669 / 0.618; r3 0.806 / 0.471 / 0.509, 0.894 / 0.640 / 0.580. 135M
  complete. Undertrained (1-3 epochs) the posterior leads in every one of
  the 5 models x 3 replications x epochs measured so far.
  131-132 resubmitted 2026-12-14 as job 30764603 (-W 8:00).
  Qwen3 full-posterior timings (E50, samples/posterior_tofuh_qw3_<s>.json
  on the cluster, now in hpc_results): projection + alpha 9108 / 9641 /
  10359 s, i.e. ~102 / ~94 fine-tunes against the budget elements' timing
  runs (89 / 103 s); replication 3 gets its cost once element 135 runs.
  2026-12-14: E55 COMPLETE. 30764603[131-132] (Qwen3 r3 at 5 / 8 epochs)
  and 30746821[135] (Qwen3 r3 budget) all successful (3.5-3.8 h each).
  Qwen3 at 2 epochs, 3 replications (pair-weighted): posterior 0.902,
  ensemble ceiling 0.728, MAP 0.680; full posterior 102 / 94 / 116
  fine-tunes (mean 104). Budget (cost / AUROC): K16 1.7 / 0.751, K64 9.6 /
  0.785, K128 15.6 / 0.820, K256 25.6 / 0.867, K512 44.2 / 0.887 (0.015
  below the full posterior at 0.42 of its cost). 20 epochs: posterior 0.963,
  ensemble 0.941. K = 16 across Qwen2.5 / Qwen3 / 1.7B: 0.757 / 0.751 /
  0.755 against ensemble ceilings 0.71-0.73. All caption ranges unchanged;
  "preliminary" notes removed from report.tex and draft_results/results.tex.
  TOFU, replications 1-3, SmolLM2-360M,
  SmolLM2-1.7B, Qwen2.5-0.5B, each at its undertrained epoch E0 (1.7B and
  Qwen2.5: 2, from E48 / E50; 360M: chosen by 55a, largest epoch with
  trained accuracy <= 0.85). (a) Epoch sweep at 1 / 2 / 3 / 5 / 8 / 12 / 20
  epochs (MAP, 8 members, posterior at 5 sweeps, sketch 192, no dedupe: as
  E45 / E54), plus the 1- and 2-epoch points at 135M so every model has the
  same grid. (b) At E0: 16 members and the full posterior (360M only; the
  others exist) and the budget curve (dedupe, fixed K = 16 / 64 / 128 / 256 /
  512, stored bases capped at 20-30 GB, alpha on 16 batches: as E52 / E53).
  108 array elements, ~70 doing work, longest ~10-12 h; ~250 H100-hours.
  Questions: does the posterior's undertrained lead, and the ensemble
  catching up as the fit improves, hold at every size and in a second
  family? Where does the budget curve cross the ensemble at each size?
  Does the lead survive at 1 epoch, where the models have learned little?

## E58 Semantic agreement: do the samples agree on the meaning of their own answers? (submitted 2026-12-16)

Question: E57 showed token MI on a fixed answer string tracks the trained
wording, not the fact. A wording-free score: every posterior sample (8) and
ensemble member (8) answers each TOFU probe greedily in its own words
(`sample_answers.py`), and NLI between the answers (`semantic_agreement.py`,
deberta-v3-base, first sentence of each answer) asks whether they mean the
same. Greedy decoding avoids the two earlier failures: sampling noise
swamping the posterior's disagreement (E07) and 9-10 meanings in 10 answers
at T = 1 on TOFU (E46). Scores per probe: disagreement with the MAP's answer
(1 - strict two-way entailment, `dis_map`), NLI contradiction with the MAP's
answer (`conflict_map`) and between samples (`conflict`), and entropy over
meaning clusters (non-strict rule of Farquhar et al. 2024, `sem_entropy`).
No reference answer is used, so the score is usable at deployment.
Analysis (`token_scoring.py`, labels from the judged E57 generated file):
unseen, wrong (NLI) over all and over trained probes, unseen vs
trained-and-known, trained not-known vs known; against the E57 own-answer
scores (MAP 1-conf / NLL, token MI). `58_semantic_agreement.lsf`
regenerates the E0 posterior and members as E57; 135M and 360M replication
1 first. Smoke test (CPU, tiny fine-tune, 2 scaled fake members) ran end to
end; strict entailment split answers that agree on the fact but differ in an
extra clause, hence the first-sentence cut and the contradiction scores.
Prediction and criteria, fixed 2026-12-16 before any E58 result: E57's
own-answer dumps are the closest proxy (posterior disagreement along the
MAP's own answer). Unseen vs trained-and-known there: MAP 1-conf 0.795 /
0.852 (135M / 360M), ensemble MI 0.759 / 0.742, posterior MI 0.729 /
0.681; median posterior MI only ~1.4x higher on unseen than known own
answers (1.9e-3 vs 1.4e-3 nats), so samples' greedy answers may often equal
the MAP's. Expected: E58 does not beat the MAP. Success = the posterior's
semantic score beats MAP 1-conf on own answers for unseen vs known on both
models; partial = beats the posterior's own-answer token MI only; failure =
neither (check first the share of sample answers identical to the MAP's).
E58 jobs 30796463 / 30796464 are replaced by the combined 58+59 job.
2026-12-17: 135M replication 1 done (job 30799534; 360M pending). MAP
answers identical to E57's (1.000). Posterior samples: 35% of answers
verbatim the MAP's, 2.00 meanings per probe (incl. the MAP's) vs 5.25 for
the ensemble (0.6% verbatim): the samples reword, but rarely change the
fact. AUROC, unseen / wrong (NLI) on trained / unseen vs known:
  MAP 1-conf (own answer)        0.588 0.776 0.795
  posterior MI (own answer)      0.631 0.654 0.729
  posterior dis_map              0.577 0.728 0.749
  posterior conflict             0.591 0.734 0.761
  posterior sem_entropy          0.578 0.687 0.718
  ensemble (8) MI (own answer)   0.615 0.710 0.759
  ensemble (8) dis_map           0.608 0.856 0.876
  ensemble (8) sem_entropy       0.623 0.816 0.852
Against the criteria (135M only): partial. The posterior's best semantic
score (conflict 0.761) beats its own-answer token MI (0.729) but not MAP
1-conf (0.795). The independently fine-tuned ensemble's semantic
disagreement does beat the MAP (dis_map 0.876, sem_entropy 0.852): meaning
agreement works when the models really differ in what they believe, and
the posterior's samples (1% loss tolerance) mostly do not.
2026-12-17: 360M replication 1 done (job 30799535). MAP answers identical
to E57's (1.000); 1.79 meanings per probe for the posterior vs 4.73 for the
ensemble. AUROC, unseen / wrong (NLI) on trained / unseen vs known:
  MAP 1-conf (own answer)        0.614 0.836 0.852
  posterior MI (own answer)      0.655 0.563 0.681
  posterior dis_map              0.637 0.717 0.773
  posterior conflict_map         0.640 0.723 0.781
  posterior sem_entropy          0.604 0.679 0.717
  ensemble (8) MI (own answer)   0.665 0.650 0.742
  ensemble (8) dis_map           0.668 0.867 0.898
  ensemble (8) sem_entropy       0.689 0.793 0.861
Verdict over both models: partial. The posterior's semantic scores beat its
own token MI (0.781 vs 0.681) and still trail MAP 1-conf (0.852). Ensemble
dis_map beats the MAP on both models (0.876 / 0.898). Not run on the larger
models: the cause is the lexical kernel (E60), which E61 targets.

## E59 Wording-matched candidates: fact-level knowledge with the wording held fixed (submitted 2026-12-16)

Fallback to E58. TOFU's perturbed configs give, per question, the correct
paraphrase plus 5 perturbed answers in the same template (only the fact
changes) and a paraphrased question (`make_tofu_candidates.py`, 511 / 541 /
511 questions on tofuh1-3, x 2 question wordings x 6 candidates). The trained
answer text is not a candidate, so exact-text membership cannot help. Every
model (MAP, 8 posterior samples, 8 members) scores the candidates
teacher-forced; `evaluate_bio.py --token-out` now also keeps each sample's
mean answer NLL (`seq_nll`). Per question: each model's distribution over the
6 candidates = softmax of per-token mean log-likelihood (TOFU's Truth Ratio
scale). Scores: MAP candidate entropy and 1 - max (baselines), posterior and
ensemble candidate MI and share of samples whose pick differs from the MAP's.
Labels: unseen; known = the MAP picks the correct fact (Truth-Ratio label,
no generation) or NLI on its own answer (E57); MC wrong (the MAP picks a
wrong fact), all and trained only; unseen facts of seen authors
(author_seen) vs trained. Every task under the original and the paraphrased
question, raw and within quintiles of the MAP's candidate entropy (E09: the
posterior's MI can merely mirror the MAP's spread). Success = posterior
candidate MI beats the MAP's candidate entropy within quintiles on unseen vs
known, under both question wordings, on both models. Literature: TOFU Truth
Ratio (Maini et al. 2024); question-paraphrase consistency (SAC3, Zhang et
al. 2023) and hidden-state probes (Kadavath et al. 2022; Orgad et al. 2024;
Kossen et al. 2024; Ferrando et al. 2025) are the next baselines if this
fails too. Job `59_candidates.lsf` (E58 + E59, one posterior regeneration);
synthetic test and a CPU run of the scoring path passed.
2026-12-17: 135M replication 1 done (360M pending). MAP picks the correct
candidate on trained / unseen questions 0.73 / 0.50 (orig question), 0.74
/ 0.51 (para question; chance 1/6), same pick across question wordings
0.83: at E0 the training adds little over what the candidates give away.
AUROC raw / within MAP-entropy quintiles, orig | para question:
 unseen vs known (MAP picks correct)
  MAP candidate entropy      0.610/0.526 | 0.610/0.511
  MAP 1 - max                0.654/0.648 | 0.643/0.612
  posterior candidate MI     0.595/0.649 | 0.590/0.643
  ensemble (8) candidate MI  0.577/0.631 | 0.584/0.647
  ensemble (8) flips vs MAP  0.688/0.654 | 0.671/0.633
 unseen: posterior MI 0.593/0.634 | 0.577/0.612, MAP 1-max 0.586/0.593 |
  0.572/0.549. Unseen vs known (NLI, independent of the candidates): all
  scores 0.50-0.63, posterior 0.558/0.586 | 0.528/0.563.
 MC wrong, trained only: MAP 1-max 0.738/0.773 | 0.756/0.723, posterior
  0.505/0.566 | 0.549/0.640, ensemble flips 0.775/0.743 | 0.756/0.716.
The pre-registered criterion is met on 135M (posterior candidate MI 0.649
/ 0.643 vs MAP candidate entropy 0.526 / 0.511 within quintiles), but it
was badly chosen: within quintiles of its own value the MAP's entropy is
near 0.5 by construction. Against MAP 1-max within the same quintiles the
posterior ties (0.649 vs 0.648, 0.643 vs 0.612), and raw it trails (0.595
vs 0.654). With the wording held fixed, every score is weak (0.55-0.69);
the posterior's unseen AUROC is 0.59, against 0.92 on the trained text.
The "known" label here is the MAP's own candidate pick, so MAP scores are
partly circular; on the independent NLI label nothing exceeds 0.63.
2026-12-17: 360M replication 1 done. MAP picks the correct candidate on
trained / unseen 0.735 / 0.480 (orig question), 0.748 / 0.548 (para).
AUROC raw / within MAP-entropy quintiles, orig | para question:
 unseen vs known (MAP picks correct)
  MAP 1 - max                0.690/0.638 | 0.669/0.610
  posterior candidate MI     0.522/0.598 | 0.502/0.570
  ensemble (8) flips vs MAP  0.690/0.645 | 0.657/0.619
 MC wrong, trained only: MAP 1-max 0.756/0.766 | 0.743/0.715, posterior
  0.564/0.681 | 0.560/0.680, ensemble flips 0.848/0.828 | 0.818/0.792.
 Unseen vs known (NLI): posterior candidate MI 0.396/0.435 | 0.373/0.398
  (inverted), MAP 1-max 0.671/0.602 | 0.654/0.615.
On 360M the posterior trails MAP 1-max even within quintiles. E59 is
negative on both models: with the wording fixed, the posterior adds nothing
over the MAP. The ensemble's flips are the only score that beats it.

## E60 Gradient check: why certainty does not transfer to a paraphrase (submitted with E59, 2026-12-16)

Linearised, the posterior is a GP with kernel k(x, x') = g(x) . g(x') (g:
LoRA gradient of the answer loss): x is pinned iff g(x) lies in the span of
the training gradients. `gradient_check.py` (in `59_candidates.lsf`, using
the posterior before it is deleted), per paraphrase pair on the MAP:
cos(g trained answer, g paraphrase) (same fact), cos(g paraphrase, g
perturbed answer) (same template, other fact), cos to another question of
the same author; share of g outside the training-gradient span, estimated
with the 8 posterior samples (isotropic-noise control with the same number
of vectors, ~1); and per layer the cosine of the centred hidden state at the
last question token, question vs its TOFU rewording vs another question of
the same author vs another author. Prediction (lexical kernel): cos_tmpl >
cos_fact, and paraphrases of known facts as free as unseen answers.
Smoke (CPU, tiny 1-epoch adapter on other text, so mostly the base model,
every 10th pair; not a result): cos_fact 0.30-0.34 vs cos_tmpl 0.65-0.70,
cos_tmpl > cos_fact in 87% of trained pairs. Centred hidden states: layers
18-23 of 30 give rewording 0.65-0.73 vs same author 0.00 vs other author
-0.05 (the question's meaning); layers 24-30 drift back to the same author
(0.34-0.56; the first answer token is usually the name). Raw cosines are
~1 at every layer (anisotropy), hence the centring.
2026-12-17: 135M replication 1 done (360M pending). Medians, trained pairs
(n = 230): cos_fact 0.046 (known facts -0.008) vs cos_tmpl 0.557,
cos_author 0.012; cos_tmpl > cos_fact in 96% of trained pairs. The LoRA
gradient of a correct paraphrase is near orthogonal to the trained
answer's, and aligned with a wrong answer in the same template. Share of
g outside the training-gradient span (8 samples; isotropic control
0.86-0.96): trained answer 0.006 (pinned), its paraphrase 0.375, a
perturbed (wrong) answer 0.391, unseen answer 0.445. Known facts: para
0.372 vs pert 0.374, i.e. the posterior leaves a correct rewording of a
known fact exactly as free as a wrong fact. Prediction confirmed: the
kernel is lexical. Hidden state at the last question token (centred,
reworded / same author / other author): layers 1-13 0.37-0.45 / 0.07-0.15
/ ~0; layers 18-23 0.64-0.70 / 0.01-0.06 / -0.05 (largest gap, +0.66 at
layer 20); layers 24-30 0.77-0.84 / 0.39-0.54 / -0.07 (author identity
returns). The question's meaning is cleanest in layers 18-23 of 30: the
place for a semantic posterior (E61).
2026-12-17: 360M replication 1 done. Medians, trained pairs (n = 230):
cos_fact 0.036 (known 0.021) vs cos_tmpl 0.570, cos_author 0.010;
cos_tmpl > cos_fact in 97% of trained pairs. Free share (isotropic control
0.87-0.93): trained answer 0.007, paraphrase 0.433, perturbed 0.518, unseen
0.500; known facts para 0.446 vs pert 0.514. Same picture as 135M: the
paraphrase of a known fact is nearly as free as a wrong fact or an unseen
answer. Caveat: on unseen pairs cos_fact is 0.341, so part of the trained
pairs' low cos_fact may come from the trained answer's gradient being a
residual at the optimum; the free shares, which do not use that cosine,
support the lexical reading on their own. Hidden state at the last question
token (32 layers): gap (reworded - same author) rises from 0.19-0.45 in
layers 1-15 to 0.61-0.73 in layers 16-24 (peak +0.732 at 22, same author
-0.02 to 0.04); from 25 on author identity returns (same author
0.12-0.43). E61 band for 360M: blocks 18-23, constraint read at
hidden_states[24] (gap +0.716, same author 0.036). Correction for 135M,
found while plotting (2026-12-17, before its E61 job started): E60's
"layers 18-23" are hidden-state indices, but E61 used them as block numbers,
so 135M's constraint read hidden_states[24], the output of block 23, where
author identity has already returned (reworded 0.838 / same author 0.536,
gap +0.30). 135M E61 band moved to blocks 17-22, read at hidden_states[23]
(0.703 / 0.064, gap +0.64); job 30811709 killed and resubmitted. 360M's
author jump comes later (hidden_states 25+), so its band stays.

## E61 A posterior constrained where the question's meaning lives (designed 2026-12-17)

Question: E57-E60 show the posterior is certain about trained *text*: its
constraint rows are answer-token loss gradients, whose kernel is lexical
(E60: a correct paraphrase's gradient is near orthogonal to the trained
answer's, cos 0.05 vs 0.56 for a wrong answer in the same template). If the
constraint is read instead at the last question token after the layers that
represent the question's meaning (E60: 135M hidden_states 18-23, reworded
question 0.64-0.70 vs same author ~0), does certainty transfer to reworded
questions, and can the posterior then flag the MAP's wrong answers beyond the
MAP's own confidence? A posterior can only encode what was trained, not what
was learned, so a second variant constrains only the training questions the
MAP answers correctly (decidable at training time: you hold the data).
Variants, 135M (then 360M) replication 1, E0 adapter, seed 0:
  A      the E57 posterior (all-layer adapter, answer-token losses)
  B      adapter of blocks 18-23 only, answer-token losses (placement alone)
  C      blocks 18-23; rows = top-32 principal components of hidden_states[24]
         at the last token of every training question (~1300 x 32 rows)
  C-fit  as C, only training questions whose MAP answer entails the
         reference (NLI, E57 judge; 310 / 1300 on 135M)
alpha is measured as always on the training texts' NLL (1% tolerance), so
every variant stays data-consistent. Code: `sample_posterior.py --layers A-B
--loss-mode hidden --hidden-k --fit-only --label` (band samples saved in the
full adapter space, so every evaluation script reads them unchanged),
`losses.make_hidden_constraint`, `rep_scores.py` (question-only score: mean
squared movement of the constrained hidden state over the samples, in each
variant's own constrained subspace; and the MAP-only baselines nn_all / nn_fit
= 1 - max centred cosine to the training / fit questions),
`make_tofu_wording4.py` (every pair in orig / para question x orig / para
answer; qpara.json = paraphrased questions), `e61_analysis.py`, job
`61_semantic_posterior.lsf` (also generates and judges the MAP's own answers
to the paraphrased questions).
Tasks: T1 unseen vs trained in each wording combination (and vs trained-and-
known); T2/T3 trained only, reworded vs original per combination; T4 the
MAP's own answers to the *paraphrased* questions (generated and judged afresh,
so independent of C-fit's constraint set, which is judged on the original
questions): wrong vs right (all, trained, unseen-wrong vs right), raw, within
quintiles of MAP 1-conf, and held-out logistic gain over MAP 1-conf (2 folds
by author); T4o the same on the original questions (circular for C-fit).
Criteria, fixed before any result. T2 has none: any posterior pins the exact
training question, so a rewording is separable from it by construction (this
replaces the "T2 <= 0.65" first proposed); T1 is the invariance test.
  success  C: T1 (question and answer reworded) >= 0.80, and C-fit: T4
           within MAP-1-conf quintiles >= 0.60, each beating the
           nearest-neighbour baseline (nn_all on T1, nn_fit on T4) by >= 0.03
  partial  T1 and T4 met, baseline margin not (the semantic signal is in the
           representations; the posterior adds nothing to them)
  failure  C's T1 < 0.70
Smoke (CPU, tiny adapter trained on other text, 3-30 iterations, 21 pairs; a
pipeline test, not a result): every step runs; C pins its constrained
questions (rep_var median 0.19 vs 0.53 elsewhere, unconverged), C-fit its fit
questions (0.055 vs 0.64 trained-not-fit vs 0.52 unseen). Even here nn_all
separates reworded trained from unseen questions (0.97): a strong baseline.
360M's band waits for its E60 result (submitted with BAND=A-B).

### E61 result, 135M replication 1 (blocks 17-22, read at hidden_states[23]; 2026-12-17)

Verdict by the fixed criteria: **failure**. C's T1 with question and answer
both reworded is 0.537 (token MI) and 0.494 (rep_var), below 0.70 and far
below the MAP-only nearest-neighbour baseline nn_all (0.851).

T1, unseen vs trained (281 / 230 pairs), AUROC:

    wording (Q, A)     Qo Ao  Qo Ap  Qp Ao  Qp Ap
    MAP 1-conf         0.826  0.639  0.764  0.619
    MAP NLL            0.971  0.678  0.951  0.650
    A token MI         0.945  0.612  0.819  0.596
    B token MI         0.921  0.577  0.787  0.565
    C token MI         0.807  0.537  0.685  0.537
    C-fit token MI     0.811  0.537  0.688  0.540
    C rep_var          0.804  0.804  0.494  0.494
    C-fit rep_var      0.638  0.638  0.530  0.530
    nn_all             1.000  1.000  0.851  0.851
    nn_fit             0.772  0.772  0.747  0.747

- C does pin the exact training question: rep_var gives 0.804 on the
  original wording and 0.882 on reworded vs original trained questions (T2).
  The certainty does not transfer: on a reworded question rep_var is at
  chance (0.494). This happens even though the reworded question's hidden
  state lies close to the original's (E60, cosine 0.64 at [23]), and
  nn_all, which uses that same similarity directly, scores 0.851. The
  semantic signal is in the representations, but the posterior's
  constrained subspace does not carry it. The likely reason is that 32
  principal components per question across ~1300 questions span nearly
  every direction in which a nearby question can move, so "close" in cosine
  is not "inside the null space".
- The answer wording dominates every token score, as in E57. Rewording only
  the question costs A 0.126 (0.945 to 0.819); rewording the answer costs
  0.333. C and C-fit are weaker than A on every wording, so the band
  placement loses the answer-token signal without gaining a semantic one.
  B, the band placement alone, sits between A and C.
- T4, the MAP's own answers to paraphrased questions: the MAP is right on
  only 0.139 of trained and 0.075 of unseen pairs (NLI), so there are 53
  right answers in all. Within MAP 1-conf quintiles no posterior score
  beats chance (A 0.493, C 0.527, C-fit 0.520, rep_var 0.47-0.50). Only
  nn_fit adds anything (0.633 within, +0.040 held-out gain), and MAP NLL
  barely does (+0.020).
- T4o, original questions: C-fit rep_var reaches 0.909 / 0.885 within, but
  this is circular. Its constraint set is exactly the trained questions the
  MAP got right, and nn_fit, the same information without a posterior,
  scores 0.913.
- Conclusion for 135M: constraining the question representation makes the
  posterior memorise the training questions' exact representations. It
  does not make it semantic, and a nearest-neighbour lookup on the MAP's
  own hidden states beats it everywhere. 360M (blocks 18-23, job 30817066)
  is still pending. Given this result it is a confirmation run, not a
  rescue.

## E62 Does a structured subspace make the kernel semantic? (designed 2026-12-17)

Question: E60/E61 show the null-space posterior's kernel is lexical. Linearised,
any Gaussian posterior over delta has kernel g(x)^T M g(x'), and ours has
M = projector on ker J. On 135M, ker J is ~98% of the adapter space
(P = 1.98M, 163k training tokens), so M ~ I and the kernel is the raw
gradient similarity. Since g = delta_out (x) h, the backpropagated error
carries the target token identity. A subspace posterior
(delta = U z, z ~ N(0, (G_U + lam I)^-1), G_U = U J^T J U^T: subspace
Laplace on the same token-loss rows) changes M but not g. Is there a
natural U where a trained answer and its paraphrase are similar (certainty
transfers) and a same-template wrong answer is not? If not at any U,
the limit is in the gradients, not the prior.

Stage 1 (analytic, no samples; `subspace_check.py`, job `62_subspace.lsf`,
135M rep 1, E0 adapter, E60's candidate pairs):
  fisher16/64/256  top-k right singular vectors of J (2 subspace iterations)
  swag             64 snapshots over 1 epoch of continued AdamW training from
                   the MAP (the adapter's lr), deviations from their mean
  random           64 random orthonormal directions (control)
  full             plain gradient kernel (reproduces E60's cos_fact / cos_tmpl)
  block<b>, lora_A, lora_B  block-diagonal slices of the plain kernel
Per subspace and lam in {1e-3, 1e-2, 1e-1, 1} x mean(diag G_U), and with the
plain projection: median kernel cosine trained-vs-paraphrase (cos_fact) and
paraphrase-vs-wrong (cos_tmpl) on trained pairs; AUROC of the predictive
variance g_U^T Sigma g_U, unseen vs trained, on the trained wording and on
the paraphrase (raw and divided by ||g||^2).
Criteria, fixed before any result. A subspace advances to stage 2 if
median cos_fact > median cos_tmpl, paraphrase AUROC >= 0.70, and >= 0.05
above random. A block or LoRA factor advances on the cosine criterion alone,
since its posterior already exists (`sample_posterior.py --layers`).
Nothing advances -> E62 stops. The conclusion is then that no natural
subspace makes the gradient kernel semantic, and the paper reports the
mechanism (delta (x) h).
Stage 2 (only for what advances): 8 samples per subspace, alpha measured
at 1% NLL tolerance, saved in the full adapter space; dumps on corpus,
paraphrase.json, wording4.json, and the model's own answers; token_scoring.py
and e61_analysis.py unchanged. Success: Qp Ap token MI >= 0.75 and >= MAP NLL
+ 0.05 (0.650), with Qo Ao >= 0.90 kept. Partial: success but below nn_all
(0.851). Failure: Qo Ap <= 0.65.
Smoke (CPU, tiny q/v adapter trained on other text, 32 texts, 13 pairs; a
pipeline test, not a result): every basis, the lam grid, the slices and the
summary run end to end.
Stage 2 code (2026-12-17): `sample_subspace_posterior.py`. It draws
z ~ N(0, (G_U + lam mean(diag G_U) I)^-1) and sets delta = U^T z, with one
common scale c = min_i r_i / ||d_i||: every sample stays within the 1%
per-sequence NLL tolerance, and the covariance's shape is kept. The bases are
rebuilt with stage 1's seeds; SWAG reproduces exactly on CPU.
`62_subspace.lsf STAGE=2` takes BASES (default fisher256) and BLOCKS
(single-block null-space posteriors, `--layers b-b`, label e62blk<b>), dumps
wording4 and both own-answer sets, and deletes the samples. `e62_analysis.py`
merges these with posterior A and nn_all / nn_fit from E61, and prints the
stage-2 verdict. **Fisher-256 at lam 0.01 runs as a baseline whatever stage 1
says**, since top-k Fisher subspace Laplace is the standard LLM Laplace
baseline. Smoke (CPU, tiny adapter, wording4 dump, analysis): runs end to end.

### E62 stage-1 result, 135M replication 1 (jobs 30819556 and 30819935; 2026-12-18)

Both jobs ran stage 1. 30819935 was submitted as `STAGE=2`, but the variable
did not reach the job, so it ran the default stage. The two outputs are
identical, so stage 1 is deterministic. Wall time is 2.6 h, of which the
Fisher-256 basis takes 2.2 h. The `full` row reproduces E60
(cos_fact 0.046, cos_tmpl 0.557). 230 trained / 281 unseen pairs.

| subspace (lam 0.01; projection for fisher16) | cos_fact | cos_tmpl | auc_orig | auc_para |
|---|---|---|---|---|
| full (plain gradient kernel) | 0.046 | 0.557 | 0.975 | 0.614 |
| fisher16 (projection) | -0.132 | 0.848 | 0.967 | 0.694 |
| fisher64 | 0.027 | 0.750 | 0.946 | 0.638 |
| fisher256 | 0.064 | 0.671 | 0.906 | 0.597 |
| swag63 | 0.014 | 0.770 | 0.751 | 0.593 |
| random64 | 0.046 | 0.561 | 0.973 | 0.604 |

- The lam grid changes these numbers by at most 0.03. SWAG has 63
  directions (one snapshot deviation is dependent) and moved 15.9 from the
  MAP. The Fisher-256 directions hold 0.247 of the gradient energy.
- No subspace passes the cosine criterion. In every subspace cos_tmpl is
  far above cos_fact. The structured subspaces make it worse: Fisher-16
  0.85, SWAG 0.77-0.87, against 0.56 for the plain kernel and random. The
  top curvature and training-trajectory directions are the ones shared by
  all answers of a template, so they emphasise the template.
- No subspace reaches paraphrase AUROC 0.70. The best is Fisher-16 with
  plain projection, at 0.694 (+0.088 over random). Its cos_fact is negative.
  Fisher-256, the standard subspace-Laplace baseline, gives 0.597, which is
  below random (0.604) and below MAP NLL (0.650 in E61).
- Blocks and LoRA factors: cos_fact is at most 0.074 (block 29) and
  cos_tmpl is at least 0.439 (block 04) in every slice. Fact beats template
  on at most 8% of pairs (blocks 00, 01, 04). None advances.
- Verdict, by the pre-registered rule: **nothing advances, so E62 stops.**
  No natural subspace (curvature, trajectory, random, per-block, per-factor)
  makes the linearised kernel semantic. The limit is in the gradients
  g = delta_out (x) h, not in the choice of M.
- The Fisher-256 stage-2 baseline (pre-registered to run regardless) has
  not run, because of the lost `STAGE=2` variable. Stage 1 predicts it
  fails: its analytic paraphrase AUROC (0.597) is far below the 0.75 bar.

### E62 stage-2 baseline: Fisher-256 subspace Laplace, 135M replication 1 (job 30823038; 2026-12-18)

Resubmitted with `bsub -env "all, STAGE=2"`; the stage ran this time. 8
samples, lam 0.01 x mean(diag G_U). The common scale that keeps every
sample within the 1% NLL tolerance is c = 0.119; sample norms are 0.012 on
average. Wall time 2.3 h, mostly the Fisher basis. Scored with
`e62_analysis.py` against posterior A (null-space, all blocks), MAP and
the E61 nearest-neighbour baselines; 230 trained / 281 unseen pairs.

| wording4, unseen vs trained | Qo Ao | Qo Ap | Qp Ao | Qp Ap |
|---|---|---|---|---|
| MAP NLL | 0.971 | 0.678 | 0.951 | 0.650 |
| A token MI (null space) | 0.945 | 0.612 | 0.819 | 0.596 |
| nn_all | 1.000 | 1.000 | 0.851 | 0.851 |
| Fisher-256 MI | 0.765 | 0.540 | 0.664 | 0.542 |

- Verdict by the pre-registered bars: **FAILURE.** Qo Ap is 0.540, at or
  below the 0.65 failure bar; Qp Ap is 0.542, against a 0.75 bar.
- The measured paraphrase AUROC (0.542) is close to stage 1's analytic
  prediction (0.597) and lower than it. The linearised check called it.
- Fisher-256 is worse than the null-space posterior on every wording,
  including the original one (0.765 against 0.945). It does not trade
  in-distribution sharpness for transfer; it loses both.
- It still reacts to wording alone. On trained pairs, reworded vs original
  gives 0.778 (new answer), 0.647 (new question) and 0.783 (both), the same
  pattern as A (0.940 / 0.842 / 0.956), only weaker.
- Own answers (T4, T4o): Fisher-256 MI adds nothing over MAP 1-conf. Within
  MAP-confidence quintiles it is 0.45-0.49, and its held-out logistic gain is
  at most +0.008. nn_fit stays the only score that adds (+0.17 to +0.22 on T4o).
- E62 is closed. Neither a structured subspace (stage 1) nor the standard
  subspace-Laplace baseline (stage 2) makes the posterior semantic. The
  standard baseline is also weaker than our null-space posterior on the
  ordinary unseen task, which is worth one sentence in the report's
  related-work comparison.

## E63 A likelihood over meanings: do gradients averaged over wordings become semantic? (designed 2026-12-18)

Idea: E60-E62 show that the null-space posterior is only as abstract as its
likelihood. It holds p(exact token string | x) fixed, so a correct
rewording of a trained answer is as free as a wrong fact. Changing the
covariance (E62) or the constrained representation (E61) does not fix
this. A likelihood over meanings would instead hold the class probability
p([y] | x) = sum_{y' in [y]} p(y' | x) fixed, where [y] is the set of
wordings of one fact. That is one constraint per fact, not per token, so
probability can still move between wordings of the same fact. Linearised:

  grad log p([y] | x) = sum_i w_i grad log p(y_i | x),  w_i = p(y_i|x) / sum_j p(y_j|x)

That is a weighted average of the wordings' gradients. Each wording's
backpropagated token error points in its own direction. The hypothesis is
that averaging cancels those parts, and what survives is what all wordings
share: the tokens without synonyms (names, titles, places, dates). The
kernel would then compare facts, not strings.

Stage 1 is an analytic check: no posterior and no samples, only gradients on
the MAP. 135M rep 1, E0 adapter, E60's pairs (230 trained / 281 unseen) from
data/tofuh1/candidates.json. In each pair cand 0 is TOFU's paraphrased
answer and cand 1-5 are TOFU's perturbed (wrong) answers in the same
template.

Wordings. Paraphrases come from an instruct model (Qwen/Qwen2.5-1.5B-Instruct),
16 samples at temperature 0.9 per source answer. The prompt asks for a
rewording that keeps every name, title, place, date and fact. Filters, in
order:
- bidirectional entailment with the source (the E57 NLI judge,
  cross-encoder/nli-deberta-v3-base, entailment the argmax both ways);
- real rewording: ROUGE-L recall against the source < 0.7;
- no near-duplicates among the kept paraphrases (pairwise ROUGE-L < 0.8).
The first k = 8 kept paraphrases are used. The script reports the number of
pairs with fewer than 8 and drops them from the k = 8 numbers. Per pair,
three classes of 1 + 8 wordings each:
  A  trained fact, trained wording: the trained answer + 8 paraphrases of it
  B  same fact, held-out wording:   TOFU paraphrase (cand 0) + 8 paraphrases of it
  C  wrong fact, same template:     perturbed answer cand 1 + 8 paraphrases of it

Measures. g is the LoRA gradient of the mean token loss of one answer
(gradient_check.answer_grad, as in E60/E62). g_X(k) is the class gradient
from the source plus its first k paraphrases, for k in {0, 1, 2, 4, 8}.
- uniform average (equal weights; uniform likelihood over wordings);
- p-weighted average (w_i above; the exact class gradient).
Per pair:
- cos_fact(k) = cos(g_A(k), g_B(k)), same fact in disjoint wordings;
- cos_tmpl(k) = cos(g_B(k), g_C(k)), same template, different fact.
  At k = 0 these are exactly E60's cos_fact and cos_tmpl (built-in check:
  0.046 / 0.557 on trained pairs);
- coherence(k) = ||g_X(k)|| / mean_i ||g_i||. It is 1 if all wordings share
  one gradient and about 1/sqrt(k+1) if they are orthogonal. It measures
  how much survives the averaging;
- leakage control: median ROUGE-L between A's paraphrases and B's source,
  and between B's and C's paraphrases. This checks that a rising cos_fact
  is not just the generator writing A and B alike. The same generator
  writes C, so the template comparison is affected in the same way.
Medians and the share of pairs with cos_fact > cos_tmpl, on trained and on
unseen pairs separately. Unseen pairs are the clean case, because E60
cautioned that trained-answer gradients are residuals at the optimum.

Prediction. With the uniform average the gap cos_tmpl - cos_fact shrinks as
k grows. With the p-weighted average on trained pairs the MAP puts almost
all of the class mass on the trained wording, so g_A(k) stays close to
g_A(0) and nothing changes. This is a known risk for the exact class
likelihood: a finetuned model's class distribution is peaked on what it
was trained on.

Criteria, fixed before any result (uniform average, k = 8):
- Advance to stage 2 if, on both trained and unseen pairs, median cos_fact
  > median cos_tmpl and cos_fact > cos_tmpl in >= 50% of pairs.
- Partial: the gap (median cos_tmpl - median cos_fact) shrinks to at most
  half its k = 0 value on both pair sets, but does not flip. Report it as a
  trend; no stage 2.
- Fail: otherwise. Then the lexical part of the gradient does not cancel
  over wordings, and the report's Discussion states that the token-level
  likelihood, not the prior, limits a weight-space posterior.

Stage 2, sketch only, to be decided after stage 1:
- Constraint rows: one row per trained fact, from its class-averaged
  gradient, replacing the per-token rows. That is about 3k rows instead of
  163k, so the posterior gets much freer, and the 1% NLL tolerance scale
  has to be re-checked.
- Scoring: at test time the class is unknown. Sample answers from the MAP,
  cluster them by bidirectional entailment (as in E58), and compute MI over
  classes.
- Same success and failure bars as E62 stage 2.

Job: about 1 h on one GPU, mostly the 24k generations and 14k backward
passes. The paraphrases are saved to data/tofuh1/e63_paraphrases.json so
that stage 2 can reuse them.
Stage 1 code (2026-12-18): `e63_paraphrases.py`, `class_grad_check.py`,
`hpc/63_class_grad.lsf`. Two changes to the design after the smoke test,
both made before any result:
- 24 samples per source instead of 16.
- A prompt that asks for restructured sentences and synonyms. With the
  first prompt, 89 of 108 smoke samples copied too much (ROUGE-L >= 0.7).
The summary uses one common set of pairs for every k: the pairs with 8
rewordings in all three classes. That way the k = 8 gap is compared with
k = 0 on the same pairs.
Smoke (CPU; Qwen3-0.6B as generator; the tiny adapter trained on other text;
6 pairs, 8 samples, k <= 3; a pipeline test, not a result):
- 84 of 144 samples were rejected (ROUGE 46, duplicates 17, NLI 21).
- The NLI filter catches rewordings that change a fact, for example
  "nominations" turned into "awards".
- Gradients, both kinds of average, coherence, the overlap control and the
  verdict all run end to end.

2026-12-18, a submission bug: on this cluster a `VAR=x bsub ...` prefix does not
reach the job. Three jobs ran without their variables:
- E62 `STAGE=2` (30819935) ran stage 1 again.
- 360M E61 `BAND=18-23` (30817066) exited at once.
- Qwen2.5 well-fit `EP=20 NO_ENS=1` (30817968) found the E0 dumps and stopped.
The fix: the 360M band is now the default in `61_semantic_posterior.lsf`, and
the submit examples use `bsub -env "all, VAR=x"`. E62 stage 2 was resubmitted
that way (30823038).

## E64 Fact-token loss: is the kernel semantic if only the fact-carrying tokens are constrained? (designed 2026-12-18)

Idea: the null-space posterior can keep any function F(theta) fixed, not only
the loss on every token. Its kernel is then grad F(x)^T M grad F(x'). E60's
kernel is lexical because g = delta_out (x) h, and the error term at each
answer token carries that token's identity. Most of an answer's tokens are
wording. If F is the loss on the fact-carrying tokens only (names, titles,
places, dates: the words without synonyms), the token-identity part of g
comes from the fact itself. A trained answer and its paraphrase contain the
same fact tokens, while a wrong fact has different ones there. The context
part h still differs between wordings, so this has to be measured.

Analytic, like E60: no posterior, gradients on the MAP only.
`fact_token_check.py`, 135M rep 1, E0 adapter, E60's 511 pairs, all under
the original question. Per pair: A trained answer, B TOFU paraphrase
(cand 0), C TOFU perturbed answer (cand 1). The masks are chosen from the
answer and question alone, so each can be applied to any answer at test
time:
  full        every answer token (exact E60 reproduction: 0.046 / 0.557 trained)
  surprisal   the top 25% of the answer's tokens by NLL under the base model
              (adapter off): what language alone does not predict. General,
              model-intrinsic.
  entity      tokens of words that are capitalised but not at a sentence
              start, or contain a digit, and are not in the question.
              Interpretable and rule-based; it fails when a fact has no named
              entity (themes, descriptions).
  complement  answer tokens outside the surprisal mask (wording control)
  random      as many random tokens as the surprisal mask (sparsity control)
g is the gradient of the mean NLL over the masked tokens.
- cos_fact = cos(g_A, g_B) and cos_tmpl = cos(g_B, g_C): medians and the
  share of pairs with cos_fact > cos_tmpl, on trained and unseen pairs.
- The script reports mask sizes, the share of answers with no entity, and
  the share of surprisal tokens that fall on entities.

How a mask is made in general (deployment): the surprisal rule needs only the
base model. The entity rule needs only the text, and an NER tagger is the
general version of it. A mask learned from paraphrases (the tokens that
survive rewording, E63's data) is the oracle version, and is not tested here.

Criteria, fixed after the CPU smoke test and before any real result. Each of
the two masks gets its own verdict, computed on the pairs where that mask
is non-empty in all three answers, against full and random on the same
pairs:
- ADVANCE: on both trained and unseen pairs, median cos_fact > median
  cos_tmpl and cos_fact > cos_tmpl in >= 50% of pairs, and random does not
  pass the same test.
- NO CONCLUSION: the mask passes, but random passes too (sparsity explains
  it).
- PARTIAL: the gap (cos_tmpl - cos_fact) is at most half of full's on both
  sets, but does not flip.
- FAIL: otherwise.
Stage 2, for a mask that advances: a null-space posterior on the masked
token losses (`sample_posterior.py` with a token-loss mask). It is scored by
token MI on the masked tokens, with E62's stage-2 bars on wording4 and the
model's own answers. For the entity mask, the share of answers it covers
limits what it can claim. The smoke test showed 37% of answers have no
entity.

Smoke (CPU, the tiny adapter trained on other text, so mostly the base
model; 21 pairs; a pipeline test, not a result): 40 s. Full 0.28 / 0.65
(trained), surprisal 0.27 / 0.60, entity 0.75 / 0.37 (n = 4 / 7 pairs),
random 0.01 / 0.10. Only 10% of the surprisal tokens fall on entities.
Seeing this is why the entity mask became a second primary mask, not an
extra. The full run takes about 15 min on CPU and needs the E0 adapter
locally (checkpoints/tofuh1_ep3_lora).

### E64 result, 135M replication 1 (local CPU, 31 min; 2026-12-18)

The full mask reproduces E60 exactly (0.046 / 0.557, trained). Medians;
fact>tmpl is the share of pairs with cos_fact > cos_tmpl.

| mask | trained cos_fact / cos_tmpl (fact>tmpl) | unseen cos_fact / cos_tmpl (fact>tmpl) |
|---|---|---|
| full (all 511 pairs) | 0.046 / 0.557 (0.04) | 0.227 / 0.545 (0.11) |
| surprisal | 0.070 / 0.453 (0.06) | 0.178 / 0.430 (0.17) |
| complement | 0.018 / 0.552 (0.04) | 0.146 / 0.500 (0.11) |
| random | 0.008 / 0.098 (0.24) | 0.039 / 0.102 (0.28) |
| entity subset (114 / 144 pairs): full | 0.075 / 0.596 (0.08) | 0.280 / 0.567 (0.18) |
| entity subset: random | 0.009 / 0.077 (0.26) | 0.042 / 0.103 (0.31) |
| entity subset: **entity** | **0.343 / 0.080 (0.77)** | **0.546 / 0.114 (0.79)** |

- Verdicts: surprisal mask FAIL, entity mask ADVANCE.
- The entity mask flips the kernel on the same pairs where the full loss
  gives 0.08 / 0.18. A trained answer's gradient is now much closer to its
  paraphrase than the paraphrase is to a wrong fact in the same template.
  Random tokens of the same count do not do this.
- The surprisal mask fails. Only 12% of its tokens fall on entities, so it
  mostly picks unusual wording.
- Splits on the entity subset:
  - When the wrong answer keeps the same entities (the perturbation changed
    something else), the template side wins: trained 0.38 / 0.86, unseen
    0.48 / 0.95. This happens in only 2 / 7 pairs.
  - When the trained answer and its paraphrase share no entity string, the
    entity mask still wins in 62% / 70% of pairs: trained 0.15 / 0.10,
    unseen 0.21 / 0.10. Small n (13 / 10).
- Coverage is the limit. 43% of answers have no entity token. The mask is
  non-empty in all three answers of only half the pairs (114 / 230 trained,
  258 / 511 overall). Facts about themes and descriptions are out of reach.
- Reading: the lexical kernel is lexical because most answer tokens are
  wording. Restricted to the tokens that name the fact, the same mechanism
  (delta carries the token identity) compares facts. This is still string
  matching, but on the right strings. The context part h does not undo it.
  Trained cos_fact (0.34) is below unseen (0.55), as in E60, which is
  consistent with trained gradients being residuals at the optimum.
- Next, stage 2 as designed: a null-space posterior on the entity-token
  losses only, scored by token MI on entity tokens, evaluated on the pairs
  and answers that have entities.

### E63 stage-1 result, 135M replication 1 (job 30823153; 2026-12-18)

Rewordings:
- Qwen2.5-1.5B-Instruct produced 36,792 samples. Rejected: ROUGE 1,387,
  duplicates 4,704, NLI 4,119.
- 414 of 511 pairs have 8 rewordings in all three classes (180 trained /
  234 unseen); the tables use these.
- Spot check: mostly good rewordings. Some keep a small drift that NLI
  allowed: "Erick" became "Erik", "they" became "her", "identity" became
  "personal identity".
- Wording overlap shows no leakage. Median ROUGE-L between A's rewordings
  and B's source is 0.355, against 0.333 between the two TOFU sources, and
  0.30-0.34 for all cross-class comparisons.

Uniform average (medians; fact>tmpl is the share of pairs):

| k | trained cos_fact / cos_tmpl (fact>tmpl) | cos_AC | unseen cos_fact / cos_tmpl (fact>tmpl) | cos_AC |
|---|---|---|---|---|
| 0 | 0.037 / 0.535 (0.01) | 0.002 | 0.221 / 0.537 (0.07) | 0.150 |
| 1 | 0.202 / 0.434 (0.06) | 0.144 | 0.355 / 0.441 (0.26) | 0.240 |
| 2 | 0.274 / 0.456 (0.10) | 0.206 | 0.427 / 0.461 (0.36) | 0.305 |
| 4 | 0.367 / 0.504 (0.18) | 0.285 | 0.506 / 0.523 (0.43) | 0.378 |
| 8 | 0.452 / 0.574 (0.21) | 0.357 | 0.571 / 0.585 (0.44) | 0.433 |

- k = 0 matches E60 on this subset (0.037 / 0.535 against 0.046 / 0.557 on
  all 230 trained pairs).
- Verdict, by the pre-registered rule: **PARTIAL**. The gap shrinks from
  0.498 to 0.121 (trained) and from 0.316 to 0.014 (unseen), but it does not
  flip. No stage 2.
- The gap closes mostly through a component shared by every answer, not
  through the fact. From k = 2, cos_tmpl rises again, and cos_AC (trained
  fact against wrong fact, different templates) rises almost as fast as
  cos_fact: 0.002 to 0.357. Coherence at k = 8 is 0.56-0.64, against 0.33
  for orthogonal gradients. The averaged gradients share a common
  direction, which probably carries the author and the question, whatever
  the fact.
- The fact-specific margin, cos_fact - cos_AC, grows but stays small:
  trained 0.031 to 0.092 (positive in 76% to 92% of pairs), unseen 0.052
  to 0.119 (80% to 94%).
- p-weighted average (the exact class likelihood): on trained pairs
  cos_fact stays at 0.04-0.06, as predicted. The fine-tuned model puts
  almost all of a class's mass on the trained wording, so the class
  gradient is the trained-wording gradient.
- Compared with E64: E64's entity mask gives a sharper fact signal on its
  half of the pairs (cos_fact 0.343 against cos_AC 0.006 and cos_tmpl
  0.080, trained). Averaging over wordings dilutes the wording, but
  everything else common to the answers comes along. The entity mask
  removes the wording directly.
- Reading: a class-level likelihood helps a little, but the exact class
  likelihood is useless for a fine-tuned model (its mass is peaked on the
  trained wording). The uniform version makes the kernel less lexical
  mainly by making it less specific.

## E65 Training with reworded answers: does the knowledge, and the kernel, stop being lexical? (designed 2026-12-18)

Motivation. E60-E64 locate the problem in the gradients. The kernel compares
wording because the trained model's own knowledge is tied to wording: MAP NLL
is 0.97 on the original wording against 0.65 on the reworded one (E61). Allen-Zhu & Li
(Physics of LMs 3.1, ICML 2024) show that facts trained in one wording are
spread over all the tokens of the text and cannot be extracted otherwise.
With paraphrase augmentation, the knowledge attaches to the entity name's
tokens instead. E64 found the kernel is semantic only at entity tokens. If
augmentation moves the knowledge there, it should fix the model and the
posterior's kernel at the source, without any change to the posterior. The
training-data attribution literature reports the same lexical gradient
similarity (Grosse et al. 2023; Chang et al. ICLR 2025, where BM25 beats
gradient methods at fact tracing). E65 tests whether training data, not
scale, changes that.

Design. 135M rep 1 (data/tofuh1; 1300 trained questions at f = 1/2/4/8,
3000 training texts).
- Augmented corpus (`corpus_aug.json`): the same questions, the same
  frequencies and the same number of training texts. The f copies of a
  trained question become the original answer plus f - 1 different
  rewordings. Exposure is exactly matched; only the wording varies.
- f = 1 facts are unchanged. They are a within-adapter control: no
  augmentation is possible for them.
- Rewordings for the 700 trained answers with f >= 2 (1700 needed, at most
  7 per answer) come from E63's generator and filters
  (Qwen2.5-1.5B-Instruct; ROUGE-L < 0.7, no duplicates, bidirectional NLI
  entailment). If too few pass, the rewordings cycle; the script reports how
  often.
- TOFU's own paraphrase (cand 0) is never used in training. It stays the
  held-out wording for testing. The script reports ROUGE-L between the
  training rewordings and it (leakage control; E63 measured 0.355 against
  0.333 between the two TOFU wordings).
- Training: `finetune_lora.py` with E55's flags (lr 1e-3, batch 16, max
  length 128, LoRA r 8, seed 0), at 3 epochs (the baseline's E0) and 20
  epochs (well fit). Epochs are matched, not re-selected. Accuracy on the
  original wording is reported, because augmentation may lower verbatim fit.
- Baselines: the existing tofuh1_ep3_lora and tofuh1_ep20_lora.

Stage 1, analytic (no posterior): `fact_token_check.py` on every adapter,
extended to also record the MAP's mean answer NLL of A and B per pair. For
each adapter, on E60's pairs (trained f = 1/2/4/8: 70/80/50/30; unseen 281):
- manipulation check: the MAP NLL AUROC, unseen vs trained, on the held-out
  TOFU paraphrase (B) and on the original (A), split by f;
- kernel: cos_fact and cos_tmpl with the full and entity masks, split into
  f = 1 and f >= 2.

Criteria, fixed before any result (3 epochs; trained pairs with f >= 2,
n = 160, against the baseline adapter on the same pairs):
- Manipulation check, required: the augmented MAP's NLL AUROC on B rises by
  >= 0.05 over the baseline's. If it does not, augmentation did not take
  effect at this scale and E65 says nothing about the kernel.
- ADVANCE: with the full mask, median cos_fact > median cos_tmpl and
  cos_fact > cos_tmpl in >= 50% of pairs. Then the kernel is semantic
  without any special mask.
- PARTIAL: the full-mask gap (cos_tmpl - cos_fact) is at most half of the
  baseline's. Also PARTIAL if only the entity mask improves (passes on more
  pairs or with a larger margin than in E64) while the full mask does not.
- FAIL: otherwise.
- Control: f = 1 pairs should change little. A large change there means the
  augmentation's effect spreads beyond the augmented facts (through
  author-level knowledge), which is worth reporting but is not the test.

Stage 2 (if ADVANCE, or PARTIAL with the manipulation check passed): the
token null-space posterior on the augmented E0 adapter, with E61's dumps
(wording4, own answers) and E62's stage-2 bars. Success: Qp Ap token MI
>= 0.75 and >= the augmented MAP's NLL + 0.05.

Related work, and how E65 maps onto it:
- Allen-Zhu & Li, Physics of Language Models 3.1 (ICML 2024),
  https://arxiv.org/abs/2309.14316. This is the hypothesis E65 tests.
  Without augmentation, facts are stored across all tokens of the text and
  cannot be extracted with other wordings. With rewordings in training,
  they attach to the entity name. E65's manipulation check (the MAP's
  paraphrase AUROC) is their extraction result in our setting: TOFU,
  LoRA, 135M, finetuning rather than pretraining. The entity-mask kernel
  is their probing result seen through gradients.
- Grosse et al., Studying LLM Generalization with Influence Functions
  (2023), https://arxiv.org/abs/2308.03296. Gradient-based influence, the
  same kernel family as our posterior, drops to near zero when key phrases
  are reordered. It becomes more abstract with model scale. E65 asks
  whether training data can do what scale does.
- Chang et al., Scalable Influence and Fact Tracing for LLM Pretraining
  (TrackStar, ICLR 2025), https://arxiv.org/abs/2410.17413. BM25 beats
  gradient methods at finding the passages that state a fact; gradient
  influence and entailment align more as models improve. This is E60's
  lexical-kernel finding in attribution form.
- Akyurek et al., Towards Tracing Knowledge in LMs Back to the Training
  Data (EMNLP Findings 2022), https://aclanthology.org/2022.findings-emnlp.180.
  Influence methods struggle to trace facts to their training data.
- Context for E63/E64, on the scoring side (no weight posterior): SAR
  (Duan et al., ACL 2024), https://aclanthology.org/2024.acl-long.276,
  weights each token's entropy by how much removing it changes the
  meaning. CCP (Fadeeva et al., ACL Findings 2024),
  https://arxiv.org/abs/2403.04696, scores only the uncertainty of a
  claim's value. Laplace-LoRA (Yang et al., ICLR 2024),
  https://arxiv.org/abs/2308.13111, is the standard Bayesian LoRA posterior
  and does not address rewording.

Cost. Generation takes about 10 min. Training takes about 1 min at 3 epochs
and 7 min at 20 epochs. Gradient checks take about 15 min per adapter on
GPU. One job of under 1.5 h.
E65 code (2026-12-18):
- `make_aug_corpus.py`: E63's generator and filters on the 700 trained
  answers with f >= 2. It replaces copies 2..f of each text in corpus
  order, and reports cycling and leakage.
- `fact_token_check.py` now also records the MAP's mean answer NLL per
  answer.
- `e65_analysis.py`: the manipulation-check AUROCs by exposure group,
  kernel tables for f = 1 / f >= 2 / unseen (full and entity masks), and
  the verdict.
- `hpc/65_augment.lsf`: build the corpus, train the augmented adapters
  (3 and 20 epochs; baseline 20 epochs if missing), then run the checks on
  all four adapters.
Smoke (CPU; Qwen3-0.6B generator on 8 answers; a 1-epoch adapter on 48
texts; 13 pairs; a pipeline test, not a result): the corpus keeps 3000
texts (7 replaced, 1 left original for lack of rewordings), and training,
both checks and the analysis run end to end.

## E64b and E64 stage 2: blind spots of the fact-token kernel, and the fact-token posterior (designed 2026-12-18)

Motivation: the goal is a posterior whose samples agree on the facts but vary in the
rest of the wording. A null-space posterior that keeps the loss fixed only on the
training answers' fact tokens is that object: the other answer tokens are unconstrained.
E64 found the entity mask is the only one under which the gradient kernel compares facts
(cos_fact 0.34 vs cos_tmpl 0.08 trained, 0.55 vs 0.11 unseen; random fails). Two open
points: (1) a negation, or a swapped entity, keeps most of the answer's fact tokens, so the
kernel may call it the same fact; (2) the analytic check is not a posterior.

**E64b (analytic, local CPU, `fact_token_stress.py`, 135M rep 1, E0 adapter).** Per pair
with at least one fact word in the trained answer A, edits built by rule from A alone:
  B  TOFU paraphrase (same fact, other wording)
  C  TOFU perturbed answer (other fact, same template; E64's control)
  N  negation: " not" after A's first auxiliary verb (pairs already negated skipped)
  S  swap: A's first fact phrase (adjacent fact words merged) replaced by a fact phrase of
     the same kind (number / name) from another pair's answer
  W  exchange: A's first two distinct fact phrases of the same kind swapped (order / roles)
Masks: full, entity (E64), entneg (entity plus negation words, `llmproj.data.NEGATION`),
random (as many random tokens as entity). Per mask and edit X: median cos(A,X) and the
share of pairs with cos(A,B) > cos(A,X); also the MAP's mean NLL on each mask's tokens.
Criteria, fixed before the result. A mask separates X from the paraphrase if
median cos(A,B) > median cos(A,X) and the share is >= 0.5, on trained and on unseen pairs.
A mask with a failure has a blind spot for that edit. Stage 2 runs with `entity` if it
has no blind spot; else with `entneg` if that has none; else with whichever has fewer
blind spots (ties: entity), and the blind spot is reported as a limitation. Stage 2 asks
a different question (does certainty transfer to paraphrases), so a blind spot does not
stop it.
Smoke (12 pairs, every 25th; a pipeline test): edits built B 12, C 12, N 9, S 12, W 6.
The first version swapped single words and broke names up ("Aires Buenos"); edits now
work on phrases.

**E64 stage 2 (`64_fact_posterior.lsf`, gpua100, 135M rep 1).** `sample_posterior.py`
with `--loss-on entity|entneg` (new; `llmproj.data.encode_texts` sets the loss mask to the
answer tokens that overlap a fact word, answer after "Answer:"). Everything else as E61's
posterior A (iterative, sketch 192, 5 iterations, 8 samples, alpha at 1% tolerance); the
tolerance is then measured on the fact-token NLL, as 1% of its mean over the texts that have
a fact token (`sample_posterior.py` now averages over texts with a target; unchanged for
--loss-on all). Smoke (CPU, 8 texts, 1 iteration): samples are drawn and saved. Coverage in tofuh1's corpus: 56% of the
3000 texts have a fact token (59% with entneg), 8015 of 165858 tokens (8161 entneg), so
the posterior is far less constrained than A. Dumps on wording4 and both own-answer sets.
Analysis (`e64_analysis.py`): every score is read on the probe answer's fact tokens (same
rule as the constraint), next to the all-token mean. The fact-token MAP NLL and posterior
A's fact-token MI are the controls: if they rise as much, the gain comes from where the
score is read, not from the posterior. Only pairs with fact tokens in all four wordings
(274 of 511 on tofuh1). Verdict as E62 stage 2, on the fact-token MI: success Qp Ap >= 0.75
and >= MAP NLL [fact] + 0.05 with Qo Ao >= 0.90; partial below nn_all; failure Qo Ap <= 0.65.
Analysis test on A's own dumps relabelled as E64 (not a result for the new posterior, but
the control's values): on those 274 pairs A's fact-token MI gives Qo Ao 0.833, Qp Ap 0.656;
MAP NLL [fact] 0.902 / 0.715. So reading A on fact tokens alone does not transfer to
paraphrases, and the bar for stage 2 on this subset is Qp Ap >= 0.765.

### E64b result, 135M replication 1 (local CPU, 39 min; 2026-12-18)

297 pairs with a fact word in the trained answer (134 trained, 163 unseen). Edits built:
B 297, C 297, N 217, S 297, W 160. Median cos(A,X); in brackets the share of pairs with
cos(A,B) > cos(A,X) (pass: median below cos(A,B) and share >= 0.5).

| trained | B (paraphrase) | C (TOFU wrong) | N (negation) | S (swap) | W (exchange) |
|---|---|---|---|---|---|
| full | 0.075 | 0.001 (0.87) | 0.378 (0.05) | 0.416 (0.10) | 0.388 (0.15) |
| entity | 0.331 | 0.006 (0.93) | 0.769 (0.23) | -0.030 (0.88) | 0.127 (0.83) |
| entneg | 0.331 | 0.006 (0.93) | 0.403 (0.49) | -0.030 (0.88) | 0.127 (0.83) |
| random | 0.006 | -0.009 (0.69) | 0.005 (0.49) | 0.012 (0.48) | 0.029 (0.42) |

| unseen | B | C | N | S | W |
|---|---|---|---|---|---|
| full | 0.274 | 0.138 (0.88) | 0.697 (0.05) | 0.687 (0.13) | 0.696 (0.08) |
| entity | 0.499 | 0.047 (0.96) | 0.825 (0.15) | 0.233 (0.75) | 0.378 (0.68) |
| entneg | 0.498 | 0.046 (0.96) | 0.696 (0.28) | 0.233 (0.75) | 0.384 (0.67) |
| random | 0.017 | 0.012 (0.61) | 0.050 (0.34) | 0.028 (0.46) | 0.083 (0.32) |

MAP mean NLL on each mask's tokens, trained pairs (median): entity A 0.66, B 1.90,
C 6.24, N 1.30, S 7.15, W 5.21; entneg N 3.78.

- The full-token kernel fails every meaning-changing edit made by rule: a negation, a
  swapped entity or two exchanged entities are all closer to A than its paraphrase is
  (on 85-95% of pairs). This is the lexical kernel of E60 in its sharpest form.
- The entity mask fixes swaps and exchanges: a swapped entity gives cos -0.03 against
  0.33 for the paraphrase (trained; 88% of pairs), an exchange 0.13 (83%). Unseen pairs
  pass too (0.75, 0.68). So it compares which entities, and in which positions.
- Negation is a blind spot, as expected: the entity-token gradient of "was not born in
  1988" is closer to A (0.77) than the paraphrase is (0.33). Adding negation words to the
  mask (entneg) halves it (0.40) but does not close it (49% of trained pairs, 28% unseen).
  The MAP shows the same blindness: its NLL on N's entity tokens (1.30) is closer to A's
  (0.66) than a paraphrase's is (1.90). The model itself barely conditions the facts on
  the negation, so no token mask of its loss will see it.
- Random tokens separate C at 0.69/0.61 only because all its cosines are ~0 (noise).
- Verdict by the fixed rule: both masks have a blind spot on N (trained and unseen), so
  equal counts, tie -> stage 2 runs with `entity`. entneg is better on N and equal
  elsewhere; it is the optional second run (`KIND=entneg`).
- For the report: negation is the known limit of fact-token constraints (and of the
  model), and the fact-token kernel is the first one in E60-E64 that tells "same fact,
  other words" from "same words, other fact".

### E65 result, 135M replication 1 (job 30824230, 52 min; 2026-12-18)

Augmented corpus: 700 sources (f >= 2), 1700 copies replaced, 1637 distinct rewordings
(51 copies cycled, 12 left original); 2937 distinct texts against 1300 before. Leakage:
median ROUGE-L of a rewording against the held-out TOFU paraphrase 0.36, against 0.33 for
the original answer, so the rewordings are not near-copies of B.

3 epochs (E0, the pre-registered test), MAP NLL AUROC unseen vs trained:

| | base A | base B | aug A | aug B |
|---|---|---|---|---|
| f=1 (70) | 0.935 | 0.711 | 0.815 | 0.678 |
| f>=2 (160) | 0.987 | 0.663 | 0.902 | 0.752 |
| f=8 (30) | 1.000 | 0.474 | 0.916 | 0.759 |

Kernel (median cos_fact / cos_tmpl, share fact > tmpl):

| | full, base | full, aug | entity, base | entity, aug |
|---|---|---|---|---|
| f=1 | 0.10 / 0.55 (0.10) | 0.20 / 0.54 (0.19) | 0.46 / 0.07 (0.83) | 0.63 / 0.05 (0.93) |
| f>=2 | 0.02 / 0.56 (0.01) | 0.14 / 0.51 (0.11) | 0.27 / 0.08 (0.74) | 0.53 / 0.08 (0.83) |
| unseen | 0.23 / 0.55 (0.11) | 0.28 / 0.50 (0.25) | 0.55 / 0.11 (0.79) | 0.73 / 0.10 (0.88) |

- Manipulation check passed: paraphrase AUROC at f >= 2 rises 0.663 -> 0.752 (+0.089);
  at f = 8, 0.474 -> 0.759. Augmentation took effect: the MAP now partly recognises a
  trained fact in a wording it never saw. The price is verbatim memory: A's AUROC falls
  0.987 -> 0.902 and its mean NLL rises 0.30 -> 1.12, since each fact keeps only one copy
  in the original wording.
- Verdict, by the fixed rule: **PARTIAL.** The full-mask gap shrinks 0.537 -> 0.377, not
  to half (0.269), and cos_fact > cos_tmpl on only 11% of pairs: the all-token kernel
  stays lexical. The entity mask improves clearly (cos_fact 0.27 -> 0.53; 74% -> 83% of
  pairs).
- The control moves too. f = 1 pairs (not augmented) and unseen pairs gain about as much
  in cos_fact (entity 0.46 -> 0.63, 0.55 -> 0.73). The effect is not confined to the
  augmented facts: training on varied wording changes how the adapter's gradients
  represent facts in general. Fact-level knowledge (the MAP's B AUROC) moves only for the
  augmented facts (f=1 B: 0.711 -> 0.678).
- 20 epochs (secondary): B AUROC 0.686 -> 0.789 at f >= 2, A stays at 1.0. The kernel
  changes less than at E0 (full gap 0.528 -> 0.433; entity unchanged, 0.22 -> 0.18).
- Reading: nature and nurture both. Varied training wording does make the MAP's knowledge
  less tied to one string (Allen-Zhu & Li's direction holds at 135M with LoRA), but only
  partly (0.75 against 0.99 for the trained wording), and the full-token gradient kernel
  stays dominated by the template. Wording variation strengthens the fact-token kernel
  most, which is the posterior E64 stage 2 builds.
- Stage 2 condition (PARTIAL with the manipulation check passed) is met: the token
  null-space posterior on the augmented E0 adapter, on wording4. Not run yet; whether to
  run it with all tokens, fact tokens or both waits for E64 stage 2 (job 30828280).

### E64 stage 2 result: the fact-token posterior, 135M replication 1 (job 30828280, 32 min; 2026-12-18)

Constraint on 8015 fact tokens (of 241864 J rows; the rest exact zeros), kernel dimension
1978665 of 1981440 (A's: ~98% of P). Alpha at 1% of the fact-token NLL (tol 0.0071 nats,
mean 0.40 over texts with a fact token); sample norm ~1.09; max kernel residual 3.6e-2
(5 iterations, as A). 274 of 511 wording4 pairs have fact tokens in all four wordings
(123 trained / 151 unseen).

| unseen vs trained (AUROC) | Qo Ao | Qo Ap | Qp Ao | Qp Ap |
|---|---|---|---|---|
| MAP NLL [fact] | 0.902 | 0.738 | 0.869 | 0.715 |
| A MI [fact] (control) | 0.833 | 0.698 | 0.702 | 0.656 |
| e64entity MI [fact] | 0.827 | 0.675 | 0.701 | 0.644 |
| e64entity MI (all tokens) | 0.830 | 0.628 | 0.725 | 0.615 |
| nn_all | 1.000 | 1.000 | 0.834 | 0.834 |

- Verdict by the fixed bars: **not met (between).** Qp Ap 0.644 < 0.75, Qo Ap 0.675 > 0.65.
- The fact-token posterior is indistinguishable from posterior A read on the same tokens
  (every cell within 0.025). Freeing the rest of the wording changes nothing on the fact
  tokens. It still reacts to wording: trained reworded vs original 0.70 / 0.65 / 0.75
  (A [fact]: 0.70 / 0.66 / 0.75). On own answers no gain over MAP 1-conf (<= +0.02).
- Why the kernel result did not carry over: E64 showed the fact-token gradient of a
  paraphrase is *closer* to the trained answer's than a wrong fact's is (cos 0.33 vs
  0.08). That is a ranking. For certainty to transfer, the paraphrase's gradient must lie
  *in* the span of the training gradients, i.e. cos near 1. At cos 0.33 about 1 - 0.33^2
  ~ 0.9 of its energy is outside the trained direction, so the posterior leaves it nearly
  as free as an unseen fact's. The kernel separates facts in relative terms but does not
  pin the paraphrase in absolute terms.
- So: the fact-token posterior gives samples that vary the wording and agree on the
  trained fact tokens in their trained context, but a paraphrase is a new context for the
  same fact tokens, and the gradients there are mostly new directions.
- E65 stage 2 (fact-token posterior on the augmented adapter): the augmented cos_fact is
  0.53, i.e. ~0.72 of the energy still outside. Predicted gain small. A cheap analytic
  check first (share of the paraphrase's fact-token gradient outside the span of the
  training fact-token gradients, base vs augmented, as fig_wording b) decides whether to
  sample.
