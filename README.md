# patent-sort

[![ci](https://github.com/NikNord174/patent-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/NikNord174/patent-sort/actions/workflows/ci.yml)

Sorting US climate-tech patents into the eight CPC Y02 technology
areas — first with nothing newer than TF-IDF and logistic
regression, then with a small transformer, to answer one question
with a stopwatch running: **what does the transformer add, and what
does it cost?**

![Where Dutch companies patent in climate tech](docs/dutch_climate.png)

*The Dutch climate-patent fingerprint against the corpus: lighting
and buildings four times overweight, transport four times under.
One corporate family (Philips and its spin-offs) holds about a
third of all Dutch climate patents here. Drawn by
`scripts/dutch_figure.py`.*

## Results

Evaluation: train on 2010–2022, tune on 2023, test on 2024 —
touched once, after every decision was frozen. The score is
macro-F1 over the eight classes (imbalance 38:1, kept real), on the
test year unless stated.

| arm | macro-F1 | accuracy | train | predict | artifact |
|---|---|---|---|---|---|
| majority class | 0.0624 | 0.3328 | — | — | — |
| keyword rules (40 hand-picked words) | 0.4253 | 0.5390 | — | — | — |
| BM25 voting, k=11 (247k) | 0.7000 | 0.7621 | 31 s | 9.4 ms/patent | 100 MB |
| TF-IDF + logistic regression (247k) | 0.7344 | 0.7990 | 65 s | 0.13 ms/patent | 2.4 MB |
| **DistilBERT, one epoch (100k)** | **0.7655** | **0.8344** | 40 min | 6.6 ms/patent | 269 MB |

What the transformer bought: **+3.1 points of macro-F1** over the
classical winner, from less than half the training data — at 37×
the training time, 53× the prediction cost and 112× the artifact
size of TF-IDF. It also aged better across the drift into the test
year (−0.008 vs TF-IDF's −0.012 from validation). Whether that
trade is worth it is a deployment question, not a modelling one —
which is the point of printing both columns.

Where the winner's misses go:
[docs/confusion_distilbert-100000_test.png](docs/confusion_distilbert-100000_test.png)
— the surviving confusions are the physically adjacent ones (waste
patents read as production or energy; CO2 capture stays the hardest
rare class at F1 0.544).

The learning curve that decided the transformer's row (validation
macro-F1, one epoch each): 20k patents → 0.6924, 50k → 0.7599, 100k
→ 0.7735, against TF-IDF's 0.7459 on the full 247k. **The
transformer passes the classical stack at a fifth of the training
data**; the last doubling bought +0.014 and the curve flattens. The
full-corpus rung was killed three times by memory pressure on the
training laptop and is reported as the limitation it is.

Confidence honesty (validation ECE — expected calibration error,
the gap between claimed confidence and delivered accuracy):
logistic regression 0.0306 and *under*confident, BM25's raw vote
share 0.0128, DistilBERT 0.0127 raw (the shipped checkpoint's
number; a fresh fit wobbles by ±0.001). The planned "transformer is
overconfident, temperature scaling fixes it" story refuted itself:
the fitted temperature came out at 1.04 ≈ 1, so raw probabilities
ship. Curves under `docs/`.

## The epilogue: patents from the future

After the test year was spent, both shipped models were scored once
on 30,494 patents granted 2025-01 to 2026-06 — data that did not
exist when every decision above was frozen, drawn from the USPTO
Open Data Portal (a different source and parser than the corpus,
deliberately), with the family-abstract rule applied forward: 5,104
epilogue patents carried an abstract already granted in 2010–2024
and were dropped.

| model | val 2023 | test 2024 | epilogue 2025–26 |
|---|---|---|---|
| tfidf-plain | 0.7459 | 0.7344 | 0.7376 |
| distilbert-100k | 0.7735 | 0.7655 | **0.7736** |

No decay. The transformer scores on four-years-later patents what
it scored on validation, and its margin holds. The planned
"retrain on 2023–24 and measure what recency buys" follow-up was
conditioned on observing decay, so it does not run — there is
nothing to recover.

The byproduct is its own finding: the *labels* move even when the
models don't. The frozen 12/2024 release knew 28,868 patents
granted in 2024 with a Y02 tag; the 2026-08 master file knows
30,759 — **+6.6% of the ground truth arrived in the twenty months
after the snapshot**, because examiners keep reclassifying after
grant. Rebuild with `make` targets plus `scripts/build_epilogue.py`
and `scripts/score_epilogue.py` (needs the ODP files, see the
script docstrings).

## Three ways this score could have lied

- **Family abstracts.** Patent families reuse the parent's abstract
  verbatim: 14.7% of the corpus was duplicate text, and 20.2% of
  the test year carried an abstract already granted earlier — a
  memory test, not generalization. Deduplicated at build, keeping
  the earliest grant; both shares reported by the build script.
- **A shuffled split** would let text and time leak across the
  evaluation boundary; the split here is calendar-cut, and the
  seeded shuffled split exists only as the drift experiment's
  control arm.
- **Accuracy at 38:1.** The majority class alone scores 0.30
  accuracy with 0.06 macro-F1. Both numbers are always printed;
  macro-F1 decides.

## How it works

- Labels are the CPC **Y02** subclasses — climate-mitigation tags
  assigned by patent examiners on top of the regular classification:
  expert ground truth at zero annotation cost. Patents carrying more
  than one distinct Y02 subclass (14.6%) have no unambiguous label
  and are dropped, share reported; they skew interdisciplinary,
  which is a real limitation.
- 288,421 patents granted 2010–2024. Window pinned by measurement
  (Y02 tagging is sparse before 2010) and by the source (below).
- Floors first: majority, stratified, and keyword rules — no
  trained model may lose to them. TF-IDF beats the keyword floor by
  +0.33 macro-F1; class weights lose to plain (rare-class recall
  up, precision collapses — replicating the same finding at 46:1 on
  an arXiv corpus).
- Every arm reports through one cost meter: training wall-clock,
  prediction ms/patent, traced peak memory, pickled artifact size.
- Sequence length 192 chosen by token measurement (median 140,
  10.4% truncated; 128 would truncate 58%).

## Data

PatentsView was retired into the USPTO Open Data Portal in March
2026; this corpus is the archived **final release (2024-12-31)**
mirrored on Zenodo:
[10.5281/zenodo.15783125](https://doi.org/10.5281/zenodo.15783125).
US-government work, public domain. The committed manifest (patent id
+ label) pins the exact corpus:

```
make download   # 2.7 GB from Zenodo, resumable
make dataset    # build the labeled corpus, all drops accounted
make evaluate   # floors + any --model arm on the validation year
```

## Limitations

- US patents only — the national fingerprints (see the figure) say
  nothing about filings at other offices.
- One epoch per transformer run, one configuration shipped; the
  learning curve stops where the training laptop's memory did.
- CPC labels are examiner judgments and keep moving after grant:
  Y02 tags are largely assigned in later reclassification sweeps,
  so recent years are labeled more sparsely than old ones.
- Run-to-run MPS training noise is about ±0.004 macro-F1 — gaps
  smaller than that are not conclusions.

## What I learned

First text-transformer fine-tune (vision models before this);
BM25 from scratch, vectorized; cost-accounting models the way the
serving bill will see them; and that a temporal split does not
protect a benchmark whose *text* travels through time inside patent
families.

## License

MIT. Patent data: US government work, public domain, via the Zenodo
mirror above.
