# patent-sort

[![ci](https://github.com/NikNord174/patent-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/NikNord174/patent-sort/actions/workflows/ci.yml)

Sorting US climate-tech patents into the eight CPC Y02 technology areas,
with nothing newer than TF-IDF and logistic regression — then one small
transformer to answer one question: what does it add, and what does it
cost?

**Status: week in progress.** Numbers land here as they are measured.

## The task

Input: one patent abstract. Output: which climate technology it belongs
to, plus a confidence. The labels are the CPC Y02 subclasses — climate
mitigation tags assigned by patent examiners on top of the regular
classification, which makes them expert ground truth at zero annotation
cost:

| class | technology area | patents |
|---|---|---|
| Y02E | energy: solar, wind, hydrogen, storage | 83,195 |
| Y02T | transport: EVs, engines, aviation | 69,294 |
| Y02D | energy-efficient computing and networks | 41,160 |
| Y02P | clean production: industry, agriculture | 35,321 |
| Y02B | buildings: lighting, heating, appliances | 27,906 |
| Y02A | adaptation to climate change | 21,973 |
| Y02W | waste: recycling, wastewater | 7,361 |
| Y02C | CO2 capture and storage | 2,211 |

288,421 patents granted 2010–2024, imbalance 38:1. Two measured
drops, reported rather than hidden. Patents carrying more than one
distinct Y02 subclass (14.6%) are ambiguous ground truth — they are
disproportionately the interdisciplinary ones. Patents whose abstract
repeats an earlier patent verbatim (49,764) are family continuations:
before the dedup, 20.2% of the test year carried text already granted
earlier, which would have turned a fifth of the test set into a
memory test.

## Data

PatentsView was retired in March 2026 and folded into the USPTO Open
Data Portal; this project uses the archived final release
(2024-12-31), mirrored on Zenodo:
[10.5281/zenodo.15783125](https://doi.org/10.5281/zenodo.15783125).
Underlying data are US government work (public domain). The committed
manifest (patent id + label) makes the exact corpus rebuildable:

```
make download   # 2.7 GB from Zenodo, resumable
make dataset    # build data/dataset from the raw tables
```

## License

MIT.
