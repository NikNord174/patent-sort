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
| Y02E | energy: solar, wind, hydrogen, storage | 94,135 |
| Y02T | transport: EVs, engines, aviation | 75,349 |
| Y02D | energy-efficient computing and networks | 52,335 |
| Y02P | clean production: industry, agriculture | 41,425 |
| Y02B | buildings: lighting, heating, appliances | 32,849 |
| Y02A | adaptation to climate change | 30,821 |
| Y02W | waste: recycling, wastewater | 8,700 |
| Y02C | CO2 capture and storage | 2,571 |

338,185 patents granted 2010–2024, imbalance 37:1. Patents carrying
more than one distinct Y02 subclass (14.6%) are dropped — they are
disproportionately the interdisciplinary ones, which is a real
limitation, reported rather than hidden.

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
