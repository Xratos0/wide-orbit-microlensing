# Wide-orbit planets in simulated Roman microlensing data

Two classifiers that look for planets in simulated Nancy Grace Roman Space Telescope microlensing light curves, and the
blind tests that measured them. This is the code and data behind the research note *Recovering Wide-orbit Planets and
Flagging Visible Host Stars in Simulated Roman Microlensing Light Curves* (Buğra Ceylan, in preparation).

**All planets here are simulated.** The noise in the main test comes from real Roman observations of the cluster M13. No
planet was found in real data.

*Türkçe: Roman teleskobu için benzetim mikromercek eğrilerinde gezegen arayan iki sınıflandırıcı ve kör testleri. Çalışma
notları (`docs/arastirma`) ve kod içi açıklamalar Türkçedir.*

## The question

A planet far from its star can produce a short event that looks like a free-floating planet.

1. How many of these planets does an automated filter keep?
2. Can it say when the host star is visible in the curve?

## Result (test14, 7000 new events, real Roman noise)

| Fraction flagged as planet candidate | n | Version 2.0 (single classifier) | Version 1.3 (staged classifier) | pyAethra `ffp` label |
|---|---|---|---|---|
| Wide-orbit planet (s ≥ 2.5) | 500 | 0.732 | 0.506 | 0.638 |
| Close planet | 289 | 0.810 | 0.765 | 0.035 |
| Free-floating planet | 298 | 0.520 | 0.430 | 0.711 |
| Single lens (RGES-PIT) | 986 | 0.012 | 0.012 | 0.166 |
| Binary star | 1000 | 0.019 | 0.023 | 0.038 |
| Stellar flare | 500 | 0.010 | 0.010 | 0.142 |

Planets count only if their signal exceeds Δχ² = 160. The `ffp` label of pyAethra means "short event"; it is not meant to
separate planets from other lenses.

### The 12 criteria

They were written and committed before the test ([plan, in Turkish](docs/arastirma/2026-12-27-surum-2-0-plani.md), commit
`666dec6`). The rule was: version 2.0 replaces 1.3 only if all twelve are met. Bounds are those of 95% intervals.

| | Criterion | Result | |
|---|---|---|---|
| 1 | wide planets, 2.0 − 1.3 (massive-companion list included), lower bound ≥ 0.05 | 0.188 (0.146–0.232) | met |
| 2 | wide planets, lower bound ≥ 0.65 | 0.732 (0.691–0.770) | met |
| 3 | close planets, 2.0 − 1.3, lower bound ≥ −0.05 | 0.045 (0.004–0.087) | met |
| 4 | single lenses (RGES-PIT), upper bound ≤ 0.04 | 0.012 (0.006–0.021) | met |
| 5 | single lenses (BinML), upper bound ≤ 0.015 | 0.007 (0.003–0.014) | met |
| 6 | binary stars, upper bound ≤ 0.035 | 0.019 (0.012–0.030) | met |
| 7 | binary sources, upper bound ≤ 0.035 | 0.014 (0.006–0.029) | met |
| 8 | constant stars, upper bound ≤ 0.01 | 0 of 500 (≤ 0.007) | met |
| 9 | each kind of variable or flare, upper bound ≤ 0.035 | highest 0.010 (0.003–0.023) | met |
| 10 | free-floating candidates labelled host-visible, upper bound ≤ 0.10 | 0.026 (0.007–0.065) | met |
| 11 | wide candidates with a visible host labelled so, lower bound ≥ 0.85 | 107 of 108 (0.950–1.000) | met |
| 12 | wide planets, 2.0 − pyAethra `ffp`, lower bound ≥ 0.10 | 0.094 (0.052–0.136) | **not met** |

**Version 1.3 therefore remains the adopted version.** Full table: [result note](docs/arastirma/2026-12-27-surum-2-0-sonuc.md),
raw numbers: `benchmark/microlens_results/test14_result.json`.

## Limits

- A candidate without the host-visible label is not necessarily free-floating: 231 of the 366 recovered wide-orbit planets lack it.
- About 28% of the wide-orbit planet events in the challenge data have a binary source. None were used in training or in this test.
- Many M13 stars appear in both the training noise and the test noise.
- M13 is not a field toward the Galactic bulge.

## Install and use

Python 3.12 or newer.

```bash
pip install -r requirements.txt
python -X utf8 -m astrai.wide.v1_3 --check                            # adopted version: are files and models as frozen?
python -X utf8 -m astrai.wide.v1_3 --parquet FILE --event EVENT_ID    # classify one light curve
python -X utf8 -m astrai.wide.v2_0 --parquet FILE --event EVENT_ID    # the same with version 2.0
```

The parquet file needs the columns `event_id, t, mag, mag_err, band`. Labels are printed in Turkish: `BAĞLI GEZEGEN ADAYI`
(planet candidate, host visible), `GEZEGEN SİNYALİ ADAYI` (planet candidate, host not visible), `ADAY DEĞİL` (not a candidate).

## Reproduce

```bash
python -X utf8 docs/makale/figure1.py       # figure 1 of the note
python -X utf8 -m benchmark.train_v20       # retrain version 2.0 from the feature table and compare it with the frozen model
pip install -r requirements-dev.txt && python -X utf8 -m pytest -q
```

Retraining takes 5 to 15 minutes and starts from the feature table (34,746 light curves, 53 features). On Linux it gave the frozen
model exactly; on Windows (29 December 2026) 120 of the 34,746 labels differed (0.35%) and the thresholds moved from 0.9285 to
0.9296 and from 0.0640 to 0.0682. All published results come from the frozen model, not from a retrained one. The steps from raw light curves to that table are
in `benchmark/v13_study` and `benchmark/v20_study` as a record of what was run; they use temporary paths of the machine they ran
on and do not run as they are. Raw light curves are not included.

| Folder | Content |
|---|---|
| `astrai/wide` | versions 1.0 to 2.0 of the classifier (`astrai` is the name of the project this code was extracted from; the frozen files keep it) |
| `astrai/microlens` | light-curve reading, single-lens fits, features, the first classifier |
| `benchmark` | blind tests, event lists, results, training tables |
| `docs/arastirma` | plans written before each test and the results (Turkish) |
| `docs/commit-map.md` | commit ids cited in the notes, and their ids here |

## Data and licences

Code: MIT ([LICENSE](LICENSE)). Data used, none of it redistributed as raw curves:
[RGES-PIT/MachineLearning](https://huggingface.co/datasets/RGES-PIT/MachineLearning) (CC0),
[RGES-PIT/FalsePositives](https://huggingface.co/datasets/RGES-PIT/FalsePositives) (no licence stated),
BinML (Bhatia 2026, arXiv:2612.04300, MIT) and Roman observations of M13 (program 1055) from MAST. Tools: pyAethra 0.3.0 and
VBMicrolensing. Details: [licence note](docs/arastirma/2026-12-28-lisans-ve-atif.md).

## Use of AI

Claude (Anthropic) was used under the author's direction to write the code, propose and run the analyses, and draft the notes.
