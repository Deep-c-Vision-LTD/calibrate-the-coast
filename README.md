# Calibrate the Coast Separately

Code for:

> Hamit Soyel. **Calibrate the Coast Separately: One CFAR Threshold With a 5% Miss Target Misses 10% Near the Coast
> in Sentinel-1 Ship Screening.** Manuscript, 2026.

## The result in one paragraph

A screen looks at a full Sentinel-1 scene first and decides which sub-images a ship detector has to search. We set the
threshold of a constant false-alarm rate (CFAR) screen by the share of sub-images with a ship that it may miss, using
conformal risk control, a published calibration method (Angelopoulos et al., 2024). We test it at locations that did not
set the threshold (50 scenes of xView3-SAR, 16 locations). With a 5% target, one threshold misses 5.1% overall but
**10.3% near the coast** (within 2 km of land). Separate thresholds miss **4.9%** near the coast and **5.0%** in open
sea, and leave 41% of the sub-images to the detector.

What limits this result:

- The target holds over all locations together, not at each one (in each group, half of the locations lie above 5%).
- Near the coast a common nominal setting (false-alarm rate 1e-6) already misses only 5.0%. The gain lies in open sea,
  where our screen keeps 23% of the sub-images instead of 92%, but misses 5.0% instead of 0.4%.
- With thresholds from the 20 development scenes alone, it misses 6.9% in open sea on the 30 test scenes.
- Sub-images whose sea is mostly hidden from the screen (9.2% of all near the coast, 0.8% in open sea) are always kept
  and left out of the miss rates.
- For ships labeled only by hand, the miss rate in open sea is higher (9.4%).
- Near the coast a trained classifier with the same target leaves fewer sub-images to the detector than our screen does.
- The miss rates are measured, not guaranteed: scenes from different places need not be exchangeable.

## Try it without any radar data

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy==2.4.6 scipy==1.17.1 opencv-python==4.13.0.92
python examples/demo_synthetic.py
```

The example makes up 24 small scenes at 12 locations, runs the land mask, the CFAR score, the coast and open-sea
groups and the calibration, and compares one threshold with separate ones (about half a minute). The ships near the land
are drawn fainter on purpose, so its output shows the method and says nothing about real scenes.

## Where to find what

| In the letter | In the code |
|---|---|
| CFAR score, equation (1) | `src/sarscreen/xcfar.py` |
| Land mask from the image; coast and open-sea groups | `src/sarscreen/xmask.py` |
| Threshold for a miss target, equation (2); the stricter calibration of the supplement | `crc` and `ltt` in `src/sarscreen/calibrate.py` |
| One threshold or separate thresholds, set at the other locations | `src/sarscreen/xcalibrate.py` |
| Bootstrap intervals, the five tests, Holm's adjustment | `src/sarscreen/xstats.py`, `src/sarscreen/stats.py` |
| Main check, coastal test, Table I (calibrated thresholds) | `scripts/x_calib.py`, `src/sarscreen/xp2calib.py` |
| Table I (nominal settings), Table II and the four comparisons | `scripts/x_table1.py`, `src/sarscreen/xp2table.py` |
| Detector and learned screens: training | `scripts/x_detector.py`, `scripts/x_scls.py`, `src/sarscreen/xnet.py` |
| Detector and learned screens on the test scenes, with the half-size detector | `scripts/x_phase2.py`, `src/sarscreen/xp2infer.py` |
| Matching, false positives, average precision | `src/sarscreen/xdetect.py`, `src/sarscreen/evaluate.py` |
| Time and operation counts | `scripts/x_timing.py`, `src/sarscreen/xtiming.py` |
| Results by location, region and label source | `scripts/x_secondary.py`, `src/sarscreen/xp2secondary.py` |
| Every fixed number | `src/sarscreen/rule.py`, `rule_v3.py`, `rule_v4.py` |

The code uses its own short names:

| Name in the code | Meaning |
|---|---|
| unit | sub-image of 800 x 800 pixels |
| D, T | the 20 development scenes, the 30 test scenes |
| SMR | miss rate over the sub-images with a ship, always-kept ones left out |
| AK | always kept (the screen can score less than half of the sea) |
| marginal, group-wise | one threshold, separate thresholds |
| E1, H1 | the main check, the coastal test |
| H2 to H5 | the four comparisons on the test scenes |
| rows 1, 2, 3, 4 | plain tiling, full search, full search with detections on land removed, image land mask alone |
| rows 5, 5b, 6 | classifier with 800-pixel input, with 400-pixel input, half-size detector |
| rows 7, 8, 9, 9b | CFAR with a nominal rate, one threshold, separate thresholds, separate thresholds from D alone |
| "Table I" | Table II of the letter |

## What you can and cannot run

- **The method** (`src/sarscreen`) is made of functions on arrays. `examples/demo_synthetic.py` shows how to call them
  on your own planes in dB.
- **The study scripts** (`scripts/x_*.py`) are here as a record of what was run. Except for `x_lists.py`, which only
  turns the download lists of xView3 into a scene list without links, they will not run in this repository: they check
  the hashes of the frozen analysis rule and of the scene list first, and those files are not included.
  Comments that point to `ANALYSIS_RULE_v4.md`, `DEVIATIONS.md`, `INTERFACES.md` or a plan refer to such files.
- **The tests** need the full `requirements.txt`: `python -m pytest`. They use made-up data only. Tests that need
  a file of the study which is not in this repository are skipped; `tests/needs_study_files.txt` lists them.

The files in `src/` and the scripts `x_*.py` are the versions that produced the results, except for two folder paths of
the author's computer, which were replaced by neutral ones (`rule.py` and `lsssdd.py`), and two texts that affect no
number, which were shortened (`xp2report.py` and `x_detector.py`). An earlier plan with another
dataset (LS-SSDD-v1.0) was never carried out; its loader and its fixed numbers stay in `src/` because later modules
import them, and its scripts are left out.

## Data and licence

This repository holds code only. It contains no xView3 data and no files derived from them: no images, crops, masks,
labels, scores, predictions, scene names or network weights. The xView3 experiments were non-commercial research at Queen
Mary University of London, and nothing derived from xView3 is part of any company product.

The scenes are available after registration at https://iuu.xview.us/. xView3-SAR is licensed CC BY-NC-SA 4.0 and contains
modified Copernicus Sentinel data (2020). Please cite Paolo et al., "xView3-SAR: Detecting Dark Fishing Activity Using
Synthetic Aperture Radar Imagery", NeurIPS 2022, https://doi.org/10.52202/068431-2726.

The code is under the MIT licence (`LICENSE`). Ultralytics, which the detector code in `scripts/`, `src/` and
`tests/` imports, is not included and has its own licence (AGPL-3.0). The screen and its calibration do not need it.

Claude (Anthropic) assisted with the code.
