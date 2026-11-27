# Beyond current income: household reliance on earnings and psychological distress around redundancy in a UK longitudinal study

Analysis code for the paper *Beyond current income: household vulnerability to earnings loss and psychological distress around redundancy in a UK longitudinal study* (under review; reference to be added).

The scripts take the Understanding Society files as downloaded from the UK Data Service and produce the main estimates in the paper: the primary stacked difference-in-differences contrast with its bootstrap interval, the interview-timing sensitivity analyses, the screening-positive (GHQ caseness) results, the paired analysis by employment pathway, the split-sample check of the cut-off, and Table 1.

## Data

The data are not in this repository and we are not allowed to redistribute them.

> University of Essex, Institute for Social and Economic Research. *Understanding Society: Waves 1-15, 2009-2024 and Harmonised BHPS: Waves 1-18, 1991-2009.* 21st Edition. UK Data Service, 2026. SN 6614. doi:10.5255/UKDA-SN-6614-22

They are available to registered users of the UK Data Service under the End User Licence. Download the Stata version of SN 6614 and unzip it. The code expects the usual layout:

```
UKDA-6614-stata/stata/stata14_se/ukhls/a_indresp.dta, a_hhresp.dta, ...
UKDA-6614-stata/stata/stata14_se/bhps/ba_indresp.dta, ba_hhresp.dta, bb_jobhist.dta, ...
```

Other editions of the study will give slightly different numbers.

## Running it

Python 3.12 with numpy, pandas, scipy and pyarrow (`pip install -r requirements.txt`; versions we used are listed there).

Tell the scripts where the data are, then run them in order from this folder:

```
export UKHLS_DIR=/path/to/UKDA-6614-stata        # Windows: set UKHLS_DIR=D:\...\UKDA-6614-stata

python 01_extract.py            # stack the wave files (long format)
python 02_job_endings.py        # job endings and reasons from the annual employment history
python 03_person_wave.py        # outcome, covariates, weights, projected shortfall
python 04_stack.py              # stacked sample: events + controls, relative waves -3..+3, clusters
python 05_models.py cal 20000 8       # primary analysis; 20,000 bootstrap draws on 8 processes
python 05_models.py postend 10000 8   # same with the post-end interview rule
python 06_split_sample.py 4     # split-sample check of the 25% cut-off
python 07_descriptives.py       # Table 1 etc.
```

Steps 1-4 take a few minutes. A bootstrap draw takes about a quarter of a second, so 20,000 draws are 10-15 minutes on 8 cores. For a quick look use fewer draws, e.g. `python 05_models.py cal 500 4`; the point estimates do not depend on the number of draws.

Person-level working files are written to `./work` (or `WORK_DIR` if set). **They are derived from the licensed data, so do not share them or commit them.** Only aggregate output goes to `results/`.

## What is where

| file | what it does |
|---|---|
| `config.py` | paths |
| `01_extract.py` | reads the variables we need from `indresp` and `hhresp`, waves 1-15 |
| `02_job_endings.py` | one row per job ending, with the reason (redundancy, dismissal, end of temporary job) and month |
| `03_person_wave.py` | person-wave file; builds the income benchmark and the share of it covered by household income without the worker's own earnings |
| `04_stack.py` | event and control selection for each reporting wave, exposure at two waves before, GHQ-12 at relative waves -3 to +3, employment pathway after the job ended, bootstrap clusters |
| `bhps_frame.py` | BHPS-era records. Not analysed; needed because the bootstrap clusters were defined across both panels (see below) |
| `engine.py` | entropy balancing, the stacked model, paired changes |
| `funcs.py` | risk sets, clusters, small helpers |
| `05_models.py` | point estimates and cluster bootstrap |
| `06_split_sample.py` | repeated split-sample selection and evaluation of the cut-off |
| `07_descriptives.py` | descriptive tables |

`results/` has the output from our own run, so you can compare.

## Reading the output

`results/models_cal.csv` (and `models_postend.csv`) has one row per quantity: `est` is the estimate, `lo`/`hi` the 2.5th and 97.5th percentiles of the bootstrap draws. Keys are `window set | outcome | window | quantity`:

- `main|ghq|acute|diff` — primary contrast: severe shortfall minus smaller/no shortfall, job-ending month and the next five, relative to 13-60 months before (1.45; 0.13 to 2.73)
- `...|comparison`, `...|severe`, `...|all` — the change in each group and overall
- `main|ghq|pre6|diff` etc. — the other windows of figure 1 (`b12` = 7-12 months before, `pre6` = 1-6 months before, `rec` = 6-23 after, `late` = 24-60 after)
- `m0|...` — job-ending month separated from months 1-5; `peri|...` — six months before to five months after as one window
- `case` instead of `ghq` — binary-scored GHQ-12 of 4 or more, in percentage points
- `pair|ghq|gap1|diff` — paired analysis, workers with a recorded gap in paid work: severe minus comparison; `gap0` no recorded gap; `pair|ghq|interaction` the difference between the two
- `pair_m1_5|...` — the same, acute interview after the job-ending month

`share_severe` is the weighted share of events with severe shortfall and `eb_gap` the largest remaining covariate imbalance after weighting (standardised units).

## Things to know

- **Bootstrap clusters.** People are resampled in clusters: records are linked if they belong to the same person or to people who shared a household two waves before the report. The cluster map was built over UKHLS and the BHPS-era records together, because the project originally used both panels, and we kept that map for the paper (24,756 clusters, 20,394 of them with UKHLS records). `bhps_frame.py` reconstructs the BHPS side for this purpose only. Each draw samples 24,756 clusters with replacement and uses the UKHLS records in them.
- **Seeds.** Draw *r* uses `numpy.random.default_rng(910000 + r)`, so intervals are reproducible exactly and a run with fewer draws is the beginning of a longer one. In the paper the paired analysis uses the first 3,000 draws and the `peri` window the first 5,000; `05_models.py` does the same when writing the summary (see `NDRAW`).
- **Balancing weights** are re-estimated in every draw. In roughly 7% of draws at least one stack × shortfall cell does not reach the tolerance (few events in the cell); the last iterate is kept and no draw is dropped.
- **Split-sample check.** One of the 100 half-samples has such a cell too (three severe-shortfall events in one stack). Its estimate can move in the second decimal with the numerical library; the summary (mean 1.05, IQR 0.59-1.54) does not change.
- Month of interview relative to the job ending is `interview year*12 + month - (job-ending year*12 + month)`. Under the `postend` rule an interview at a wave before the one where the redundancy was reported is never counted as after the job ended.
- The supplementary analyses not listed above (alternative estimators, other cut-offs and reference windows, calendar-period alignment, etc.) use the same sample and functions with different options. They are not included here to keep the repository small; ask us if you need them.

## Licence

Code: MIT (see `LICENSE`). The data are subject to the UK Data Service End User Licence.
