# Third-party software

The code in this repository is released under the BSD 3-Clause licence (see LICENSE). It depends on the
following external software, which is not redistributed here.

## MATLAB toolboxes

| Toolbox | Used for | Licence | Citation |
|---|---|---|---|
| NIRS Brain AnalyzIR toolbox (`nirs-toolbox`, GitHub snapshot of 29 February 2024) | loading NIRx exports, optical density, TDDR, wavelet filtering, modified Beer-Lambert law, QT-NIRS wrapper, AR-IRLS regression, robust correlation | no licence file in the repository | Santosa H, Zhai X, Fishburn F, Huppert T (2018). The NIRS Brain AnalyzIR Toolbox. Algorithms 11(5):73 |
| QT-NIRS | per-window scalp coupling index and peak spectral power | CC BY-NC-SA 4.0 | Montero Hernandez S, Pollonini L (2020). NIRSplot: a tool for quality assessment of fNIRS scans. Optics and the Brain, BM2C.5; Pollonini L, Bortfeld H, Oghalai JS (2016). PHOEBE. Biomedical Optics Express 7(12):5104-5119 |
| fOLD toolbox (fNIRS Optodes' Location Decider) | channel-to-region specificity tables of the AAL atlas (alternative pipeline) | no licence file; the authors ask that the toolbox is not redistributed, so the weights derived from it are not included either | Zimeo Morais GA, Balardin JB, Sato JR (2018). fNIRS Optodes' Location Decider (fOLD). Scientific Reports 8:3341 |

## Python packages (installed from the lock files)

| Package | Used for | Licence |
|---|---|---|
| Cedalion (git, see `forward_model/uv.lock`) | photon-transport forward model on the ICBM152 head, Schaefer parcel sensitivities | MIT |
| Monte Carlo eXtreme (pmcx, through Cedalion) | photon fluence simulation | GPL-3.0 |
| MNE-Python, MNE-NIRS | SNIRF reading, standard montages, fOLD table reader, Figure 1B rendering | BSD-3-Clause |
| NumPy, SciPy, pandas, matplotlib, pyvista, pingouin, statsmodels, python-docx, openpyxl, xlrd | numerics, statistics, figures, tables | BSD / MIT style licences |

## Modified AnalyzIR functions

The MATLAB pipeline calls four functions of the NIRS Brain AnalyzIR toolbox in modified form. Because the toolbox
carries no licence that permits redistribution of modified copies, the modified files are not included here; the
modifications are described so that they can be applied to a copy of the toolbox (snapshot of 29 February 2024).
`matlab/toolbox_placeholders/` holds one placeholder per modified function, at the package path and under the name the
pipelines call; the README there explains how to complete them.

### `advanced.nirs.modules.ShortDistanceFilter_SA` (from `ShortDistanceFilter`)

Principal-component regression of the nuisance channels from the remaining channels by AR-IRLS. Two changes:

1. The number of principal components of the nuisance channels is not fixed (the original keeps a fixed
   maximum of six); instead the components that together explain at least 90 % of the variance of the nuisance
   channels are kept, and their number is written into the `description` field of the returned object as
   "N components".
2. When the data object contains no usable short-separation channel, the long channels are used as the
   regressor set instead of the function failing. (The pipeline in this repository never relies on this
   fallback: it constructs the regressor set itself and marks every block without a good short channel.)

### `nirs.io.loadNIRx_SA` and `nirs.io.loadDotNirs_SA` (from `loadNIRx` and `loadDotNirs`)

Loading of NIRx exports for the alternative pipeline. `loadNIRx_SA` is `loadNIRx` calling `loadDotNirs_SA`
instead of `loadDotNirs`; `loadDotNirs_SA` reads the `.nirs` file of the export and splits the stimulus column
that NIRx Aurora shares between the trigger values 0 and 5 into separate stimulus channels by their order in
time (rest, 40 Hz, rest). The main pipeline uses the unmodified `loadNIRx` and takes the block timing from the
trigger table (`inputs/condition_timing.csv`) instead.

### `nirs.util.roiAverage_SA` (from `roiAverage`)

Weighted averaging of channels into regions for the alternative pipeline, with a weight table (source, detector,
weight, Name) as input. Compared with the original: the per-channel normalisation of the weights is not applied
inside the function (the weight table already carries the intended weights), the source-detector distance check
is skipped for the region rows (which carry no optodes), the region statistics (`beta`, `covb`) are formed from
the weighted channel data directly, and the output regions are not re-sorted.

### Robust correlation

`nirs.math.robust_corrcoef` is used unmodified in MATLAB. `analysis/robust_fc.py` is an independent Python
re-implementation of the same estimator (bisquare-weighted slopes), written for this repository and checked
against the MATLAB output in the test suite.
