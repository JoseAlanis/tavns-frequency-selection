# Placeholders for modified toolbox functions

The pipelines call modified copies of four functions of the NIRS Brain AnalyzIR toolbox. The toolbox carries no licence
that permits redistributing them, so this folder holds placeholders that stop with an error message when called.

| Placeholder | Create from | Needed by |
|---|---|---|
| `advanced.nirs.modules.ShortDistanceFilter_SA` | `advanced.nirs.modules.ShortDistanceFilter` | main and alternative pipeline |
| `nirs.io.loadNIRx_SA` | `nirs.io.loadNIRx` | alternative pipeline |
| `nirs.io.loadDotNirs_SA` | `nirs.io.loadDotNirs` | alternative pipeline |
| `nirs.util.roiAverage_SA` | `nirs.util.roiAverage` | alternative pipeline |

1. Install the NIRS Brain AnalyzIR toolbox (snapshot of 29 February 2024) and QT-NIRS and add both to the MATLAB path.
2. Copy each toolbox function over its placeholder, rename the function or class to the `_SA` name and apply the
   modification described in `THIRD_PARTY.md`.
3. Add this folder to the MATLAB path: `addpath('matlab/toolbox_placeholders')`.

The pipelines do not add this folder themselves. If the modified functions are already installed elsewhere on the MATLAB
path, leave it off, because a placeholder found first would hide them.

QT-NIRS and the fOLD tables are not included either; `THIRD_PARTY.md` lists their licences, and `analysis/fold_weights.py`
explains where it looks for the fOLD tables. The channel weights derived from them have their own placeholder,
`inputs/aal_channel_weights_template.csv`.
