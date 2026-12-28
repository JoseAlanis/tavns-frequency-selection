# Toward Default Mode Network Connectivity-Guided Frequency Selection for taVNS in Major Depressive Disorder

Analysis code for *Toward Default Mode Network Connectivity-Guided Frequency Selection for taVNS in Major Depressive Disorder*
(Alizadeh, García Alanis et al.).

We recorded functional near-infrared spectroscopy (fNIRS) from 19 adults with major depressive disorder (MDD) and 19 healthy controls (HC) at rest, during sham and
during transcutaneous auricular vagus nerve stimulation (taVNS) at 2, 10, 25 and 40 Hz. The code

1. preprocesses the recordings and computes the connectivity of four default mode network (DMN) nodes per block (MATLAB);
2. measures how far each connectivity pattern is from the mean baseline pattern of the healthy controls;
3. relates this distance to symptom severity and selects each patient's candidate frequency, the one with the smallest
   distance;
4. runs the sensitivity analyses and produces the data figures and tables of the paper (Python).

## Requirements

- **Python 3.13** with [uv](https://docs.astral.sh/uv/): `uv sync` installs the locked environment.
- **MATLAB** (R2020a or later) for the preprocessing, with the NIRS Brain AnalyzIR toolbox (snapshot of 29 February 2024)
  and QT-NIRS.
- **Modified toolbox functions**: not included for licence reasons. `matlab/toolbox_placeholders/` explains how to create
  them.
- **fOLD channel weights**: needed only for the alternative pipeline and not included; see `inputs/README.md`.
- **CUDA GPU**: only for the forward model and Figure S3; own environment in `forward_model/`.

## Data

Participant data are not included. The scripts expect the NIRx exports in `data/raw/{HCs,MDDs}/<ID>/` and the clinical
workbooks in `data/clinical/`. `<ID>` is the participant code used in the paper (M = MDD, H = healthy control).
`inputs/README.md` describes the expected files and the input tables that are included.

Random draws follow the order of the participants in the input tables, so resampled p values and intervals can differ slightly
from those in the paper.

## Usage

Run from the repository root, in this order:

| Command | Does |
|---|---|
| `make table1` | Table 1, Tables S1-S2 and the clinical scores used by the other scripts |
| `make timing` | analysis windows of every block, from the raw recordings |
| `make smoke` | test run with two participants per configuration |
| `make pipeline` | preprocessing and connectivity for every configuration |
| `make analysis` | statistics of the paper and Table S3 |
| `make figures` | Figures 1B, 2-5 and S1-S7 |
| `make test` | unit tests |

Outputs go to `results/`. Without the fOLD weights, run `uv run python analysis/run_variants.py --workers 4` instead of
`make pipeline`, and the scripts of `make analysis` one by one, with `--allow-missing` for `sensitivity_summary.py`; Table S3
(`robustness_table.py`) needs every variant. The `Makefile` also lists the steps that rebuild the tables in `inputs/`.

## Where to find what

| Part of the paper | Script |
|---|---|
| Preprocessing and connectivity (Methods) | `matlab/pipeline/run_pipeline.m` |
| Severity association, candidate frequencies (Results 3.1-3.2) | `analysis/fc_analysis.py`, `analysis/selection_by_group.py` |
| Split-half consistency (Results 3.3) | `analysis/split_half_reliability.py` |
| End-of-session change (Results 3.3.1) | `analysis/session_change.py` |
| Processing variants (Results 3.3.2, Table S3) | `analysis/run_variants.py`, `analysis/sensitivity_summary.py` |
| Other networks, HbO-HbR coupling (Results 3.3.2) | `analysis/within_network_patterns.py`, `analysis/hb_coupling.py` |
| Stimulation intensity (Supplementary Results) | `analysis/intensity_covariate.py` |
| Sample-size sensitivity (Methods 2.1) | `analysis/power_sensitivity.py` |
| Channel weights (Methods) | `forward_model/montage_sensitivity.py`, `analysis/node_assignment.py` |
| Figures and tables | `figures/`, `montage/`, `tables/` |

Each script describes its inputs, outputs and options at the top of the file.

## Credits

The processing steps of the alternative pipeline were written by Sarah Alizadeh; the MATLAB pipeline, the Python analysis
and the figures by José C. García Alanis. `THIRD_PARTY.md` lists the external
software and its licences.

Claude Code (Anthropic) and Codex (OpenAI) were used to help write, review and test the code. The authors reviewed, ran and
tested it. The paper contains the full statement on the use of AI tools.

## Citation and license

Please cite the paper; see `CITATION.cff`. The code is released under the BSD 3-Clause license (`LICENSE`).
