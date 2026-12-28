# Input tables

Small tables that the pipeline and the analysis scripts read. They contain no clinical data. Participants are
listed by the codes used in the paper (M = MDD, H = healthy control).

| File | Content | Produced by |
|---|---|---|
| `cohort.csv` | ID, group, primary: the participants of the main pipeline; primary = 1 marks the analysed sample (19 MDD, 19 HC), primary = 0 a participant who passes quality control only when the short-channel requirement is waived | quality control (`analysis/qc_rules.py`, `matlab/pipeline/run_pipeline.m`) |
| `cohort_relaxed_block_rule.csv` | the cohort of the relaxed-block-rule configuration (one further control) | as above with `--block-pass 0.5` |
| `cohort_all_recorded.csv` | every eligible recorded participant, with the primary flag (quality figure) | recruitment and recording records |
| `cohort_alternative_pipeline.csv` | ID, group: the cohort of the alternative pipeline | the alternative pipeline's own quality control |
| `channel_parcel_weights.csv` | forward-model weight of every channel for every Schaefer parcel (specificity x brain sensitivity) | `forward_model/montage_sensitivity.py` (needs the template optode positions and a GPU) |
| `node_assignment.csv` | the exclusive assignment of the long channels to the four DMN nodes with their weights | `analysis/node_assignment.py` from `channel_parcel_weights.csv` |
| `aal_channel_weights_template.csv` | placeholder: the column names of `aal_channel_weights.csv` (see below) | |

## Files that are not included

- `aal_channel_weights.csv`: channel-to-region weights of the AAL atlas for the alternative pipeline. The weights derive
  from the specificity tables of the fOLD toolbox, whose authors ask that it is not redistributed. To run the alternative
  pipeline, obtain the toolbox, fill the columns of `aal_channel_weights_template.csv` and save the table as
  `inputs/aal_channel_weights.csv`, or set `ALT_WEIGHTS` to its path. One row per channel and region (97 channels x 90
  regions): `source` and `detector` (optode numbers), `weight` and `Name` (AAL region in lower case, e.g. `precentral_l`).
  The weights of each region sum to 1 over the channels; regions without channel coverage have empty weights.
  `analysis/fold_weights.py` looks up the fOLD specificity of every channel, from which such weights can be formed.
- `results/tables/participants_clinical_scores.csv`: one row per participant with `ID`, `group`, `age`, `sex`, `HAMD24`,
  `HAMD17`, `BDI`, `HAMA`, `PSQI`, `intensity_2Hz_uA`, `intensity_10Hz_uA`, `intensity_25Hz_uA`, `intensity_40Hz_uA`,
  `stimulation_order` and the stage flags `enrolled`, `recorded`, `eligible`, `analysed`. It is written by
  `tables/make_table1.py` from the clinical workbooks and read by the analysis scripts; it is participant data and is
  not published.
- `results/timing/condition_timing.csv`: the analysis window of every condition of every recorded participant (onset, end,
  trigger source, rule) and the eligibility flag. Written by `analysis/condition_timing.py` from the raw data (`make timing`)
  and read by the pipeline.
- `data/raw/template/`: the export of one recording, read only for the template optode positions, which are the same for all
  participants.
- `data/raw/{HCs,MDDs}/<ID>/`: the NIRx exports of every participant (`.wl1`, `.wl2`, `.snirf`, `.nirs`, `_lsl.tri`,
  `_config.hdr`, `_probeInfo.mat`, `digpts.txt`).
