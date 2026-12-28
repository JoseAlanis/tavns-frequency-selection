.PHONY: all timing qc-export qc-rules forward-model node-assignment pipeline smoke analysis figures table1 test

PY = uv run python
MATLAB = matlab -batch

# ---- inputs from the raw data (`timing` is needed before the pipeline; the other tables are included in inputs/)
timing:                    ## analysis windows of every block from the trigger files
	$(PY) analysis/condition_timing.py
qc-export:                 ## per-window SCI / PSP arrays (MATLAB, QT-NIRS)
	$(MATLAB) "run('matlab/pipeline/qc_export.m')"
qc-rules:                  ## evaluate the quality rule on the exported arrays
	$(PY) analysis/qc_rules.py
forward-model:             ## photon-transport sensitivity of the montage (Cedalion environment, GPU)
	uv run --project forward_model python forward_model/montage_sensitivity.py
node-assignment:           ## channel-to-node table from the forward-model weights
	$(PY) analysis/node_assignment.py

# ---- pipeline (MATLAB) and statistics (Python)
smoke:                     ## two participants per configuration, then the validation checks
	$(PY) analysis/run_variants.py --smoke
	$(PY) analysis/validate_variants.py
pipeline:                  ## every configuration, both groups, assembly and per-configuration statistics
	$(PY) analysis/run_variants.py --workers 4 --alternative
analysis:                  ## the statistics of the manuscript from the assembled FC files
	$(PY) analysis/fc_analysis.py --fc results/pipeline/primary/FC.mat --config primary
	$(PY) analysis/fc_analysis.py --fc results/alternative_pipeline/FC.mat --config alternative_pipeline
	$(PY) analysis/sensitivity_summary.py
	$(PY) analysis/robustness_table.py
	$(PY) analysis/session_change.py
	$(PY) analysis/intensity_covariate.py
	$(PY) analysis/selection_by_group.py
	$(PY) analysis/split_half_reliability.py
	$(PY) analysis/within_network_patterns.py
	$(PY) analysis/hb_coupling.py
	$(PY) analysis/power_sensitivity.py
table1:                    ## Table 1 and Supplementary Tables S1-S2 from the clinical workbooks
	$(PY) tables/make_table1.py
figures:                   ## Figures 2-5 and S1-S7 (results/figures/)
	uv run --project forward_model python forward_model/figS3_renders.py
	$(PY) montage/plot_montage.py
	for f in fig2 fig3 fig4 fig5 figS1 figS2 figS3 figS4 figS5 figS6 figS7; do $(PY) figures/$$f.py || exit $$?; done
test:                      ## unit tests (numerical checks; export-dependent tests skip without results)
	$(PY) -m unittest discover -s analysis/tests -t analysis
all: analysis figures
