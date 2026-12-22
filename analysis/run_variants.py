"""Run the MATLAB pipeline for one or more configurations (both groups in parallel workers), assemble every
configuration and compute its statistics (fc_analysis.py).

Configurations (results/pipeline/<name>/; every one uses the primary cohort unless stated):
  primary              HbO, wavelet scaling removed, short + extracerebral regressors            (the reported analysis)
  scaling_kept         wavelet scaling coefficients kept (slow fluctuations not removed)
  highpass_0.04        scaling kept, explicit 0.04 Hz high-pass before the regression
  highpass_0.01        scaling kept, explicit 0.01 Hz high-pass before the regression
  hbr, hbt             HbR / HbT (HbO + HbR before the regression) in place of HbO
  block_rule_45        block rule relaxed to 45 good long channels; cohort inputs/cohort_relaxed_block_rule.csv
  no_extracerebral     short-separation regressors only
  all_recorded         primary settings on every eligible recorded participant (quality figure; cohort inputs/cohort_all_recorded.csv)
The alternative pipeline (atlas-based channel weights, SCI >= 0.8, regression on region time series) is a separate
MATLAB script: --alternative runs matlab/alternative_pipeline/run_alternative_pipeline.m.

A configuration is checked by the pipeline's provenance record, never inferred from the existence of files: rerunning
with changed settings under the same name stops with pipeline:ConfigurationMismatch.

    uv run python analysis/run_variants.py --smoke               # first HC and first MDD per configuration, names smoke_*
    uv run python analysis/run_variants.py --workers 4 [--configs primary hbr ...] [--alternative]
    uv run python analysis/run_variants.py --assemble-only       # assembly and statistics of existing participant files
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pipeline/runs"
COHORT = ROOT / "inputs/cohort.csv"
BASE = dict(chromophore="hbo", scaling="remove", highpass="", bandpass="", global_reg="1", export=False, block_frac="", cohort=COHORT)
CONFIGS = {
    "primary": dict(BASE, export=True),
    "scaling_kept": dict(BASE, scaling="keep", export=True),
    "highpass_0.04": dict(BASE, scaling="keep", highpass="0.04", export=True),
    "highpass_0.01": dict(BASE, scaling="keep", highpass="0.01"),
    "hbr": dict(BASE, chromophore="hbr", export=True),
    "hbt": dict(BASE, chromophore="hbt", export=True),
    "block_rule_45": dict(BASE, block_frac="0.5", cohort=ROOT / "inputs/cohort_relaxed_block_rule.csv"),
    "no_extracerebral": dict(BASE, global_reg="0", export=True),
    "all_recorded": dict(BASE, cohort=ROOT / "inputs/cohort_all_recorded.csv"),
}
MATLAB_ENV = {"GLIBC_TUNABLES": "glibc.rtld.execstack=2"}     # MATLAB R2020a on recent glibc needs an executable stack for its service bundles


def smoke_ids(cohort_file):
    import pandas as pd
    c = pd.read_csv(cohort_file); c = c[c.primary == 1]
    return ",".join([c[c.group == "HC"].ID.iloc[0], c[c.group == "MDD"].ID.iloc[0]])


def config_env(name, smoke):
    v = CONFIGS[name]
    env = dict(PIPELINE_CONFIG=("smoke_" if smoke else "") + name, PIPELINE_GLOBAL_REG=v["global_reg"], PIPELINE_SS_FALLBACK="extracerebral",
               PIPELINE_COHORT=str(v["cohort"]), PIPELINE_BLOCK_LONG_FRAC=v["block_frac"], PIPELINE_WAVELET_SCALING=v["scaling"],
               PIPELINE_BANDPASS=v["bandpass"], PIPELINE_HIGHPASS=v["highpass"], PIPELINE_CHROMOPHORE=v["chromophore"],
               PIPELINE_SAVE_CHANNELS=str(int(v["export"] or smoke)))
    if smoke:
        env["PIPELINE_IDS"] = smoke_ids(v["cohort"])
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    ap.add_argument("--smoke", action="store_true", help="two participants per configuration, names smoke_*, channel export on")
    ap.add_argument("--assemble-only", action="store_true", help="skip the workers; assemble and analyse existing participant files")
    ap.add_argument("--alternative", action="store_true", help="also run the alternative pipeline (MATLAB)")
    args = ap.parse_args()
    out = OUT / ("smoke" if args.smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    if not COHORT.exists():
        raise FileNotFoundError("inputs/cohort.csv is required")
    status, lock = {}, threading.Lock()

    def update(name, **fields):
        with lock:
            status.setdefault(name, {}).update(fields, updated=datetime.now(timezone.utc).isoformat())
            temp = out / "status.tmp"
            temp.write_text(json.dumps(status, indent=2))
            temp.replace(out / "status.json")
        print(name, fields, flush=True)

    def matlab(name, script, env):
        update(name, state="running")
        logfile = out / f"{name}.log"
        expression = (f"try; maxNumCompThreads(2); run('{script}'); "
                      "disp('JOB_COMPLETE'); catch e; disp(getReport(e)); exit(1); end; exit(0);")
        process_env = {k: v for k, v in os.environ.items() if not k.startswith(("PIPELINE_", "ALT_"))}
        for k, v in MATLAB_ENV.items():
            process_env.setdefault(k, v)
        process_env.update(env)
        with logfile.open("w") as log:
            result = subprocess.run(["matlab", "-batch", expression], cwd=ROOT, env=process_env, stdout=log, stderr=subprocess.STDOUT)
        complete = "JOB_COMPLETE" in logfile.read_text(errors="replace")
        if not complete or result.returncode not in (0, 129, -1):   # the launcher may report SIGHUP after a clean exit
            update(name, state="failed", exit_status=result.returncode, log=str(logfile))
            raise RuntimeError(f"{name} failed; see {logfile}")
        update(name, state="complete", exit_status=result.returncode, log=str(logfile))

    errors = []
    if not args.assemble_only:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = []
            if args.alternative and not args.smoke:
                futures.append(pool.submit(matlab, "alternative_pipeline", "matlab/alternative_pipeline/run_alternative_pipeline.m", {}))
            for name in args.configs:
                if args.smoke:
                    futures.append(pool.submit(matlab, name, "matlab/pipeline/run_pipeline.m", config_env(name, True)))
                else:
                    for group in ("HC", "MDD"):
                        env = config_env(name, False); env["PIPELINE_GROUP"] = group
                        futures.append(pool.submit(matlab, f"{name}_{group}", "matlab/pipeline/run_pipeline.m", env))
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    errors.append(str(exc))
        if errors:
            raise RuntimeError("Worker failures; no assembly performed: " + "; ".join(errors))
    if args.smoke:
        update("smoke", state="complete", note="check the exports with validate_variants.py")
        return
    for name in args.configs:
        env = config_env(name, False); env["PIPELINE_ASSEMBLE_ONLY"] = "1"
        matlab(f"{name}_assemble", "matlab/pipeline/run_pipeline.m", env)
        fc = ROOT / f"results/pipeline/{name}/FC.mat"
        with (out / f"{name}_statistics.log").open("w") as log:
            subprocess.run([sys.executable, str(ROOT / "analysis/fc_analysis.py"), "--fc", str(fc), "--config", name],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        update(f"{name}_statistics", state="complete")
    if args.alternative:
        with (out / "alternative_pipeline_statistics.log").open("w") as log:
            subprocess.run([sys.executable, str(ROOT / "analysis/fc_analysis.py"), "--fc", "results/alternative_pipeline/FC.mat", "--config", "alternative_pipeline"],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    update("pipeline", state="complete")


if __name__ == "__main__":
    main()
