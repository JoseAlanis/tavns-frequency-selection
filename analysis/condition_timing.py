"""Reconstruct the analysis window of every condition for every recorded participant.

Inputs : data/raw/{HCs,MDDs}/<ID>/  (NIRx exports: *_lsl.tri, *.snirf, *.nirs, *_config.hdr)
         results/tables/participants_clinical_scores.csv  (eligibility flags; optional)
Outputs: results/timing/condition_timing<tag>.csv        one row per participant x condition
         results/timing/condition_timing_summary<tag>.md

Trigger source, in order of preference: the LSL trigger file (raw codes and sample indices), the SNIRF annotations,
the .nirs s-matrix (codes 0 and 5 share a column there; split by time order).
Codes: 0 = rest (first occurrence RS0, last RS1), 1 = sham, 2/3/4/5 = 2/10/25/40 Hz.

Block rule: a block is the 6 min after its trigger, trimmed by --trim seconds at both ends (the reported analysis uses
10 s, i.e. trigger + 10 s to trigger + 350 s). If RS0 has no trigger, RS0 is the data before the sham trigger, from
--rs0-start seconds after the recording start to --rs0-slack seconds before the sham trigger, capped at the block length.
The shipped table inputs/condition_timing.csv was produced with the defaults below.

Run from the repository root:  uv run python analysis/condition_timing.py [--trim 10 --rs0-start 30 --rs0-slack 30 --tag ""]
"""
import argparse, pathlib, re, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "results/timing"
BLOCK = 360.0
CODE2COND = {1: "Sham", 2: "2Hz", 3: "10Hz", 4: "25Hz", 5: "40Hz"}
ORDER = ["RS0", "Sham", "2Hz", "10Hz", "25Hz", "40Hz", "RS1"]


def sampling_rate(folder):
    hdr = next(iter(folder.glob("*_config.hdr")), None)
    if hdr:
        m = re.search(r"Sampling rate=([\d.]+)", hdr.read_text(errors="ignore"))
        if m: return float(m.group(1))
    return 5.0862630193661795


def recording_length(folder, fs):
    nirs = next(iter(folder.glob("*.nirs")), None)
    if nirs:
        import scipy.io as sio
        t = sio.loadmat(nirs, variable_names=["t"], squeeze_me=True)["t"]; return float(t[-1])
    snirf = next(iter(folder.glob("*.snirf")), None)
    if snirf:
        import mne; mne.set_log_level("ERROR")
        raw = mne.io.read_raw_snirf(snirf, preload=False); return float(raw.times[-1])
    wl1 = next(iter(folder.glob("*.wl1")), None)
    if wl1:
        n = sum(1 for _ in open(wl1, errors="ignore")); return n / fs
    return np.nan


def events(folder, fs):
    """Return (source, [(onset_s, code), ...]) with codes as ints."""
    tri = next(iter(folder.glob("*_lsl.tri")), None)
    if tri:
        ev = []
        for line in tri.read_text().splitlines():
            parts = line.strip().split(";")
            if len(parts) == 3 and parts[1].isdigit():
                ev.append((int(parts[1]) / fs, int(float(parts[2]))))
        return "lsl.tri", sorted(ev)
    snirf = next(iter(folder.glob("*.snirf")), None)
    if snirf:
        import mne; mne.set_log_level("ERROR")
        raw = mne.io.read_raw_snirf(snirf, preload=False)
        ev = [(float(a["onset"]), int(float(a["description"]))) for a in raw.annotations if re.match(r"^\d+(\.0)?$", a["description"])]
        return "snirf", sorted(ev)
    nirs = next(iter(folder.glob("*.nirs")), None)
    if nirs:
        import scipy.io as sio
        m = sio.loadmat(nirs, variable_names=["t", "s"], squeeze_me=True); t, s = m["t"], np.atleast_2d(m["s"])
        if s.shape[0] != len(t): s = s.T
        ev = []
        for c in range(s.shape[1]):
            idx = np.where(s[:, c] != 0)[0]
            if len(idx) == 1 and c < 4:
                ev.append((float(t[idx[0]]), c + 1))
            elif len(idx) >= 2:           # merged 0/5 column: rest, 40 Hz, rest by time order
                codes = [0, 5, 0] if len(idx) == 3 else [5, 0]
                ev += [(float(t[i]), k) for i, k in zip(idx, codes)]
            elif len(idx) == 1:
                ev.append((float(t[idx[0]]), 5))
        return ".nirs", sorted(ev)
    return "none", []


def blocks_for(ev, rec_len, trim=0.0, rs0_start=0.0, rs0_slack=0.0):
    """Map events to analysis windows. Returns dict cond -> (onset, end, rule)."""
    rests = [o for o, c in ev if c == 0]
    sham = next((o for o, c in ev if c == 1), None)
    rule = "6 min from trigger" if trim == 0 else f"trigger + {trim:g} s to trigger + {BLOCK - trim:g} s"
    def win(o): return (o + trim, min(o + BLOCK - trim, rec_len), rule)
    out = {}
    for o, c in ev:
        if c in CODE2COND: out[CODE2COND[c]] = win(o)
    if len(rests) >= 2:
        out["RS0"] = win(rests[0]); out["RS1"] = win(rests[-1])
    elif len(rests) == 1:
        o = rests[0]
        if sham is not None and o < sham: out["RS0"] = win(o)
        else: out["RS1"] = win(o)
    if "RS0" not in out and sham is not None:
        start = rs0_start; end = min(sham - rs0_slack, start + BLOCK - 2 * trim)
        out["RS0"] = (start, end, f"no RS0 trigger: {start:g} s after recording start to {rs0_slack:g} s before sham, capped at 6 min minus trims")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trim", type=float, default=10.0); ap.add_argument("--rs0-start", type=float, default=30.0)
    ap.add_argument("--rs0-slack", type=float, default=30.0); ap.add_argument("--tag", default="")
    A = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    flags = {}
    f = ROOT / "results/tables/participants_clinical_scores.csv"
    if f.exists():
        d = pd.read_csv(f); flags = dict(zip(d.ID, d.eligible))
    rows = []
    for grp, sub in (("HC", "HCs"), ("MDD", "MDDs")):
        for folder in sorted((RAW / sub).iterdir()):
            if not re.match(r"^(HC|D)\d+$", folder.name): continue
            fs = sampling_rate(folder); rec = recording_length(folder, fs); src, ev = events(folder, fs)
            blk = blocks_for(ev, rec, A.trim, A.rs0_start, A.rs0_slack)
            seq = sorted(((v[0], k) for k, v in blk.items()))
            for pos, (onset, cond) in enumerate(seq, 1):
                o, e, rule = blk[cond]
                nxt = seq[pos][0] if pos < len(seq) else np.nan
                rows.append(dict(ID=folder.name, group=grp, eligible=bool(flags.get(folder.name, True)), condition=cond,
                                 order_position=pos, trigger_source=src, onset_s=round(o, 1), end_s=round(e, 1),
                                 duration_used_s=round(e - o, 1), truncated_by_recording_end=(o - A.trim + BLOCK > rec + 0.5) and not rule.startswith("no RS0"),
                                 rule=rule, gap_to_next_onset_s=round(nxt - e, 1) if not np.isnan(nxt) else np.nan,
                                 recording_length_s=round(rec, 1), n_triggers=len(ev)))
            for cond in ORDER:
                if cond not in blk:
                    rows.append(dict(ID=folder.name, group=grp, eligible=bool(flags.get(folder.name, True)), condition=cond,
                                     order_position=np.nan, trigger_source=src, onset_s=np.nan, end_s=np.nan, duration_used_s=np.nan,
                                     truncated_by_recording_end=False, rule="MISSING: no trigger and no rule", gap_to_next_onset_s=np.nan,
                                     recording_length_s=round(rec, 1), n_triggers=len(ev)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"condition_timing{A.tag}.csv", index=False)

    # ---------------- summary
    L = [f"# Condition timing summary{' (' + A.tag.strip('_') + ')' if A.tag else ''}", f"Rule: trim {A.trim:g} s at both ends of triggered blocks; RS0 without trigger from {A.rs0_start:g} s after start to {A.rs0_slack:g} s before sham.", "", f"Participants with a raw folder: {df.ID.nunique()} "
         f"({(df.drop_duplicates('ID').group == 'MDD').sum()} MDD, {(df.drop_duplicates('ID').group == 'HC').sum()} HC).", ""]
    src = df.drop_duplicates("ID").trigger_source.value_counts().to_dict(); L.append(f"Trigger source used: {src}.")
    miss_rs0 = sorted(df[(df.condition == "RS0") & df.rule.str.startswith("no RS0")].ID)
    L.append(f"RS0 without trigger (data before sham used): {miss_rs0}.")
    for _, r in df[(df.condition == "RS0") & df.rule.str.startswith("no RS0")].iterrows():
        L.append(f"  - {r.ID}: RS0 = {r.onset_s:.0f}–{r.end_s:.0f} s ({r.duration_used_s:.0f} s)")
    missing = df[df.rule.str.startswith("MISSING")]
    L.append(f"Conditions with no usable window: {sorted(set(zip(missing.ID, missing.condition))) if len(missing) else 'none'}.")
    trunc = df[df.truncated_by_recording_end]
    L.append(f"Blocks truncated by the end of the recording: " + (", ".join(f"{r.ID} {r.condition} ({r.duration_used_s:.0f} s)" for _, r in trunc.iterrows()) if len(trunc) else "none") + ".")
    g = df.dropna(subset=["gap_to_next_onset_s"]); g = g[g.condition != "RS1"]
    L.append(f"Gap between the end of a block and the next trigger: median {g.gap_to_next_onset_s.median():.0f} s, "
             f"range {g.gap_to_next_onset_s.min():.0f}–{g.gap_to_next_onset_s.max():.0f} s.")
    neg = g[g.gap_to_next_onset_s < 0]
    L.append(f"Blocks where the next trigger came before 6 min had elapsed (overlap): " + (", ".join(f"{r.ID} {r.condition} ({-r.gap_to_next_onset_s:.0f} s short)" for _, r in neg.iterrows()) if len(neg) else "none") + ".")
    long = g[g.gap_to_next_onset_s > 300]
    L.append(f"Gaps longer than 5 min: " + (", ".join(f"{r.ID} after {r.condition} ({r.gap_to_next_onset_s:.0f} s)" for _, r in long.iterrows()) if len(long) else "none") + ".")
    rl = df.drop_duplicates("ID").recording_length_s
    L.append(f"Recording length: median {rl.median()/60:.1f} min, range {rl.min()/60:.1f}–{rl.max()/60:.1f} min.")
    L += ["", "## Active-frequency order per participant", ""]
    for pid, d in df[df.condition.isin(["2Hz", "10Hz", "25Hz", "40Hz"])].dropna(subset=["onset_s"]).groupby("ID"):
        L.append(f"- {pid}: " + " → ".join(d.sort_values("onset_s").condition))
    (OUT / f"condition_timing_summary{A.tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:14]))
    print(f"\nWrote {OUT / ('condition_timing' + A.tag + '.csv')} ({len(df)} rows) and condition_timing_summary{A.tag}.md")


if __name__ == "__main__":
    main()
