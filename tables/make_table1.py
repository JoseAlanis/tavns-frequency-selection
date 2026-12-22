"""Table 1 (demographics and clinical scores) and Supplementary Tables S1-S2.

Builds one per-participant table from the master sheet data/clinical/DISS_clinical_data.xlsx (totals recomputed from the
items and cross-checked against the item-level assessment workbooks), marks each participant's stage
(enrolled -> recorded -> eligible -> analysed), and writes:

  results/tables/table1_demographics.tex             Table 1: analysed sample, mean +- SD, statistic, p
  results/tables/table_S1_demographics_analysed.tex  analysed sample, full descriptives (mean +- SD, median [IQR], range)
  results/tables/table_S2_demographics_recruited.tex recruited sample (everyone enrolled with assessment data), full descriptives
  results/tables/Table1_Demographics.docx            the three tables as a Word document
  results/tables/participants_clinical_scores.csv    per-participant scores, stimulation intensities, stage flags (participant data,
                                                     read by the analysis scripts; never published)

HAMD-17 is the sum of items 1-17 of the HAMD-24 (the form lists the 17 standard items first; items 18-24 are diurnal
variation, depersonalisation, paranoid, obsessional, helplessness, hopelessness, worthlessness). Age is compared with
Welch's t-test, questionnaire scores with two-sided Mann-Whitney U; sex is reported as counts without a test.

Run from the repository root:  uv run python tables/make_table1.py
"""
import pathlib, re, shutil, subprocess, warnings
import numpy as np, pandas as pd
from scipy import stats
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
CLIN, OUT = ROOT / "data/clinical", ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)

F_MASTER = CLIN / "DISS_clinical_data.xlsx"          # master sheet: one row per enrolled participant (primary source)
F_MDD = CLIN / "Assessment_SUBJECTS_with Dropouts WITHOUT Initials.xlsx"   # item-level assessment workbooks: cross-check only
F_HC = CLIN / "Assessment_HC_with Dropouts WITHOUT Initials.xlsx"
F_INC = CLIN / "Data Inclusion.xlsx"
F_HCINC = CLIN / "HC_Included.xlsx"
F_MDDINC = CLIN / "MDD_Included.xlsx"

SCORES = [("HAMD-24", "HAMD24"), ("HAMD-17", "HAMD17"), ("BDI-II", "BDI"), ("HAMA", "HAMA"), ("PSQI", "PSQI")]

# ----------------------------------------------------------------------------- load
# Source: the master sheet (one row per enrolled participant with item-level scores, per-frequency stimulation
# intensities and the include_analysis flag). Totals are recomputed from the items; the total cells and the item-level
# assessment workbooks serve as cross-checks and every discrepancy is printed.
d = pd.read_excel(F_MASTER, sheet_name="MASTER").rename(columns={"participant_id": "ID"})
d["ID"] = d["ID"].astype(str).str.strip()
assert d["ID"].is_unique and d["ID"].str.match(r"^(D|HC)\d+$").all()

DISCREPANCIES = []
def total(row, cols, total_col, name):
    """Questionnaire total from the item columns; falls back to the total cell when items are incomplete.
    A total without any items is treated as missing (questionnaire not administered)."""
    it = pd.to_numeric(row[cols], errors="coerce"); tot = pd.to_numeric(row[total_col], errors="coerce")
    if it.notna().all():
        if pd.notna(tot) and tot != it.sum():
            DISCREPANCIES.append(f"{row.ID} {name}: total cell {tot:g} vs item sum {it.sum():g} (using item sum)")
        return float(it.sum())
    if it.notna().any():
        DISCREPANCIES.append(f"{row.ID} {name}: {it.notna().sum()}/{len(cols)} items filled, total cell {tot}")
        return float(tot) if pd.notna(tot) else float("nan")
    if pd.notna(tot):
        DISCREPANCIES.append(f"{row.ID} {name}: total cell {tot:g} but no items entered (treated as missing)")
    return float("nan")

HAMD_ITEMS = [f"hamd24_item{i:02d}" for i in range(1, 25)]
BDI_ITEMS = [f"bdi2_item{i:02d}" for i in range(1, 22)]
HAMA_ITEMS = [f"hama_item{i:02d}" for i in range(1, 15)]
PSQI_COMP = ["psqi_quality", "psqi_latency", "psqi_duration", "psqi_efficiency", "psqi_disorder", "psqi_consumption", "psqi_tiredness"]
for cols, hi in [(HAMD_ITEMS, 4), (BDI_ITEMS, 3), (HAMA_ITEMS, 4), (PSQI_COMP, 3)]:
    bad = d[cols].stack()[lambda s: (s < 0) | (s > hi)]
    for (i, c), v in bad.items(): DISCREPANCIES.append(f"{d.ID[i]} {c} = {v:g} out of range 0–{hi}")

rows = []
for _, r in d.iterrows():
    h = pd.to_numeric(r[HAMD_ITEMS], errors="coerce")
    rows.append(dict(
        ID=r.ID, group=r.group, age=float(r.age) if pd.notna(r.age) else np.nan,
        sex={"m": "male", "f": "female", "w": "female"}.get(str(r.gender).strip().lower(), np.nan),
        HAMD24=total(r, HAMD_ITEMS, "hamd24_total", "HAMD-24"),
        HAMD17=h[:17].sum() if h[:17].notna().all() else np.nan,
        BDI=total(r, BDI_ITEMS, "bdi2_total", "BDI-II"),
        HAMA=total(r, HAMA_ITEMS, "hama_total", "HAMA"),
        PSQI=total(r, PSQI_COMP, "psqi_total", "PSQI"),
        height_cm=r.height_cm, weight_kg=r.weight_kg, dropout=int(r.dropout),
        intensity_2Hz_uA=r.threshold_2hz, intensity_10Hz_uA=r.threshold_10hz, intensity_25Hz_uA=r.threshold_25hz, intensity_40Hz_uA=r.threshold_40hz,
        stimulation_order=r.stimulation_order, include_analysis=int(r.include_analysis),
    ))
df = pd.DataFrame(rows)

# Cross-check against the item-level workbooks; prints where the master sheet and the workbooks differ.
def crosscheck_workbooks():
    spec = {"HAMD-24": ("HAMD-24", [f"Item {i}" for i in range(1, 25)], HAMD_ITEMS), "BDI-II": ("BDI-II", [f"Item {i}" for i in range(1, 22)], BDI_ITEMS),
            "HAMA": ("HAMA", [f"Item {i}" for i in range(1, 15)], HAMA_ITEMS),
            "PSQI": ("PSQI", ["Quality", "Latency", "Duration", "Efficiency", "Disorder", "Consumption", "Tiredness"], PSQI_COMP)}
    master = d.set_index("ID")
    for path in (F_MDD, F_HC):
        if not path.exists(): continue
        xl = pd.ExcelFile(path)
        for name, (sheet, book_cols, master_cols) in spec.items():
            s = xl.parse(sheet); s["ID"] = s["ID"].astype(str).str.strip(); s = s[s["ID"].isin(master.index)].set_index("ID")
            for pid in s.index:
                book = pd.to_numeric(s.loc[pid, book_cols], errors="coerce").to_numpy(); main = pd.to_numeric(master.loc[pid, master_cols], errors="coerce").to_numpy()
                diff = [(o, n, c) for o, n, c in zip(book, main, book_cols) if not (pd.isna(o) and pd.isna(n)) and o != n]
                if diff: DISCREPANCIES.append(f"{pid} {name}: master sheet differs from the assessment workbook in " + ", ".join(f"{c} ({o:g}→{n:g})" if pd.notna(o) and pd.notna(n) else f"{c} ({o}→{n})" for o, n, c in diff))
        sd = xl.parse("SOZI-DEM"); sd["ID"] = sd["ID"].astype(str).str.strip(); sd = sd[sd["ID"].isin(master.index)].set_index("ID")
        for pid in sd.index:
            o, n = pd.to_numeric(sd.loc[pid, "Age"], errors="coerce"), master.loc[pid, "age"]
            if not (pd.isna(o) and pd.isna(n)) and o != n: DISCREPANCIES.append(f"{pid} age: assessment workbook {o} → master sheet {n:g}")
crosscheck_workbooks()
for line in DISCREPANCIES: print("CHECK:", line)

# ----------------------------------------------------------------------------- stage flags
# enrolled: every row of the master sheet (a participant who withdrew before any assessment has no data)
# recorded: fNIRS session with data (raw folder present, or listed as recorded in the inclusion sheet)
# eligible: recorded and usable, i.e. not excluded for the inclusion diagnosis at assessment
# analysed: the primary cohort of the fNIRS quality control (inputs/cohort.csv)
def inclusion_sheet(sheet):
    x = pd.ExcelFile(F_INC).parse(sheet, header=None).dropna(how="all").dropna(axis=1, how="all")
    idcol = next(c for c in x.columns if x[c].astype(str).str.strip().str.match(r"^(D|HC)\d+").any())
    cols = list(x.columns); i = cols.index(idcol)
    x = x[cols[i:i + 3]].copy(); x.columns = ["Recorded", "Usable", "Included"]
    x = x[x["Recorded"].astype(str).str.strip().str.match(r"^(D|HC)\d+")]
    x["Recorded"] = x["Recorded"].astype(str).str.strip()
    return x

inc = pd.concat([inclusion_sheet("MDD"), inclusion_sheet("HC")], ignore_index=True)
raw_folders = {p.name for sub in ("MDDs", "HCs") for p in (ROOT / "data/raw" / sub).glob("*") if p.is_dir()} if (ROOT / "data/raw").exists() else set()
recorded = set(inc["Recorded"]) | raw_folders
eligible = set(inc.loc[~inc["Usable"].astype(str).str.upper().str.startswith("NO"), "Recorded"])
# Recordings listed as unusable only because the separate trigger file is missing are usable (the triggers are embedded in
# the recording file); they count as recorded and eligible, and quality control decides about them like for everyone else.
RECORDED_WITHOUT_TRIGGER_FILE = {"HC21"}
eligible |= RECORDED_WITHOUT_TRIGGER_FILE
df["enrolled"] = True
df["recorded"] = df["ID"].isin(recorded)
df["eligible"] = df["ID"].isin(eligible)
# analysed = the primary cohort of the fNIRS quality control; the master sheet's include_analysis flag is the fallback
# when the cohort file is absent, and any difference between the two is printed.
F_COHORT = ROOT / "inputs/cohort.csv"
if F_COHORT.exists():
    cohort = pd.read_csv(F_COHORT); primary = set(cohort.loc[cohort.primary == 1, "ID"])
    df["analysed"] = df["ID"].isin(primary)
    flagged = set(df.loc[df["include_analysis"] == 1, "ID"])
    if flagged != primary: print("CHECK: the master-sheet include_analysis flag differs from the primary cohort:", sorted(flagged ^ primary))
else:
    df["analysed"] = df["include_analysis"] == 1
assert not (df["analysed"] & ~df["eligible"]).any(), "analysed participant not marked eligible"
inc_lists = set()
for f, col in ((F_HCINC, "Subject"), (F_MDDINC, None)):
    if f.exists():
        t = pd.read_excel(f); col = col or t.columns[0]; inc_lists |= set(t[col].astype(str).str.strip())
if inc_lists and inc_lists != set(df.loc[df.analysed, "ID"]):
    print("CHECK: include_analysis differs from the *_Included.xlsx lists:", sorted(inc_lists ^ set(df.loc[df.analysed, "ID"])))

samples = {
    "analysed": df[df["analysed"]],
    "recruited": df,
}
for name, x in samples.items():
    print(f"{name:9s}: MDD n = {(x.group == 'MDD').sum()}, HC n = {(x.group == 'HC').sum()}")

# ----------------------------------------------------------------------------- statistics
def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"

def msd(x): x = x.dropna(); return f"{x.mean():.1f} ± {x.std(ddof=1):.1f}"
def medi(x): x = x.dropna(); return f"{x.median():.0f} [{x.quantile(.25):.0f}, {x.quantile(.75):.0f}]"
def rng(x): x = x.dropna(); return f"{x.min():.0f}–{x.max():.0f}"

def summarise(d, full, scores=SCORES):
    """Rows: (label, MDD, HC, statistic, p). full=True adds median [IQR] and range rows."""
    dm, dh = d[d.group == "MDD"], d[d.group == "HC"]
    nM, nH = len(dm), len(dh)
    rows = []
    def n_note(a, b):
        return ""  # missing data are reported in the table notes, not in the row labels
    a, b = dm.age.dropna(), dh.age.dropna()
    t = stats.ttest_ind(a, b, equal_var=False)
    rows.append((f"Age, years{n_note(len(a), len(b))}", msd(a), msd(b), f"t({t.df:.1f}) = {t.statistic:.2f}", fmt_p(t.pvalue)))
    if full:
        rows += [("   median [IQR]", medi(a), medi(b), "", ""), ("   range", rng(a), rng(b), "", "")]
    sm, shc = dm.sex.dropna(), dh.sex.dropna()
    rows.append((f"Female, n (%){n_note(len(sm), len(shc))}",
                 f"{(sm == 'female').sum()} ({100 * (sm == 'female').mean():.0f}%)",
                 f"{(shc == 'female').sum()} ({100 * (shc == 'female').mean():.0f}%)", "", ""))
    for label, col in scores:
        a, b = dm[col].dropna(), dh[col].dropna()
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append((f"{label}{n_note(len(a), len(b))}", msd(a), msd(b), f"U = {u.statistic:.0f}", fmt_p(u.pvalue)))
        if full:
            rows += [("   median [IQR]", medi(a), medi(b), "", ""), ("   range", rng(a), rng(b), "", "")]
    return rows, nM, nH

def missing_note(d, scores=SCORES):
    def who(miss):
        out = []
        for g, n in sorted(miss.groupby("group").size().items(), key=lambda kv: kv[0] != "MDD"):  # MDD first
            noun = ("MDD participant" if g == "MDD" else "healthy control") + ("s" if n > 1 else "")
            out.append(f"{n} {noun}")
        return " and ".join(out)
    parts = []
    for label, col in [("Age", "age"), ("sex", "sex")] + scores:
        miss = d[d[col].isna()]
        if len(miss):
            parts.append(f"{label} was not available for {who(miss)}")
    if not parts:
        return ""
    text = "; ".join(parts); return text[0].upper() + text[1:] + ". Statistics use the available data."

ABBREV = ("MDD = major depressive disorder; HC = healthy controls; HAMD-24/HAMD-17 = Hamilton Depression Rating Scale, "
          "24- and 17-item versions (HAMD-17 computed as the sum of items 1–17 of the HAMD-24); BDI-II = Beck Depression "
          "Inventory-II; HAMA = Hamilton Anxiety Rating Scale; PSQI = Pittsburgh Sleep Quality Index.")
TESTS = "Age was compared with Welch's t-test and questionnaire scores with two-sided Mann–Whitney U tests."

def flow_note():
    g = df.groupby("group")
    n = {grp: dict(enrolled=len(x), recorded=int(x.recorded.sum()), eligible=int(x.eligible.sum()), analysed=int(x.analysed.sum())) for grp, x in g}
    return (f"Recruited sample: all enrolled participants (MDD n = {n['MDD']['enrolled']}, HC n = {n['HC']['enrolled']}). "
            f"Of these, {n['MDD']['recorded']} MDD and {n['HC']['recorded']} HC completed the fNIRS session (MDD: one withdrew before assessment, "
            f"two could not be included because of problems with fitting the optode cap, one was on current antidepressant medication; "
            f"HC: three recordings from the initial phase were discarded because of an incorrect optode setup), {n['MDD']['eligible']} MDD and "
            f"{n['HC']['eligible']} HC were eligible for analysis (two MDD-route participants had a previous depressive disorder but no current "
            f"episode at assessment), and {n['MDD']['analysed']} per group passed fNIRS quality "
            f"control ({n['MDD']['eligible'] - n['MDD']['analysed']} MDD and {n['HC']['eligible'] - n['HC']['analysed']} HC excluded) and form the analyzed sample.")

# Table 1 reports HAMD-17 only (the HAMD-24 is in Supplementary Table S1); Tables S1-S2 keep both scales.
SCORES_T1 = [s for s in SCORES if s[0] != "HAMD-24"]
ABBREV_T1 = ("MDD = major depressive disorder; HC = healthy controls; HAMD-17 = Hamilton Depression Rating Scale, 17-item "
             "version (sum of items 1–17 of the 24-item form; HAMD-24 in Supplementary Table S1); BDI-II = Beck Depression "
             "Inventory-II; HAMA = Hamilton Anxiety Rating Scale; PSQI = Pittsburgh Sleep Quality Index.")

TABLES = {
    "table1": dict(sample="analysed", full=False, file=OUT / "table1_demographics.tex", label="tab:demographics",
                   caption="Demographic and clinical characteristics of the analyzed sample.", scores=SCORES_T1,
                   notes=["Values are mean ± SD unless stated otherwise.", ABBREV_T1, TESTS]),
    "tableS1": dict(sample="analysed", full=True, file=OUT / "table_S1_demographics_analysed.tex", label="tab:S1",
                    caption="Demographic and clinical characteristics of the analyzed sample, full descriptives.", placement="H",
                    notes=["Values are mean ± SD, median [interquartile range] and range unless stated otherwise.", ABBREV, TESTS]),
    "tableS2": dict(sample="recruited", full=True, file=OUT / "table_S2_demographics_recruited.tex", label="tab:S2",
                    caption="Demographic and clinical characteristics of the recruited sample.", placement="H",
                    notes=["Values are mean ± SD, median [interquartile range] and range unless stated otherwise.", ABBREV, TESTS, flow_note()]),
}

# ----------------------------------------------------------------------------- writers
def tex(s):
    return (str(s).replace("±", r"$\pm$").replace("–", "--").replace("%", r"\%")
            .replace("< 0.001", r"$<$ 0.001").replace("Welch's t-test", r"Welch's $t$-test").replace("Mann--Whitney U", r"Mann--Whitney $U$"))

def tex_stat(s):
    s = str(s)
    if s.startswith("t("): return "$" + s.replace(" = ", " = ").replace("-", "-") + "$"
    if s.startswith("U ="): return "$" + s + "$"
    return s

# threeparttable is optional: without a TeX installation (no kpsewhich on PATH) the tables use the plain layout.
HAS_TPT = shutil.which("kpsewhich") is not None and subprocess.run(["kpsewhich", "threeparttable.sty"], capture_output=True).returncode == 0

def write_tex(spec):
    scores = spec.get("scores", SCORES)
    rows, nM, nH = summarise(samples[spec["sample"]], spec["full"], scores)
    notes = [n for n in spec["notes"] if n] + [missing_note(samples[spec["sample"]], scores)]
    notes = [n for n in notes if n]
    # Caption and notes sit inside threeparttable so both align with the table's left edge; notes run as one flush-left paragraph.
    L = [rf"\begin{{table}}[{spec.get('placement', 't')}]", r"\centering", r"\small"]   # supplementary tables [H] (float package)
    if HAS_TPT: L.append(r"\begin{threeparttable}")
    L += [rf"\caption{{{tex(spec['caption'])}}}", rf"\label{{{spec['label']}}}"]
    L += [r"\begin{tabular}{lcccc}", r"\toprule", rf"& MDD (n = {nM}) & HC (n = {nH}) & Statistic & $p$ \\", r"\midrule"]
    for lab, a, b, st, p in rows:
        lab = (r"\quad " + lab.strip()) if lab.startswith("   ") else lab
        L.append(f"{tex(lab)} & {tex(a)} & {tex(b)} & {tex_stat(st)} & {tex(p)} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if HAS_TPT:
        # every line of the note starts at the table's left edge
        L += [r"\begin{tablenotes}[flushleft]", r"\footnotesize", r"\item \textit{Note.} " + " ".join(tex(n) for n in notes), r"\end{tablenotes}", r"\end{threeparttable}"]
    else:
        L += [r"\par\vspace{0.4em}", r"\begin{minipage}{0.95\linewidth}\footnotesize"] + [tex(n) + r"\par" for n in notes] + [r"\end{minipage}"]
    L.append(r"\end{table}")
    spec["file"].parent.mkdir(parents=True, exist_ok=True)
    spec["file"].write_text("\n".join(L) + "\n")
    print(f"Wrote {spec['file'].relative_to(ROOT)}")
    return rows, nM, nH, notes

def write_docx(results):
    doc = Document(); st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(10)
    for key, (spec, rows, nM, nH, notes) in results.items():
        p = doc.add_paragraph(); r = p.add_run(("Table 1. " if key == "table1" else f"Table {key[5:]}. ") + spec["caption"]); r.bold = True
        t = doc.add_table(rows=1, cols=5); t.style = "Table Grid"
        for j, c in enumerate(["", f"MDD (n = {nM})", f"HC (n = {nH})", "Statistic", "p"]):
            cell = t.rows[0].cells[j]; cell.text = ""; run = cell.paragraphs[0].add_run(c); run.bold = True
        for row in rows:
            cells = t.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = str(v)
                if j > 0: cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        q = doc.add_paragraph(); r0 = q.add_run("Note. "); r0.italic = True; r0.font.size = Pt(8.5); r1 = q.add_run(" ".join(notes)); r1.font.size = Pt(8.5)
        doc.add_paragraph()
    doc.save(OUT / "Table1_Demographics.docx"); print(f"Wrote {(OUT / 'Table1_Demographics.docx').relative_to(ROOT)}")

results = {}
for key, spec in TABLES.items():
    rows, nM, nH, notes = write_tex(spec)
    results[key] = (spec, rows, nM, nH, notes)
write_docx(results)
df.to_csv(OUT / "participants_clinical_scores.csv", index=False)
print(f"Wrote {(OUT / 'participants_clinical_scores.csv').relative_to(ROOT)}")

print("\n=== Table 1 (manuscript) ===")
for r in results["table1"][1]: print(f"{r[0]:<22} {r[1]:>14} {r[2]:>14}   {r[3]:<16} {r[4]}")
print("\n=== Table S2 (recruited), first rows ===")
for r in results["tableS2"][1][:8]: print(f"{r[0]:<26} {r[1]:>14} {r[2]:>14}   {r[3]:<16} {r[4]}")
