"""SM.3 — supplementary fitted-parameters table.

Concatenates the per-spectrum *_peak_parameters.csv files (regenerated with the
current pipeline: analytic Voigt/BWF areas, duplicate-voigt fix) into one
supplementary-ready table: per condition, per peak — assignment, centre / FWHM /
area each with 1-sigma, and bound/seed flags. Conditions ordered as the SM.1
panels (a)-(e), plus Unirradiated appended as the reference condition.

Also cross-checks that the R2/RMSE annotated in fig_SM1_curvefits.png (from
make_sm1_curvefits.py, which refits live) match the refreshed
*_fit_statistics.csv on disk.

Run from the repo root: .venv\\Scripts\\python.exe output\\make_sm3_table.py
                        [--out output/submission/Table_SM1.csv]
(--out, C34: write the table to a new filename; the default is unchanged.)
"""
import math
import os
import sys

import pandas as pd

sys.stdout.reconfigure(errors="replace")

OUT = "output"
TABLE = os.path.join(OUT, "sm_fitted_parameters.csv")
if "--out" in sys.argv:
    TABLE = sys.argv[sys.argv.index("--out") + 1]
    os.makedirs(os.path.dirname(TABLE) or ".", exist_ok=True)
# (panel, condition label, per-spectrum file stem) — SM.1 order, reference last
CONDITIONS = [
    ("(a)", "Si 0.25 dpa / 750 °C", "3 Si 750 0.25"),
    ("(b)", "Si 2.5 dpa / 750 °C", "4 Si 750 2.5"),
    ("(c)", "Si 0.25 dpa / 300 °C", "2 Si 300 0.25"),
    ("(d)", "Si 2.5 dpa / 300 °C", "1 Si 300 2.5"),
    ("(e)", "Ne 2.5 dpa / 300 °C", "0 Ne 300 2.5"),
    ("ref", "Unirradiated", "Unirradiated"),
]
KEEP = ["Peak", "Model", "Assignment", "Region (cm⁻¹)",
        "Center (cm⁻¹)", "Center 1σ (cm⁻¹)", "FWHM (cm⁻¹)", "FWHM 1σ (cm⁻¹)",
        "Area", "Area 1σ", "Flags"]

frames = []
for panel, label, stem in CONDITIONS:
    df = pd.read_csv(os.path.join(OUT, f"{stem}_peak_parameters.csv"))
    df = df[KEEP].copy()
    df.insert(0, "Condition", label)
    df.insert(1, "SM.1 panel", panel)
    frames.append(df)

table = pd.concat(frames, ignore_index=True)
table.to_csv(TABLE, index=False, encoding="utf-8-sig")
print(f"[OK] {TABLE}  ({len(table)} peak rows, "
      f"{len(CONDITIONS)} conditions)")


def pm(v, u):
    """The SM table's printed form: u to 2 s.f. if its leading digit is 1,
    else 1 s.f.; v rounded to the same decimal place. A degenerate u (~0 or
    not finite: a pinned or collapsed parameter) prints v alone, 4 s.f."""
    if not math.isfinite(u) or u <= 1e-9 * max(abs(v), 1.0):
        return f"{v:.4g}"
    e = math.floor(math.log10(u))
    sf = 2 if f"{u:e}"[0] == "1" else 1
    place = e - sf + 1                     # decimal exponent of the last digit
    nd = max(0, -place)
    ur = round(u, -place)
    vr = round(v, -place)
    return f"{vr:.{nd}f} ± {ur:.{nd}f}"


if "--out" in sys.argv:
    # C34: the same rows in the SM's printed layout, ready to paste. "*" marks a
    # fit-quality flag, as in the SM. Assignments are the config strings; the
    # SM's footnote marks (†, ‡) are the manuscript's and are not added here.
    fmt = pd.DataFrame({
        "Condition": [f"{c} {p}" if p != "ref" else c
                      for c, p in zip(table["Condition"], table["SM.1 panel"])],
        "#": table["Peak"],
        "Assignment": [a + ("*" if isinstance(f, str) and f.strip() else "")
                       for a, f in zip(table["Assignment"], table["Flags"])],
        "Model": table["Model"],
        "Centre ± 1σ (cm⁻¹)": [pm(v, u) for v, u in
                               zip(table["Center (cm⁻¹)"], table["Center 1σ (cm⁻¹)"])],
        "FWHM ± 1σ (cm⁻¹)": [pm(v, u) for v, u in
                             zip(table["FWHM (cm⁻¹)"], table["FWHM 1σ (cm⁻¹)"])],
        "Area ± 1σ (norm.)": [pm(v, u) for v, u in zip(table["Area"], table["Area 1σ"])],
    })
    p_fmt = os.path.splitext(TABLE)[0] + "_formatted.csv"
    fmt.to_csv(p_fmt, index=False, encoding="utf-8-sig")
    print(f"[OK] {p_fmt}  (SM print layout)")

# --- cross-check: SM.1 annotations vs refreshed fit statistics ---
print("\nPer-region fit statistics (compare with fig_SM1_curvefits.png boxes):")
for panel, label, stem in CONDITIONS:
    fs = pd.read_csv(os.path.join(OUT, f"{stem}_fit_statistics.csv"))
    for _, r in fs.iterrows():
        print(f"  {panel} {label:22s} {r['region']:>12s}:  "
              f"R2 = {r['R2']:.3f}   RMSE = {r['RMSE']:.4f}")
