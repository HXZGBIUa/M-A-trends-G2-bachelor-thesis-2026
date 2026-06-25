import pandas as pd
import numpy as np
from scipy import stats
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── 0. LOAD DATA ──────────────────────────────────────────────────────────────

df = pd.read_csv("cars.csv")
print(f"Dataset loaded: {len(df)} observations")

WINDOWS = {
    "CAR_1_1": "CAR [−1,+1]",
    "CAR_2_2": "CAR [−2,+2]",
    "CAR_0_1": "CAR [0,+1]",
}

# ── 1. COMPUTE STATISTICS ─────────────────────────────────────────────────────

def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

rows = []
for col, label in WINDOWS.items():
    s = df[col].dropna()
    n = len(s)

    mean   = s.mean()
    median = s.median()
    sd     = s.std(ddof=1)
    pct_pos = (s > 0).mean() * 100

    # Two-sided t-test (H1: CAR ≠ 0)
    t_stat, p_ttest = stats.ttest_1samp(s, popmean=0)

    # Wilcoxon signed-rank test (non-parametric)
    w_stat, p_wilcox = stats.wilcoxon(s)

    rows.append({
        "Window":       label,
        "N":            n,
        "Mean CAR":     mean,
        "Median CAR":   median,
        "Std Dev":      sd,
        "% Positive":   pct_pos,
        "t-statistic":  t_stat,
        "p-value (t)":  p_ttest,
        "Stars (t)":    stars(p_ttest),
        "W-statistic":  w_stat,
        "p-value (W)":  p_wilcox,
        "Stars (W)":    stars(p_wilcox),
    })

results = pd.DataFrame(rows)
print("\n── H1 Results ───────────────────────────────────────────────────────────")
for _, r in results.iterrows():
    print(f"{r['Window']}: mean={r['Mean CAR']*100:.3f}%  "
          f"t={r['t-statistic']:.3f}  p={r['p-value (t)']:.3f}{r['Stars (t)']}")

# ── 2. EXPORT: CSV ────────────────────────────────────────────────────────────

results.to_csv("h1_results.csv", index=False)
print("\n✓  Saved: h1_results.csv")

# ── 3. EXPORT: APA7 EXCEL ────────────────────────────────────────────────────

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "H1 Results"

FONT  = "Times New Roman"
THICK = Side(style="medium", color="000000")
THIN  = Side(style="thin",   color="000000")
NO    = Side(style=None)

def border(top=None, bottom=None):
    t = THICK if top    == "thick" else (THIN if top == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def cell(ws, row, col, value="", bold=False, italic=False,
         align="left", top=None, bottom=None):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(name=FONT, size=11, bold=bold, italic=italic)
    c.alignment = Alignment(horizontal=align)
    c.border    = border(top=top, bottom=bottom)
    return c

# Table columns
# Each window gets: Mean CAR | Median CAR | Std Dev | % Positive | t-stat | p-value | W-stat | p-value(W)
# Plus a stub column for window label

COL_HEADERS = [
    "Event window", "N", "Mean CAR", "Median CAR",
    "Std Dev", "% Positive", "t-statistic", "p-value",
    "W-statistic", "p-value "      # trailing space distinguishes duplicate header
]
N_COLS = len(COL_HEADERS)

# Row 1 — Table number
ws.merge_cells(f"A1:{get_column_letter(N_COLS)}1")
cell(ws, 1, 1, "Table 3", bold=True)

# Row 2 — Title
ws.merge_cells(f"A2:{get_column_letter(N_COLS)}2")
cell(ws, 2, 1,
     "Announcement-Period Abnormal Returns: H1 Results",
     italic=True)

# Row 3 — spacer
ws.row_dimensions[3].height = 4

# Row 4 — sub-header spanning t-test and Wilcoxon groups
# Blank | Blank | ── t-test (parametric) ── | ── Wilcoxon signed-rank ──
ws.merge_cells("A4:F4")
cell(ws, 4, 1, "")

ws.merge_cells("G4:H4")
c = ws.cell(row=4, column=7, value="t-test (parametric)")
c.font      = Font(name=FONT, size=11, italic=True)
c.alignment = Alignment(horizontal="center")
c.border    = Border(left=NO, right=NO, top=NO,
                     bottom=Side(style="thin", color="000000"))

ws.merge_cells("I4:J4")
c = ws.cell(row=4, column=9, value="Wilcoxon signed-rank")
c.font      = Font(name=FONT, size=11, italic=True)
c.alignment = Alignment(horizontal="center")
c.border    = Border(left=NO, right=NO, top=NO,
                     bottom=Side(style="thin", color="000000"))

ws.row_dimensions[4].height = 14

# Row 5 — column headers
for j, h in enumerate(COL_HEADERS, 1):
    cell(ws, 5, j, h,
         align="left" if j == 1 else "right",
         top="thick", bottom="thin")
ws.row_dimensions[5].height = 16

# Data rows
for i, (_, r) in enumerate(results.iterrows()):
    row      = 6 + i
    is_last  = (i == len(results) - 1)
    bot      = "thick" if is_last else None

    mean_fmt   = f"{r['Mean CAR']*100:.3f}%{r['Stars (t)']}"
    median_fmt = f"{r['Median CAR']*100:.3f}%"
    sd_fmt     = f"{r['Std Dev']*100:.3f}%"
    pct_fmt    = f"{r['% Positive']:.1f}%"
    t_fmt      = f"{r['t-statistic']:.3f}"
    pt_fmt     = f"{r['p-value (t)']:.3f}"
    w_fmt      = f"{r['W-statistic']:.0f}"
    pw_fmt     = f"{r['p-value (W)']:.3f}"

    values = [r["Window"], int(r["N"]), mean_fmt, median_fmt,
              sd_fmt, pct_fmt, t_fmt, pt_fmt, w_fmt, pw_fmt]

    for j, val in enumerate(values, 1):
        cell(ws, row, j, val,
             align="left" if j == 1 else "right",
             bottom=bot)
    ws.row_dimensions[row].height = 15

# Note row
note_row = 6 + len(results) + 1
ws.merge_cells(f"A{note_row}:{get_column_letter(N_COLS)}{note_row}")
c = ws.cell(row=note_row, column=1)
c.value = (
    "Note. N = 406. CARs are estimated using the market model with an estimation "
    "window of [−210, −11] relative to the announcement date and the CRSP "
    "value-weighted index as the market proxy. Mean CAR significance is assessed "
    "using a two-sided one-sample t-test against a null of zero (H1: CAR ≠ 0). "
    "The Wilcoxon signed-rank test is a non-parametric robustness check. "
    "% Positive reports the proportion of deals with a positive CAR. "
    "* p < .10. ** p < .05. *** p < .01."
)
c.font      = Font(name=FONT, size=11)
c.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 60

# Column widths
col_widths = [20, 6, 12, 13, 10, 12, 13, 10, 13, 10]
for j, w in enumerate(col_widths, 1):
    ws.column_dimensions[get_column_letter(j)].width = w

wb.save("h1_results.xlsx")