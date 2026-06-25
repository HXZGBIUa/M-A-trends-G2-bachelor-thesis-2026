import pandas as pd
import numpy as np
from scipy import stats
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── 0. LOAD DATA ──────────────────────────────────────────────────────────────

df = pd.read_csv("regression_dataset_rd.csv")
print(f"Dataset loaded: {len(df)} observations")

# ── 1. VARIABLE SELECTION & LABELS ───────────────────────────────────────────
# Include all regression variables; exclude year (not a regressor)

VARIABLES = {
    "CAR_1_1_w":           "1. CAR [−1,+1]",
    "CAR_2_2_w":           "2. CAR [−2,+2]",
    "CAR_0_1_w":           "3. CAR [0,+1]",
    "holder67":            "4. Holder67",
    "longholder":          "5. Longholder",
    "leverage_w":          "6. Leverage",
    "log_assets":          "7. Firm size",
    "tobin_q_w":           "8. Tobin's Q",
    "rel_size_w":          "9. Rel. deal size",
    "rd_intensity_w":      "10. R&D intensity",
    "roa_w":               "11. ROA",
    "private_target":      "12. Private target",
    "cash_deal":           "13. Cash deal",
    "stock_deal":          "14. Stock deal",
    "diversifying":        "15. Diversifying",
    "cross_border":        "16. Cross-border",
    "post_chatgpt":        "17. Post-ChatGPT",
}

# Keep only columns present in the dataframe
VARIABLES = {k: v for k, v in VARIABLES.items() if k in df.columns}
cols  = list(VARIABLES.keys())
labels = list(VARIABLES.values())
n_vars = len(cols)

data = df[cols].dropna()
print(f"Observations used (complete cases): {len(data)}")

# ── 2. COMPUTE CORRELATIONS & P-VALUES ───────────────────────────────────────

corr_matrix = np.zeros((n_vars, n_vars))
pval_matrix = np.ones((n_vars,  n_vars))

for i in range(n_vars):
    for j in range(n_vars):
        if i == j:
            corr_matrix[i, j] = 1.0
            pval_matrix[i, j] = 0.0
        else:
            r, p = stats.pearsonr(data.iloc[:, i], data.iloc[:, j])
            corr_matrix[i, j] = r
            pval_matrix[i, j] = p

def stars(p):
    if p < 0.01:  return "***"
    if p < 0.05:  return "**"
    if p < 0.10:  return "*"
    return ""

# ── 3. BUILD DISPLAY MATRIX ───────────────────────────────────────────────────
# Lower triangle only (standard in finance papers); diagonal = 1; upper = blank

def fmt_cell(r, p, i, j):
    if i == j:
        return "1.000"
    if i < j:
        return ""                                      # upper triangle blank
    s = stars(p)
    return f"{r:.3f}{s}"

display = pd.DataFrame(index=labels, columns=labels, dtype=object)
for i in range(n_vars):
    for j in range(n_vars):
        display.iloc[i, j] = fmt_cell(
            corr_matrix[i, j], pval_matrix[i, j], i, j
        )

# ── 4. PRINT TO CONSOLE ───────────────────────────────────────────────────────

print("\n── Correlation Matrix (lower triangle) ─────────────────────────────────")
# Abbreviated labels for console readability
short = [lbl.split(".")[0] + "." for lbl in labels]
print(pd.DataFrame(corr_matrix.round(3), index=short, columns=short).to_string())

# ── 5. MULTICOLLINEARITY FLAGS ────────────────────────────────────────────────

print("\n── Multicollinearity flags (|r| > 0.50 between non-CAR variables) ───────")
flag_found = False
for i in range(3, n_vars):          # skip CAR rows
    for j in range(3, i):
        r = corr_matrix[i, j]
        if abs(r) > 0.50:
            print(f"  ⚠  {labels[i]}  ×  {labels[j]}:  r = {r:.3f}  p = {pval_matrix[i,j]:.4f}")
            flag_found = True
if not flag_found:
    print("  No correlations above 0.50 — no multicollinearity concern.")

# ── 6. EXPORT: CSV (raw correlations) ────────────────────────────────────────

raw_df = pd.DataFrame(corr_matrix.round(4), index=labels, columns=labels)
raw_df.to_csv("correlation_matrix.csv")
print("\n✓  Saved: correlation_matrix.csv")

# ── 7. EXPORT: APA7 EXCEL ────────────────────────────────────────────────────

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Correlation Matrix"

# APA7 border style — three horizontal lines only, no verticals
THICK  = Side(style="medium", color="000000")
THIN   = Side(style="thin",   color="000000")
NO     = Side(style=None)

def h_border(top=None, bottom=None):
    t = THICK if top    == "thick" else (THIN if top    == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

# Row 1 — Table number (bold)
ws.merge_cells(f"A1:{get_column_letter(n_vars + 1)}1")
c = ws["A1"]
c.value     = "Table 2"
c.font      = Font(bold=True, size=11, name="Times New Roman")
c.alignment = Alignment(horizontal="left")

# Row 2 — Table title (italic)
ws.merge_cells(f"A2:{get_column_letter(n_vars + 1)}2")
c = ws["A2"]
c.value     = "Pearson Correlation Matrix"
c.font      = Font(italic=True, size=11, name="Times New Roman")
c.alignment = Alignment(horizontal="left")

# Row 3 — blank spacer
ws.row_dimensions[3].height = 6

# Row 4 — column headers (numbers only, e.g. "1", "2", ...)
# APA7: columns labelled with numbers, variable names in the row stub
header_row = 4
ws.cell(row=header_row, column=1, value="Variable").font = Font(
    bold=False, size=10, name="Times New Roman")
ws.cell(row=header_row, column=1).border    = h_border(top="thick")
ws.cell(row=header_row, column=1).alignment = Alignment(horizontal="left")

for j in range(n_vars):
    num = str(j + 1)
    c = ws.cell(row=header_row, column=j + 2, value=num)
    c.font      = Font(size=10, name="Times New Roman")
    c.alignment = Alignment(horizontal="right")
    c.border    = h_border(top="thick")

# Row 5 — thin line under headers
# (handled by bottom border on header row)
for col in range(1, n_vars + 2):
    ws.cell(row=header_row, column=col).border = Border(
        left=NO, right=NO,
        top=THICK, bottom=THIN
    )

# Data rows
for i in range(n_vars):
    row = header_row + 1 + i
    is_last = (i == n_vars - 1)

    # Variable name stub
    c = ws.cell(row=row, column=1, value=labels[i])
    c.font      = Font(size=10, name="Times New Roman")
    c.alignment = Alignment(horizontal="left")
    c.border    = h_border(bottom="thick" if is_last else None)

    # Correlation values
    for j in range(n_vars):
        val = display.iloc[i, j]
        c   = ws.cell(row=row, column=j + 2, value=val)
        c.font      = Font(size=10, name="Times New Roman")
        c.alignment = Alignment(horizontal="right")
        c.border    = h_border(bottom="thick" if is_last else None)

# Note row
note_row = header_row + n_vars + 2
ws.merge_cells(f"A{note_row}:{get_column_letter(n_vars + 1)}{note_row}")
c = ws[f"A{note_row}"]
c.value = (
    "Note. N = 238. Lower triangle reports Pearson correlation coefficients. "
    "Upper triangle is left blank. "
    "* p < .10. ** p < .05. *** p < .01."
)
c.font      = Font(size=10, name="Times New Roman")
c.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 30

# Column widths
ws.column_dimensions["A"].width = 22
for j in range(1, n_vars + 1):
    ws.column_dimensions[get_column_letter(j + 1)].width = 8

wb.save("correlation_matrix.xlsx")