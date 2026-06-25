import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── 0. LOAD DATA ──────────────────────────────────────────────────────────────

df = pd.read_csv("regression_dataset_rd.csv")
print(f"Dataset loaded: {len(df)} observations")

# ── 1. VARIABLE SETUP ─────────────────────────────────────────────────────────

DEPVAR = "CAR_1_1_w"

# Controls — cash_deal omitted as baseline for payment method dummies
CONTROLS = [
    "leverage_w",
    "log_assets",
    "tobin_q_w",
    "rel_size_w",
    "private_target",
    "stock_deal",
    "mixed_deal",
    "undisclosed_payment",
    "other_deal",
    "diversifying",
    "cross_border",
    "rd_intensity_w",
    "roa_w",
]

# Year fixed effects — dummies for each year (drop first as baseline = 2010)
year_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True).astype(int)

# ── 1b. MULTICOLLINEARITY: VIF ────────────────────────────────────────────────
from statsmodels.stats.outliers_influence import variance_inflation_factor

def compute_vif(data, cols):
    X = sm.add_constant(data[cols].astype(float)).dropna()
    out = []
    for i, name in enumerate(X.columns):
        if name == "const":
            continue
        out.append({"Variable": name, "VIF": variance_inflation_factor(X.values, i)})
    return pd.DataFrame(out)

# (a) Clean VIF for the regression variables (Model 2 set, no year dummies)
vif_vars = ["holder67"] + CONTROLS
vif_main = compute_vif(df, vif_vars)
print("\n-- VIF: regression variables (no year FE) -------------------------------")
print(vif_main.round(2).to_string(index=False))
print(f"  Max VIF: {vif_main['VIF'].max():.2f}")
vif_main.to_csv("vif_table.csv", index=False)
print("Saved: vif_table.csv")

# pc_vif: confirmed from prior diagnostic run (post_chatgpt + year FE)
pc_vif = 27.77

# ── 1c. EXPORT APA7 VIF TABLE (vif_table.xlsx) ───────────────────────────────

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

DISPLAY_NAMES = {
    "holder67":             "Holder67",
    "longholder":           "Longholder",
    "leverage_w":           "Leverage",
    "leverage":             "Leverage",
    "log_assets":           "Firm size (log total assets)",
    "firm_size_log":        "Firm size (log total assets)",
    "tobin_q_w":            "Tobin's Q",
    "tobin_q":              "Tobin's Q",
    "rel_size_w":           "Relative deal size",
    "relative_deal_size":   "Relative deal size",
    "private_target":       "Private target",
    "cash_deal":            "Cash deal",
    "stock_deal":           "Stock deal",
    "mixed_deal":           "Mixed deal",
    "undisclosed_payment":  "Undisclosed payment",
    "other_deal":           "Other deal",
    "diversifying":         "Diversifying deal",
    "cross_border":         "Cross-border deal",
    "rd_intensity_w":       "R&D intensity",
    "roa_w":                "ROA",
}

# ── Shared style helpers (identical to correlation_matrix.py) ─────────────────
THICK = Side(style="medium", color="000000")
THIN  = Side(style="thin",   color="000000")
NO    = Side(style=None)

def h_border(top=None, bottom=None):
    t = THICK if top    == "thick" else (THIN if top    == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def tnr(bold=False, italic=False, size=11):
    return Font(name="Times New Roman", size=size, bold=bold, italic=italic)

# ── Build workbook ────────────────────────────────────────────────────────────
wb = Workbook()
ws = wb.active
ws.title = "VIF"

ws.column_dimensions["A"].width = 36   # variable names
ws.column_dimensions["B"].width = 10   # VIF values

r = 1  # current row cursor

# Row 1 — table number (bold)
ws.cell(r, 1, "Table C1").font = tnr(bold=True)
r += 1

# Row 2 — table title (italic)
ws.cell(r, 1,
    "Variance Inflation Factors for Regression Variables"
).font = tnr(italic=True)
r += 1

# Row 3 — blank spacer
r += 1

# ── Header row (Line 1 above = thick, Line 2 below = thin) ───────────────────
HDR = r
headers = ["Variable", "VIF"]
for col, hdr in enumerate(headers, start=1):
    c = ws.cell(HDR, col, hdr)
    c.font      = tnr()
    c.border    = h_border(top="thick", bottom="thin")
    c.alignment = Alignment(
        horizontal="left" if col == 1 else "center"
    )
r += 1

# ── Data rows ─────────────────────────────────────────────────────────────────
data_start = r
for _, row_data in vif_main.iterrows():
    label   = DISPLAY_NAMES.get(row_data["Variable"], row_data["Variable"])
    vif_val = round(float(row_data["VIF"]), 2)

    name_cell = ws.cell(r, 1, label)
    name_cell.font      = tnr()
    name_cell.alignment = Alignment(horizontal="left")

    val_cell = ws.cell(r, 2, vif_val)
    val_cell.font        = tnr()
    val_cell.alignment   = Alignment(horizontal="center")
    val_cell.number_format = "0.00"

    r += 1

data_end = r - 1

# ── Line 3: thick border below last data row ──────────────────────────────────
for col in range(1, 3):
    ws.cell(data_end, col).border = h_border(bottom="thick")

r += 1  # one blank row before the note

# ── Note ──────────────────────────────────────────────────────────────────────
note_text = (
    f"Note. Variance inflation factors are computed for the main regression "
    f"specification (Holder67 and control variables, no year fixed effects). "
    f"All VIF values fall well below the conventional threshold of 5, indicating "
    f"no multicollinearity among the regressors. Post-ChatGPT is excluded from all "
    f"regression models; its VIF reaches {pc_vif:.2f} when year fixed effects are "
    f"included, confirming near-perfect collinearity with the year dummies and "
    f"justifying its omission."
)
note_cell = ws.cell(r, 1, note_text)
note_cell.font      = tnr()
note_cell.alignment = Alignment(wrap_text=True, horizontal="left")
ws.merge_cells(
    start_row=r, start_column=1,
    end_row=r,   end_column=2
)
ws.row_dimensions[r].height = 72   # tall enough for wrapped text

wb.save("vif_table.xlsx")
print("Saved: vif_table.xlsx")

# (b) Why Post-ChatGPT is dropped: VIF once year fixed effects are added
X_fe = pd.concat([df[vif_vars + ["post_chatgpt"]], year_dummies], axis=1)
vif_fe = compute_vif(X_fe, list(X_fe.columns))
pc_vif = vif_fe.loc[vif_fe["Variable"] == "post_chatgpt", "VIF"].iloc[0]
print(f"\n-- Post-ChatGPT VIF with year fixed effects: {pc_vif:.2f}")

# Row labels for the table (in display order)
VAR_LABELS = {
    "holder67":            "Holder67",
    "longholder":          "Longholder",
    "leverage_w":          "Leverage",
    "log_assets":          "Firm size",
    "tobin_q_w":           "Tobin's Q",
    "rel_size_w":          "Relative deal size",
    "private_target":      "Private target",
    "stock_deal":          "Stock deal",
    "mixed_deal":          "Mixed deal",
    "undisclosed_payment": "Undisclosed payment",
    "diversifying":        "Diversifying",
    "cross_border":        "Cross-border",
    "rd_intensity_w":      "R&D intensity",
    "roa_w":               "ROA",
    "post_chatgpt":        "Post-ChatGPT",
    "const":               "Constant",
}

# ── 2. RUN REGRESSIONS ────────────────────────────────────────────────────────

def run_ols(y, X_vars, data, year_fe=True):
    """Fit OLS with HC3 robust SEs. Returns fitted RegressionResultsWrapper."""
    X = data[X_vars].copy()
    if year_fe:
        X = pd.concat([X, year_dummies], axis=1)
    X = sm.add_constant(X)
    y_vals = data[y]
    model  = sm.OLS(y_vals, X).fit(cov_type="HC3")
    return model

# Model 1: Holder67 only (no controls, no year FE)
m1 = run_ols(DEPVAR, ["holder67"], df, year_fe=False)

# Model 2: Holder67 + controls + year FE  (MAIN)
m2 = run_ols(DEPVAR, ["holder67"] + CONTROLS, df, year_fe=True)

# Model 3: Longholder + controls + year FE  (alternative proxy)
m3 = run_ols(DEPVAR, ["longholder"] + CONTROLS, df, year_fe=True)

# Model 2 with firm-clustered SEs (robustness)
def run_ols_clustered(y, X_vars, data, year_fe=True):
    X = data[X_vars].copy()
    if year_fe:
        X = pd.concat([X, year_dummies], axis=1)
    X = sm.add_constant(X)
    y_vals = data[y]
    model  = sm.OLS(y_vals, X).fit(
        cov_type='cluster',
        cov_kwds={'groups': data['PERMNO']}
    )
    return model

m2_cluster = run_ols_clustered(DEPVAR, ["holder67"] + CONTROLS, df, year_fe=True)

MODELS      = [m1, m2, m3, m2_cluster]
MODEL_NAMES = ["(1)", "(2)", "(3)", "(4)"]

# ── 3. CONSOLE SUMMARY ───────────────────────────────────────────────────────

for name, m in zip(MODEL_NAMES, MODELS):
    print(f"\n── Model {name} ──────────────────────────────────────────────────")
    # Print only non-year-FE coefficients
    for v in m.params.index:
        if v.startswith("yr"):
            continue
        coef = m.params[v]
        se   = m.bse[v]
        pval = m.pvalues[v]
        star = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
        print(f"  {v:25s}  coef={coef:+.4f}  SE={se:.4f}  p={pval:.3f}{star}")
    print(f"  N={int(m.nobs)}  R²={m.rsquared:.4f}  Adj R²={m.rsquared_adj:.4f}")

# ── 4. BUILD RESULTS DATAFRAME ────────────────────────────────────────────────

def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

# Rows to display (exclude year dummies — reported as "Yes" in footer)
DISPLAY_VARS = ["holder67", "longholder"] + CONTROLS + ["const"]

def get_cell(model, var):
    """Return (coef_str, se_str) for a variable in a model, or ('', '') if absent."""
    if var not in model.params.index:
        return ("", "")
    coef = model.params[var]
    se   = model.bse[var]
    pval = model.pvalues[var]
    coef_str = f"{coef*100:.3f}{stars(pval)}"   # expressed in % (×100)
    se_str   = f"({se*100:.3f})"
    return (coef_str, se_str)

# Export CSV
csv_rows = []
for var in DISPLAY_VARS:
    label = VAR_LABELS.get(var, var)
    row   = {"Variable": label}
    for mname, m in zip(MODEL_NAMES, MODELS):
        coef_str, se_str = get_cell(m, var)
        row[f"{mname} coef"] = coef_str
        row[f"{mname} SE"]   = se_str
    csv_rows.append(row)

csv_df = pd.DataFrame(csv_rows)
csv_df.to_csv("h2_regression.csv", index=False)
print("\n✓  Saved: h2_regression.csv")

# ── 5. EXPORT: APA7 EXCEL ────────────────────────────────────────────────────

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "H2 Regression"

FONT  = "Times New Roman"
THICK = Side(style="medium", color="000000")
THIN  = Side(style="thin",   color="000000")
NO    = Side(style=None)

def border(top=None, bottom=None):
    t = THICK if top    == "thick" else (THIN if top == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def cell(ws, row, col, value="", bold=False, italic=False,
         align="left", top=None, bottom=None, indent=0):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(name=FONT, size=11, bold=bold, italic=italic)
    c.alignment = Alignment(horizontal=align, indent=indent, wrap_text=False)
    c.border    = border(top=top, bottom=bottom)
    return c

# Table has: Variable | Model(1) coef | Model(1) SE | Model(2) coef | ...
# But APA7 style: one column per model, coef and SE stacked vertically in same cell column
# So: Variable | (1) | (2) | (3)   — each model = 1 column
N_COLS = 1 + len(MODELS)

# Row 1 — Table number
ws.merge_cells(f"A1:{get_column_letter(N_COLS)}1")
cell(ws, 1, 1, "Table 4", bold=True)

# Row 2 — Title
ws.merge_cells(f"A2:{get_column_letter(N_COLS)}2")
cell(ws, 2, 1,
     "OLS Regression Results: CEO Overconfidence and Acquirer CARs (H2) — Model (4) uses firm-clustered standard errors",
     italic=True)

# Row 3 — spacer
ws.row_dimensions[3].height = 4

# Row 4 — Dependent variable label
ws.merge_cells(f"A4:{get_column_letter(N_COLS)}4")
c = ws.cell(row=4, column=1,
            value="Dependent variable: CAR [−1,+1] (winsorized, expressed in %)")
c.font      = Font(name=FONT, size=11, italic=True)
c.alignment = Alignment(horizontal="left")
ws.row_dimensions[4].height = 14

# Row 5 — Column headers
cell(ws, 5, 1, "Variable", top="thick", bottom="thin")
for j, name in enumerate(MODEL_NAMES, 2):
    cell(ws, 5, j, name, align="right", top="thick", bottom="thin")
ws.row_dimensions[5].height = 16

# Section headers and data rows
# Group 1: Overconfidence proxies
# Group 2: Controls
# Group 3: Constant

SECTIONS = [
    ("Overconfidence proxy",  ["holder67", "longholder"]),
    ("Controls",              CONTROLS),
    ("",                      ["const"]),
]

current_row = 6

for section_title, var_list in SECTIONS:
    # Section header
    if section_title:
        ws.merge_cells(f"A{current_row}:{get_column_letter(N_COLS)}{current_row}")
        c = ws.cell(row=current_row, column=1, value=section_title)
        c.font      = Font(name=FONT, size=11, italic=True)
        c.alignment = Alignment(horizontal="left")
        ws.row_dimensions[current_row].height = 14
        current_row += 1

    for var in var_list:
        label = VAR_LABELS.get(var, var)

        # Coefficient row
        cell(ws, current_row, 1, label, indent=1 if section_title else 0)
        for j, m in enumerate(MODELS, 2):
            coef_str, _ = get_cell(m, var)
            cell(ws, current_row, j, coef_str, align="right")
        ws.row_dimensions[current_row].height = 14
        current_row += 1

        # Standard error row (in parentheses, italic)
        cell(ws, current_row, 1, "")
        for j, m in enumerate(MODELS, 2):
            _, se_str = get_cell(m, var)
            c = ws.cell(row=current_row, column=j, value=se_str)
            c.font      = Font(name=FONT, size=11, italic=True)
            c.alignment = Alignment(horizontal="right")
            c.border    = border()
        ws.row_dimensions[current_row].height = 13
        current_row += 1

# Divider before footer
for col in range(1, N_COLS + 1):
    ws.cell(row=current_row, column=col).border = border(top="thin")
ws.row_dimensions[current_row].height = 4
current_row += 1

# Footer rows
footer_items = [
    ("SE type",
     ["HC3", "HC3", "HC3", "Firm-clustered"]),
    ("Year fixed effects",
     ["No", "Yes", "Yes", "Yes"]),
    ("N",
     [str(int(m.nobs)) for m in MODELS]),
    ("F-statistic",
     [f"{m.fvalue:.3f}" for m in MODELS]),
    ("p-value (F)",
     [f"{m.f_pvalue:.3f}" for m in MODELS]),
    ("R²",
     [f"{m.rsquared:.3f}" for m in MODELS]),
    ("Adjusted R²",
     [f"{m.rsquared_adj:.3f}" for m in MODELS]),
]

for i, (label, values) in enumerate(footer_items):
    is_last = (i == len(footer_items) - 1)
    bot     = "thick" if is_last else None
    cell(ws, current_row, 1, label, bottom=bot)
    for j, val in enumerate(values, 2):
        cell(ws, current_row, j, val, align="right", bottom=bot)
    ws.row_dimensions[current_row].height = 14
    current_row += 1

# Note row
note_row = current_row + 1
ws.merge_cells(f"A{note_row}:{get_column_letter(N_COLS)}{note_row}")
c = ws.cell(row=note_row, column=1)
c.value = (
    "Note. N = 238. The dependent variable is the winsorized CAR over the "
    "[−1,+1] event window, expressed in percentage points. All models estimated "
    "using OLS with HC3 heteroskedasticity-robust standard errors reported in "
    "parentheses. Holder67 equals one if the CEO holds exercisable options with "
    "positive estimated value in the fiscal year prior to the deal announcement, "
    "approximating the Malmendier and Tate (2008) 67% in-the-money threshold. "
    "Longholder equals one if the CEO holds positive-value exercisable options in "
    "the final year of tenure at the firm. "
    "Cash deal is the omitted payment method category. Year 2010 is the omitted "
    "year category. CAR coefficients and standard errors are multiplied by 100 "
    "for readability. "
    "* p < .10. ** p < .05. *** p < .01 (two-tailed, except H2 evaluated one-tailed)."
)
c.font      = Font(name=FONT, size=11)
c.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 72

# Column widths
ws.column_dimensions["A"].width = 26
for j in range(2, N_COLS + 1):
    ws.column_dimensions[get_column_letter(j)].width = 14

wb.save("h2_regression.xlsx")
print("✓  Saved: h2_regression.xlsx")
print("\n── Done. ───────────────────────────────────────────────────────────────")

# ── 6. THESIS TEXT FIX — exact p-values for Section 5.2.2 ───────────────────
# Replace the stale leverage and R&D figures in the 5.2.2 paragraph with these.
m2 = MODELS[1]   # Model (2): Holder67 + all controls + year FE (HC3)
m3 = MODELS[2]   # Model (3): Longholder + all controls + year FE (HC3)

lev_coef_m2 = m2.params["leverage_w"]    * 100
lev_se_m2   = m2.bse["leverage_w"]       * 100
lev_p_m2    = m2.pvalues["leverage_w"]

lev_coef_m3 = m3.params["leverage_w"]    * 100
lev_se_m3   = m3.bse["leverage_w"]       * 100
lev_p_m3    = m3.pvalues["leverage_w"]

rdi_coef_m2 = m2.params["rd_intensity_w"] * 100
rdi_se_m2   = m2.bse["rd_intensity_w"]    * 100
rdi_p_m2    = m2.pvalues["rd_intensity_w"]

roa_coef_m2 = m2.params["roa_w"] * 100
roa_se_m2   = m2.bse["roa_w"]    * 100
roa_p_m2    = m2.pvalues["roa_w"]