import pandas as pd
import numpy as np
from scipy import stats
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── 0. LOAD DATA ──────────────────────────────────────────────────────────────
df = pd.read_csv("regression_dataset_rd.csv")

# ── 1. VARIABLE ORDERING & LABELS (main table = final values) ─────────────────
VARIABLES = {
    "CAR_1_1_w": "CAR [-1,+1]",
    "CAR_2_2_w": "CAR [-2,+2]",
    "CAR_0_1_w": "CAR [0,+1]",
    "holder67": "Holder67",
    "longholder": "Longholder",
    "leverage_w": "Leverage",
    "log_assets": "Firm size (log assets)",
    "tobin_q_w": "Tobin's Q",
    "rel_size_w": "Relative deal size",
    "rd_intensity_w": "R&D intensity",
    "roa_w": "ROA",
    "private_target": "Private target",
    "cash_deal": "Cash deal",
    "stock_deal": "Stock deal",
    "mixed_deal": "Mixed deal",
    "undisclosed_payment": "Undisclosed payment",
    "diversifying": "Diversifying",
    "cross_border": "Cross-border",
    "post_chatgpt": "Post-ChatGPT",
}
VARIABLES = {k: v for k, v in VARIABLES.items() if k in df.columns}

CAR_VARS = {"CAR_1_1_w", "CAR_2_2_w", "CAR_0_1_w"}
DUMMY_VARS = {"holder67", "longholder", "private_target", "cash_deal",
              "stock_deal", "mixed_deal", "undisclosed_payment",
              "diversifying", "cross_border", "post_chatgpt"}
# Continuous variables that receive a Jarque-Bera normality test in the main table
CONTINUOUS_VARS = {"CAR_1_1_w", "CAR_2_2_w", "CAR_0_1_w",
                   "leverage_w", "log_assets", "tobin_q_w", "rel_size_w",
                   "rd_intensity_w", "roa_w"}

PANELS = {
    "Panel A: Dependent Variables": ["CAR_1_1_w", "CAR_2_2_w", "CAR_0_1_w"],
    "Panel B: Overconfidence Proxies": ["holder67", "longholder"],
    "Panel C: Continuous Controls": ["leverage_w", "log_assets", "tobin_q_w", "rel_size_w", "rd_intensity_w", "roa_w"],
    "Panel D: Deal Characteristics": ["private_target", "cash_deal", "stock_deal",
                                      "mixed_deal", "undisclosed_payment",
                                      "diversifying", "cross_border", "post_chatgpt"],
}

# ── 2. COMPUTE STATISTICS ─────────────────────────────────────────────────────
def jarque_bera(series):
    """Return (JB statistic, p-value). NaN if too few obs or constant."""
    s = series.dropna()
    if len(s) < 8 or s.nunique() < 2:
        return np.nan, np.nan
    jb, p = stats.jarque_bera(s)
    return float(jb), float(p)

def compute_stats(series):
    s = series.dropna()
    jb, jb_p = jarque_bera(series)
    return {
        "N": int(len(s)),
        "Mean": s.mean(),
        "Median": s.median(),
        "SD": s.std(ddof=1),
        "Min": s.min(),
        "Max": s.max(),
        "Skewness": stats.skew(s),
        "Kurtosis": stats.kurtosis(s),     # Fisher (excess) kurtosis: normal = 0
        "JB": jb,
        "JB_p": jb_p,
    }

STAT_COLS = ["N", "Mean", "Median", "SD", "Min", "Max",
             "Skewness", "Kurtosis", "Jarque-Bera"]

def stars(p):
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""

def fmt_jb(jb):
    """Compact JB formatting: thousands separator for large stats."""
    if pd.isna(jb):
        return "-"
    if jb >= 1000:
        return f"{jb:,.0f}"
    return f"{jb:.2f}"

def fmt_val(col, s, var_key):
    """Format one statistic for the main table."""
    if col == "N":
        return str(int(s["N"]))
    if col == "Jarque-Bera":
        if var_key not in CONTINUOUS_VARS or pd.isna(s["JB"]):
            return "-"
        return f"{fmt_jb(s['JB'])}{stars(s['JB_p'])}"
    val = s[col]
    if col in ("Skewness", "Kurtosis"):
        return f"{val:.3f}"
    if var_key in CAR_VARS:
        return f"{val * 100:.3f}%"
    if var_key in DUMMY_VARS and col in ("Mean", "Median"):
        return f"{val * 100:.1f}%"
    return f"{val:.3f}"

# Print main table to terminal
print("\n-- Descriptive Statistics (main, final values) --------------------------")
rows = []
for key, label in VARIABLES.items():
    s = compute_stats(df[key])
    row = {"Variable": label}
    for col in STAT_COLS:
        row[col] = fmt_val(col, s, key)
    rows.append(row)
print(pd.DataFrame(rows).set_index("Variable").to_string())

# ── 3. RAW vs MANIPULATED COMPARISON (continuous variables only) ──────────────
# (raw_col, final_col, label, treatment)
COMPARISON = [
    ("CAR_1_1", "CAR_1_1_w", "CAR [-1,+1]", "Winsorized"),
    ("CAR_2_2", "CAR_2_2_w", "CAR [-2,+2]", "Winsorized"),
    ("CAR_0_1", "CAR_0_1_w", "CAR [0,+1]", "Winsorized"),
    ("leverage", "leverage_w", "Leverage", "Winsorized"),
    ("at", "log_assets", "Firm size", "Log"),     # raw = total assets, final = ln(assets)
    ("tobin_q", "tobin_q_w", "Tobin's Q", "Winsorized"),
    ("rel_size", "rel_size_w", "Relative deal size", "Winsorized"),
    ("rd_intensity", "rd_intensity_w", "R&D intensity", "Winsorized"),
    ("roa", "roa_w", "ROA", "Winsorized"),
]
COMPARISON = [c for c in COMPARISON if c[0] in df.columns and c[1] in df.columns]

def shape_stats(series):
    s = series.dropna()
    jb, jb_p = jarque_bera(series)
    return {
        "Skewness": stats.skew(s),
        "Kurtosis": stats.kurtosis(s),
        "JB": jb,
        "JB_p": jb_p,
    }

print("\n-- Distribution shape: raw vs. treated ----------------------------------")
comp_rows = []
for raw_col, fin_col, label, treat in COMPARISON:
    r = shape_stats(df[raw_col])
    f = shape_stats(df[fin_col])
    comp_rows.append({
        "Variable": label,
        "Treatment": treat,
        "Skew (raw)": r["Skewness"], "Kurt (raw)": r["Kurtosis"],
        "JB (raw)": r["JB"], "JB_p (raw)": r["JB_p"],
        "Skew (after)": f["Skewness"], "Kurt (after)": f["Kurtosis"],
        "JB (after)": f["JB"], "JB_p (after)": f["JB_p"],
    })
comp_df = pd.DataFrame(comp_rows)
_disp = comp_df.copy()
for c in ["Skew (raw)", "Kurt (raw)", "Skew (after)", "Kurt (after)"]:
    _disp[c] = _disp[c].map(lambda v: f"{v:.3f}")
for c in ["JB (raw)", "JB (after)"]:
    _disp[c] = comp_df[c].map(fmt_jb)
print(_disp[["Variable", "Treatment", "Skew (raw)", "Kurt (raw)", "JB (raw)",
             "Skew (after)", "Kurt (after)", "JB (after)"]].to_string(index=False))

# ── 3b. RAW MIN / MAX (verify extreme values before treatment) ────────────────
print("\n-- Raw min / max before treatment ---------------------------------------")
for raw_col, _, label, _ in COMPARISON:
    s = df[raw_col].dropna()
    if raw_col.startswith("CAR"):
        print(f"  {label:20s}: min = {s.min()*100:.3f}%   max = {s.max()*100:.3f}%")
    else:
        print(f"  {label:20s}: min = {s.min():,.3f}   max = {s.max():,.3f}")

# ── 4. EXPORT: CSV ────────────────────────────────────────────────────────────
raw_rows = []
for key, label in VARIABLES.items():
    row = {"Variable": label}
    row.update(compute_stats(df[key]))
    raw_rows.append(row)
pd.DataFrame(raw_rows).set_index("Variable").to_csv("descriptive_stats.csv")
comp_df.to_csv("normality_comparison.csv", index=False)
print("\nSaved: descriptive_stats.csv, normality_comparison.csv")

# ── 5. EXPORT: APA7 EXCEL ────────────────────────────────────────────────────
FONT = "Times New Roman"
THICK = Side(style="medium", color="000000")
THIN = Side(style="thin", color="000000")
NO = Side(style=None)

def border(top=None, bottom=None):
    t = THICK if top == "thick" else (THIN if top == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def cell(ws, row, col, value="", bold=False, italic=False,
         align="left", top=None, bottom=None, indent=0):
    c = ws.cell(row=row, column=col, value=value)
    c.font = Font(name=FONT, size=11, bold=bold, italic=italic)
    c.alignment = Alignment(horizontal=align, indent=indent, wrap_text=False)
    c.border = border(top=top, bottom=bottom)
    return c

wb = openpyxl.Workbook()

# ===== SHEET 1: MAIN TABLE 3 =====================================================
ws = wb.active
ws.title = "Table 3 Descriptive Stats"
N_COLS = 1 + len(STAT_COLS)

ws.merge_cells(f"A1:{get_column_letter(N_COLS)}1")
cell(ws, 1, 1, "Table 3", bold=True)
ws.merge_cells(f"A2:{get_column_letter(N_COLS)}2")
cell(ws, 2, 1, "Descriptive Statistics", italic=True)
ws.row_dimensions[3].height = 4

header_labels = ["Variable"] + STAT_COLS
for j, h in enumerate(header_labels, 1):
    cell(ws, 4, j, h, align="left" if j == 1 else "right",
         top="thick", bottom="thin")
ws.row_dimensions[4].height = 16

current_row = 5
all_panel_vars = [v for vlist in PANELS.values() for v in vlist]
last_var = all_panel_vars[-1]
for panel_title, var_list in PANELS.items():
    ws.merge_cells(f"A{current_row}:{get_column_letter(N_COLS)}{current_row}")
    c = ws.cell(row=current_row, column=1, value=panel_title)
    c.font = Font(name=FONT, size=11, italic=True)
    c.alignment = Alignment(horizontal="left")
    c.border = border()
    ws.row_dimensions[current_row].height = 15
    current_row += 1
    for var_key in var_list:
        if var_key not in VARIABLES:
            continue
        label = VARIABLES[var_key]
        s = compute_stats(df[var_key])
        is_last = (var_key == last_var)
        bot = "thick" if is_last else None
        cell(ws, current_row, 1, label, align="left", indent=1, bottom=bot)
        for j, col_name in enumerate(STAT_COLS, 2):
            cell(ws, current_row, j, fmt_val(col_name, s, var_key),
                 align="right", bottom=bot)
        ws.row_dimensions[current_row].height = 15
        current_row += 1

note_row = current_row + 1
ws.merge_cells(f"A{note_row}:{get_column_letter(N_COLS)}{note_row}")
c = ws.cell(row=note_row, column=1)
c.value = (
    "Note. N = 238. CARs are expressed in percentage terms and estimated using "
    "the market model with estimation window [-250, -11] relative to the "
    "announcement date. Winsorized variables are winsorized at the 1st and 99th "
    "percentiles. For dummy variables, Mean and Median are reported as the "
    "proportion of the sample equal to one. Kurtosis is excess kurtosis (Fisher's "
    "definition), where a normal distribution equals 0. Jarque-Bera is the "
    "Jarque-Bera test statistic for the joint null of zero skewness and zero "
    "excess kurtosis; it is reported for continuous variables only, as the test "
    "is not meaningful for binary variables (shown as -). Post-ChatGPT is "
    "included for descriptive purposes and is excluded from the regression "
    "models due to near-perfect collinearity with the year fixed effects "
    "(VIF = 27.84). * p < .10. ** p < .05. *** p < .01."
)
c.font = Font(name=FONT, size=11)
c.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 78

ws.column_dimensions["A"].width = 26
stat_widths = [6, 10, 10, 10, 10, 10, 11, 11, 13]
for j, w in enumerate(stat_widths, 2):
    ws.column_dimensions[get_column_letter(j)].width = w

# ===== SHEET 2: RAW vs TREATED COMPARISON =======================================
ws2 = wb.create_sheet("Distribution Shape")
# Columns: Variable | Treatment | Skew | Kurt | JB (raw) | Skew | Kurt | JB (after)
C_COLS = 8

ws2.merge_cells(f"A1:{get_column_letter(C_COLS)}1")
c = ws2.cell(row=1, column=1, value="Table 3 (Panel E)")
c.font = Font(name=FONT, size=11, bold=True)
ws2.merge_cells(f"A2:{get_column_letter(C_COLS)}2")
c = ws2.cell(row=2, column=1,
             value="Distribution Shape Before and After Outlier Treatment")
c.font = Font(name=FONT, size=11, italic=True)
ws2.row_dimensions[3].height = 4

# Grouped sub-headers: Raw (cols C-E), After treatment (cols F-H)
ws2.merge_cells("C4:E4")
g = ws2.cell(row=4, column=3, value="Raw")
g.font = Font(name=FONT, size=11, italic=True)
g.alignment = Alignment(horizontal="center")
g.border = Border(left=NO, right=NO, top=NO, bottom=THIN)
ws2.merge_cells("F4:H4")
g = ws2.cell(row=4, column=6, value="After treatment")
g.font = Font(name=FONT, size=11, italic=True)
g.alignment = Alignment(horizontal="center")
g.border = Border(left=NO, right=NO, top=NO, bottom=THIN)
ws2.row_dimensions[4].height = 14

comp_headers = ["Variable", "Treatment", "Skewness", "Kurtosis", "Jarque-Bera",
                "Skewness", "Kurtosis", "Jarque-Bera"]
for j, h in enumerate(comp_headers, 1):
    cell(ws2, 5, j, h, align="left" if j <= 2 else "right",
         top="thick", bottom="thin")
ws2.row_dimensions[5].height = 16

r = 6
for i, (_, row) in enumerate(comp_df.iterrows()):
    is_last = (i == len(comp_df) - 1)
    bot = "thick" if is_last else None
    cell(ws2, r, 1, row["Variable"], align="left", bottom=bot)
    cell(ws2, r, 2, row["Treatment"], align="left", bottom=bot)
    cell(ws2, r, 3, f"{row['Skew (raw)']:.3f}", align="right", bottom=bot)
    cell(ws2, r, 4, f"{row['Kurt (raw)']:.3f}", align="right", bottom=bot)
    cell(ws2, r, 5, f"{fmt_jb(row['JB (raw)'])}{stars(row['JB_p (raw)'])}",
         align="right", bottom=bot)
    cell(ws2, r, 6, f"{row['Skew (after)']:.3f}", align="right", bottom=bot)
    cell(ws2, r, 7, f"{row['Kurt (after)']:.3f}", align="right", bottom=bot)
    cell(ws2, r, 8, f"{fmt_jb(row['JB (after)'])}{stars(row['JB_p (after)'])}",
         align="right", bottom=bot)
    ws2.row_dimensions[r].height = 15
    r += 1

note2 = r + 1
ws2.merge_cells(f"A{note2}:{get_column_letter(C_COLS)}{note2}")
c = ws2.cell(row=note2, column=1)
c.value = (
    "Note. N = 238. The table reports the skewness, excess kurtosis (Fisher's "
    "definition), and Jarque-Bera statistic for each continuous variable before "
    "(Raw) and after outlier treatment. CARs, leverage, Tobin's Q, relative "
    "deal size, R&D intensity, and ROA are winsorized at the 1st and 99th "
    "percentiles. Firm size is the "
    "natural log of total assets; the raw column reports total assets in USD "
    "millions. Jarque-Bera tests the joint null of zero skewness and zero excess "
    "kurtosis. A lower statistic indicates a distribution closer to normal. "
    "* p < .10. ** p < .05. *** p < .01."
)
c.font = Font(name=FONT, size=11)
c.alignment = Alignment(horizontal="left", wrap_text=True)
ws2.row_dimensions[note2].height = 78

ws2.column_dimensions["A"].width = 22
ws2.column_dimensions["B"].width = 13
for col in ["C", "D", "E", "F", "G", "H"]:
    ws2.column_dimensions[col].width = 11

wb.save("descriptive_stats.xlsx")
print("Saved: descriptive_stats.xlsx (2 sheets)")

# ── FIRM-LEVEL DESCRIPTIVE STATS ─────────────────────────────────────────────
print("\n-- Firm-Level Statistics ------------------------------------------------")
firm_counts = df.groupby('PERMNO').size()
print(f"  Unique acquirers: {firm_counts.shape[0]}")
print(f"  Total deals: {len(df)}")
print(f"  Mean deals per firm: {firm_counts.mean():.2f}")
print(f"  Firms with 1 deal: {(firm_counts == 1).sum()} "
      f"({(firm_counts == 1).mean()*100:.1f}%)")
top5 = df.groupby('Company Name (Buyer/Investor)').size().sort_values(ascending=False).head(5)
print("  Top 5 most active acquirers:")
for name, nd in top5.items():
    print(f"    {name}: {nd} deals")
print("\n-- Done. ----------------------------------------------------------------")
