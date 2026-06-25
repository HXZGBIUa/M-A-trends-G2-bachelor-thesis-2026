import pandas as pd
import statsmodels.api as sm
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

CONTROLS = [
    "leverage_w", "log_assets", "tobin_q_w", "rel_size_w",
    "private_target", "stock_deal", "mixed_deal",
    "undisclosed_payment", "other_deal", "diversifying", "cross_border",
    "rd_intensity_w", "roa_w",
]

VAR_LABELS = {
    "holder67": "Holder67", "longholder": "Longholder",
    "leverage_w": "Leverage", "log_assets": "Firm size",
    "tobin_q_w": "Tobin's Q", "rel_size_w": "Relative deal size",
    "private_target": "Private target", "stock_deal": "Stock deal",
    "mixed_deal": "Mixed deal", "undisclosed_payment": "Undisclosed payment",
    "other_deal": "Other deal", "diversifying": "Diversifying",
    "cross_border": "Cross-border", "rd_intensity_w": "R&D intensity",
    "roa_w": "ROA",
    "const": "Constant",
}

def run(df, depvar, proxy):
    yd = pd.get_dummies(df["year"], prefix="yr", drop_first=True).astype(int)
    X = pd.concat([df[[proxy] + CONTROLS], yd], axis=1)
    X = sm.add_constant(X)
    return sm.OLS(df[depvar], X).fit(cov_type="HC3")

mm = pd.read_csv("../regression_dataset_rd.csv")
ff = pd.read_csv("regression_dataset_complete_ff.csv")

m_h = run(mm, "CAR_1_1_w",    "holder67")     # market,  Holder67
f_h = run(ff, "CAR_1_1_ff_w", "holder67")     # Carhart, Holder67
m_l = run(mm, "CAR_1_1_w",    "longholder")   # market,  Longholder
f_l = run(ff, "CAR_1_1_ff_w", "longholder")   # Carhart, Longholder

MODELS = [m_h, f_h, m_l, f_l]   # left-to-right column order

def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

def cell_strs(model, var):
    if var not in model.params.index:
        return ("", "")
    coef, se, p = model.params[var], model.bse[var], model.pvalues[var]
    return (f"{coef*100:.3f}{stars(p)}", f"({se*100:.3f})")

# Console preview of the overconfidence + leverage rows
print("Key rows (coef x100, * stars):")
for var in ["holder67", "longholder", "leverage_w", "roa_w"]:
    cells = [cell_strs(m, var)[0] or "-" for m in MODELS]
    print(f"  {VAR_LABELS[var]:20s}  MM/H67={cells[0]:>10s}  FF/H67={cells[1]:>10s}  "
          f"MM/LH={cells[2]:>10s}  FF/LH={cells[3]:>10s}")

# APA7 table
FONT  = "Times New Roman"
THICK = Side(style="medium", color="000000")
THIN  = Side(style="thin",   color="000000")
NO    = Side(style=None)

def border(top=None, bottom=None):
    t = THICK if top == "thick" else (THIN if top == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def sc(r, c, value="", bold=False, italic=False, align="center",
       top=None, bottom=None, indent=0, numfmt=None):
    cell = ws.cell(row=r, column=c, value=value)
    cell.font = Font(name=FONT, size=11, bold=bold, italic=italic)
    cell.alignment = Alignment(horizontal=align, indent=indent, wrap_text=False)
    cell.border = border(top=top, bottom=bottom)
    if numfmt:
        cell.number_format = numfmt
    return cell

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "H2 Comparison"
N_COLS = 5   # variable + 4 model columns

# Row 1 - table number (adjust to your final numbering)
ws.merge_cells(f"A1:{get_column_letter(N_COLS)}1")
sc(1, 1, "Table 6", bold=True, align="left")

# Row 2 - title
ws.merge_cells(f"A2:{get_column_letter(N_COLS)}2")
sc(2, 1, "H2 Robustness: CEO Overconfidence and Acquirer CARs under the Market "
         "Model and the Carhart Four-Factor Model", italic=True, align="left")

# Row 3 - dependent-variable label
ws.merge_cells(f"A3:{get_column_letter(N_COLS)}3")
sc(3, 1, "Dependent variable: CAR [-1,+1] (winsorized, expressed in %)",
   italic=True, align="left")
ws.row_dimensions[3].height = 14

# Row 4 - spacer
ws.row_dimensions[4].height = 4

# Row 5 - proxy group headers (style first, then merge)
for col in range(1, N_COLS + 1):
    sc(5, col, "", top="thick")
ws.cell(5, 2, "Holder67 specification")
ws.cell(5, 4, "Longholder specification")
ws.merge_cells("B5:C5")
ws.merge_cells("D5:E5")

# Row 6 - benchmark sub-headers
sub = ["Variable", "Market", "Carhart", "Market", "Carhart"]
for col, h in enumerate(sub, 1):
    sc(6, col, h, align="left" if col == 1 else "center", bottom="thin")

# Data sections
SECTIONS = [
    ("Overconfidence proxy", ["holder67", "longholder"]),
    ("Controls",             CONTROLS),
    ("",                     ["const"]),
]

r = 7
for title, var_list in SECTIONS:
    if title:
        ws.merge_cells(f"A{r}:{get_column_letter(N_COLS)}{r}")
        sc(r, 1, title, italic=True, align="left")
        ws.row_dimensions[r].height = 14
        r += 1
    for var in var_list:
        label = VAR_LABELS.get(var, var)
        # coefficient row
        sc(r, 1, label, align="left", indent=1 if title else 0)
        for j, m in enumerate(MODELS, 2):
            coef_str, _ = cell_strs(m, var)
            sc(r, j, coef_str, align="center")
        ws.row_dimensions[r].height = 14
        r += 1
        # SE row (italic, parentheses)
        sc(r, 1, "")
        for j, m in enumerate(MODELS, 2):
            _, se_str = cell_strs(m, var)
            sc(r, j, se_str, italic=True, align="center")
        ws.row_dimensions[r].height = 13
        r += 1

# Divider before footer
for col in range(1, N_COLS + 1):
    ws.cell(r, col).border = border(top="thin")
ws.row_dimensions[r].height = 4
r += 1

# Footer
footer = [
    ("Year fixed effects", ["Yes", "Yes", "Yes", "Yes"]),
    ("SE type",            ["HC3", "HC3", "HC3", "HC3"]),
    ("N",                  [str(int(m.nobs)) for m in MODELS]),
    ("R squared",          [f"{m.rsquared:.3f}" for m in MODELS]),
    ("Adjusted R squared", [f"{m.rsquared_adj:.3f}" for m in MODELS]),
]
for i, (label, vals) in enumerate(footer):
    last = (i == len(footer) - 1)
    bot = "thick" if last else None
    sc(r, 1, label, align="left", bottom=bot)
    for j, v in enumerate(vals, 2):
        sc(r, j, v, align="center", bottom=bot)
    ws.row_dimensions[r].height = 14
    r += 1

# Note
note_row = r + 1
ws.merge_cells(f"A{note_row}:{get_column_letter(N_COLS)}{note_row}")
note = ws.cell(note_row, 1,
    f"Note. N = {int(m_h.nobs)}. The dependent variable is the winsorized CAR over "
    f"the [-1,+1] window, expressed in percentage points, computed under the market "
    f"model in the Market columns and under the Carhart four-factor model in the "
    f"Carhart columns. All models include the full control set and year fixed effects "
    f"and use HC3 heteroskedasticity-robust standard errors, reported in parentheses. "
    f"Cash deal is the omitted payment category and 2010 the omitted year. Coefficients "
    f"and standard errors are multiplied by 100 for readability. "
    f"* p < .10. ** p < .05. *** p < .01 (two-tailed, except H2 evaluated one-tailed).")
note.font = Font(name=FONT, size=11)
note.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 86

# Column widths
ws.column_dimensions["A"].width = 22
for col in range(2, N_COLS + 1):
    ws.column_dimensions[get_column_letter(col)].width = 12

wb.save("h2_comparison_ff.xlsx")
print("\nSaved: h2_comparison_ff.xlsx")