import pandas as pd
import numpy as np
from scipy import stats
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

MIN_OBS = 100

# 1. Recapture market-model estimation R^2 (mirror step4 estimation only)
deals   = pd.read_excel("../deals_master_final.xlsx")
returns = pd.read_csv("../crsp_returns.csv", parse_dates=["date"])
market  = pd.read_csv("../crsp_market_index.csv", parse_dates=["date"])

deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])
deals["PERMNO"] = deals["PERMNO"].astype(int)

trading_days = sorted(market["date"].unique())
td_index = {d: i for i, d in enumerate(trading_days)}
mkt = market.set_index("date")["vwretd"]

mm_r2, mm_beta = [], []
for _, deal in deals.iterrows():
    ann, permno = deal["Announcement Date"], deal["PERMNO"]
    if pd.isna(ann):
        continue
    if ann in td_index:
        t0 = td_index[ann]
    else:
        fut = [d for d in trading_days if d >= ann]
        if not fut:
            continue
        t0 = td_index[fut[0]]
    est_start, est_end = t0 - 250, t0 - 11
    if est_start < 0:
        continue
    est_dates = trading_days[est_start:est_end + 1]
    firm = returns[returns["permno"] == permno].set_index("date")["ret"]
    if firm.empty:
        continue
    ef = firm.reindex(est_dates).dropna()
    em = mkt.reindex(ef.index).dropna()
    common = ef.index.intersection(em.index)
    if len(common) < MIN_OBS:
        continue
    slope, intercept, rval, _, _ = stats.linregress(
        em.loc[common].values, ef.loc[common].values)
    mm_r2.append(rval ** 2)
    mm_beta.append(slope)

mm_r2_mean   = float(np.mean(mm_r2))
mm_beta_mean = float(np.mean(mm_beta))

# Cross-check the recaptured beta against the stored cars.csv beta
cars = pd.read_csv("../cars.csv")
cars_beta_mean = cars["beta"].mean()
print(f"Market model: N={len(mm_r2)}, mean beta={mm_beta_mean:.4f} "
      f"(cars.csv beta={cars_beta_mean:.4f}), mean R2={mm_r2_mean:.4f}")

# 2. Carhart loadings + R^2
ff = pd.read_csv("car_ff.csv")
ff_mktrf = ff["beta_mktrf"].mean()
ff_smb   = ff["beta_smb"].mean()
ff_hml   = ff["beta_hml"].mean()
ff_umd   = ff["beta_umd"].mean()
ff_r2    = ff["est_r2"].mean()
print(f"Carhart: N={len(ff)}, mktrf={ff_mktrf:.4f}, smb={ff_smb:.4f}, "
      f"hml={ff_hml:.4f}, umd={ff_umd:.4f}, mean R2={ff_r2:.4f}")

# 3. APA7 table
FONT  = "Times New Roman"
THICK = Side(style="medium", color="000000")
THIN  = Side(style="thin",   color="000000")
NO    = Side(style=None)

def border(top=None, bottom=None):
    t = THICK if top == "thick" else (THIN if top == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def sc(r, c, value="", bold=False, italic=False, align="center",
       top=None, bottom=None, numfmt=None):
    cell = ws.cell(row=r, column=c, value=value)
    cell.font = Font(name=FONT, size=11, bold=bold, italic=italic)
    cell.alignment = Alignment(horizontal=align, wrap_text=False)
    cell.border = border(top=top, bottom=bottom)
    if numfmt:
        cell.number_format = numfmt
    return cell

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Loadings and R2"
N_COLS = 3   # factor label + market + Carhart

# Row 1 - table number (adjust to your final numbering)
ws.merge_cells(f"A1:{get_column_letter(N_COLS)}1")
sc(1, 1, "Table 7", bold=True, align="left")

# Row 2 - title
ws.merge_cells(f"A2:{get_column_letter(N_COLS)}2")
sc(2, 1, "Factor Loadings and Estimation Fit: Market Model versus "
         "Carhart Four-Factor Model", italic=True, align="left")

# Row 3 - spacer
ws.row_dimensions[3].height = 4

# Row 4 - header (top thick, bottom thin)
sc(4, 1, "Factor exposure", align="left", top="thick", bottom="thin")
sc(4, 2, "Market model",        align="center", top="thick", bottom="thin")
sc(4, 3, "Carhart four-factor", align="center", top="thick", bottom="thin")

# Rows 5-8 - mean loadings
loading_rows = [
    ("Market (Mkt-RF)", mm_beta_mean, ff_mktrf),
    ("Size (SMB)",      None,         ff_smb),
    ("Value (HML)",     None,         ff_hml),
    ("Momentum (MOM)",  None,         ff_umd),
]
r = 5
for label, mm_val, ff_val in loading_rows:
    sc(r, 1, label, align="left")
    if mm_val is None:
        sc(r, 2, "n.a.", align="center")
    else:
        sc(r, 2, round(mm_val, 3), align="center", numfmt="0.000")
    sc(r, 3, round(ff_val, 3), align="center", numfmt="0.000")
    ws.row_dimensions[r].height = 14
    r += 1

# R-squared row (thin line above to separate fit from loadings; thick below)
sc(r, 1, "Mean estimation R-squared", align="left", top="thin", bottom="thick")
sc(r, 2, round(mm_r2_mean, 3), align="center", top="thin", bottom="thick", numfmt="0.000")
sc(r, 3, round(ff_r2, 3),      align="center", top="thin", bottom="thick", numfmt="0.000")
ws.row_dimensions[r].height = 14
rsq_row = r

# Note
note_row = rsq_row + 2
ws.merge_cells(f"A{note_row}:{get_column_letter(N_COLS)}{note_row}")
note = ws.cell(note_row, 1,
    f"Note. Loadings are cross-sectional means of the estimation-window "
    f"coefficients across N = {len(ff)} deals. The market model includes a single "
    f"market factor, so the size, value, and momentum loadings are not applicable "
    f"(n.a.); its market column reports the mean market beta. The mean estimation "
    f"R-squared is the average within-deal fit over the [-250, -11] window. The "
    f"higher Carhart R-squared reflects the variance explained by the added size, "
    f"value, and momentum factors.")
note.font = Font(name=FONT, size=11)
note.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 72

# Column widths
ws.column_dimensions["A"].width = 22
ws.column_dimensions["B"].width = 14
ws.column_dimensions["C"].width = 16

wb.save("loadings_rsq_ff.xlsx")
print("\nSaved: loadings_rsq_ff.xlsx")
