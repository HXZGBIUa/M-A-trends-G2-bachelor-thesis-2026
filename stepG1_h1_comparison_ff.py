import pandas as pd
from scipy import stats
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

#  Load both CAR sets
mm = pd.read_csv("../cars.csv")
ff = pd.read_csv("car_ff.csv")

WINDOWS = [
    ("[-1,+1]", "CAR_1_1", "CAR_1_1_ff"),
    ("[-2,+2]", "CAR_2_2", "CAR_2_2_ff"),
    ("[0,+1]",  "CAR_0_1", "CAR_0_1_ff"),
]

def stats_for(series):
    s = series.dropna()
    t, p = stats.ttest_1samp(s, 0)
    return s.mean() * 100, t, p, len(s)   # mean in percentage points

#  Compute + console preview
rows = []
print(f"{'Window':9s} | {'MM mean%':>9s} {'MM t':>7s} {'MM p':>7s} | "
      f"{'FF mean%':>9s} {'FF t':>7s} {'FF p':>7s}")
n_obs = None
for label, mm_col, ff_col in WINDOWS:
    mm_mean, mm_t, mm_p, n_mm = stats_for(mm[mm_col])
    ff_mean, ff_t, ff_p, n_ff = stats_for(ff[ff_col])
    n_obs = n_mm
    rows.append((label, mm_mean, mm_t, mm_p, ff_mean, ff_t, ff_p))
    print(f"{label:9s} | {mm_mean:9.2f} {mm_t:7.3f} {mm_p:7.3f} | "
          f"{ff_mean:9.2f} {ff_t:7.3f} {ff_p:7.3f}")

#  APA7 table
FONT  = "Times New Roman"
THICK = Side(style="medium", color="000000")
THIN  = Side(style="thin",   color="000000")
NO    = Side(style=None)

def border(top=None, bottom=None):
    t = THICK if top == "thick" else (THIN if top == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def style_cell(r, c, value="", bold=False, italic=False, align="center",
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
ws.title = "H1 Comparison"
N_COLS = 7   # window + 3 (market) + 3 (Carhart)

# Row 1 - table number
ws.merge_cells(f"A1:{get_column_letter(N_COLS)}1")
style_cell(1, 1, "Table 5", bold=True, align="left")

# Row 2 - title
ws.merge_cells(f"A2:{get_column_letter(N_COLS)}2")
style_cell(2, 1,
           "H1 Robustness: Acquirer CARs under the Market Model and the "
           "Carhart Four-Factor Model", italic=True, align="left")

# Row 3 - spacer
ws.row_dimensions[3].height = 4

# Row 4
for col in range(1, N_COLS + 1):
    style_cell(4, col, "", top="thick")
ws.cell(4, 2, "Market model")
ws.cell(4, 5, "Carhart four-factor")
ws.merge_cells("B4:D4")
ws.merge_cells("E4:G4")

# Row 5 - sub-headers, thin line below
sub = ["Event window", "Mean CAR (%)", "t", "p", "Mean CAR (%)", "t", "p"]
for col, h in enumerate(sub, 1):
    style_cell(5, col, h, align="left" if col == 1 else "center", bottom="thin")

# Rows 6-8 - data
first_data = 6
for i, (label, mm_mean, mm_t, mm_p, ff_mean, ff_t, ff_p) in enumerate(rows):
    r = first_data + i
    style_cell(r, 1, label, align="left")
    style_cell(r, 2, round(mm_mean, 2), numfmt="0.00")
    style_cell(r, 3, round(mm_t, 3),    numfmt="0.000")
    style_cell(r, 4, round(mm_p, 3),    numfmt="0.000")
    style_cell(r, 5, round(ff_mean, 2), numfmt="0.00")
    style_cell(r, 6, round(ff_t, 3),    numfmt="0.000")
    style_cell(r, 7, round(ff_p, 3),    numfmt="0.000")
last_data = first_data + len(rows) - 1

# Bottom thick line under last data row
for col in range(1, N_COLS + 1):
    ws.cell(last_data, col).border = border(bottom="thick")

# Note
note_row = last_data + 2
ws.merge_cells(f"A{note_row}:{get_column_letter(N_COLS)}{note_row}")
note = ws.cell(note_row, 1,
    f"Note. N = {n_obs} deals. Mean cumulative abnormal returns are expressed in "
    f"percentage points. The t and p values come from two-sided one-sample t-tests "
    f"against zero. The market model regresses daily returns on the CRSP "
    f"value-weighted index; the Carhart model regresses daily excess returns on the "
    f"market, size, value, and momentum factors. Both use the same [-250, -11] "
    f"estimation window and the same deal sample.")
note.font = Font(name=FONT, size=11)
note.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 60

# Column widths
ws.column_dimensions["A"].width = 14
for col in range(2, N_COLS + 1):
    ws.column_dimensions[get_column_letter(col)].width = 12

wb.save("h1_comparison_ff.xlsx")
print("\nSaved: h1_comparison_ff.xlsx")
