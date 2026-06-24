"""
Robustness Check: Alternative Event Window [-3,+3]
Section 6.2 — Haoyang Wang, 14819996

Inputs  (same folder):
    crsp_returns.csv          daily CRSP returns
    crsp_market_index.csv     CRSP value-weighted market index
    cars.csv                  alpha, beta, est_obs, and main-window CARs per deal
    regression_dataset_rd.csv regression dataset with R&D intensity + ROA controls

Outputs:
    figure_aar_plot.png       Figure 5  – AAR plot
    robust_h1_table.xlsx      Table 10  – H1 results (all windows + [-3,+3])
    robust_h2_table.xlsx      Table 11  – H2 OLS with CAR[-3,+3] as DV
"""

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── 0. LOAD DATA ───────────────────────────────────────────────────────────────

returns  = pd.read_csv("crsp_returns.csv")
mkt      = pd.read_csv("crsp_market_index.csv")
cars_ref = pd.read_csv("cars.csv")
df_reg   = pd.read_csv("regression_dataset_rd.csv")

returns["date"] = pd.to_datetime(returns["date"])
mkt["date"]     = pd.to_datetime(mkt["date"])
cars_ref["Announcement Date"] = pd.to_datetime(cars_ref["Announcement Date"])
df_reg["Announcement Date"]   = pd.to_datetime(df_reg["Announcement Date"])

mkt = mkt.rename(columns={mkt.columns[1]: "mkt_ret"})

print(f"Deals in cars.csv:            {len(cars_ref)}")
print(f"Deals in regression dataset:  {len(df_reg)}")

# ── 1. COMPUTE DAILY ABNORMAL RETURNS (day -10 to +10) ────────────────────────

EVENT_DAYS = range(-10, 11)

ar_rows = []
for _, deal in cars_ref.iterrows():
    permno  = deal["PERMNO"]
    ann_dt  = deal["Announcement Date"]
    alpha   = deal["alpha"]
    beta    = deal["beta"]

    stk = returns[returns["permno"] == permno].copy()
    stk = stk.merge(mkt[["date", "mkt_ret"]], on="date", how="inner")
    stk = stk.sort_values("date").reset_index(drop=True)

    idx0 = stk[stk["date"] == ann_dt].index
    if len(idx0) == 0:
        nearby = stk[stk["date"] >= ann_dt]
        if len(nearby) == 0:
            continue
        idx0 = [nearby.index[0]]
    idx0 = idx0[0]

    for d in EVENT_DAYS:
        pos = idx0 + d
        if pos < 0 or pos >= len(stk):
            continue
        row   = stk.iloc[pos]
        ar    = row["ret"] - (alpha + beta * row["mkt_ret"])
        ar_rows.append({"deal_id": deal["Deal ID"], "event_day": d, "ar": ar})

ar_df = pd.DataFrame(ar_rows)

# ── 2. COMPUTE CAR[-3,+3] PER DEAL ────────────────────────────────────────────

car33_rows = []
for deal_id, grp in ar_df.groupby("deal_id"):
    window = grp[grp["event_day"].between(-3, 3)]
    if len(window) < 5:
        continue
    car33_rows.append({"Deal ID": deal_id, "CAR_3_3": window["ar"].sum()})

car33 = pd.DataFrame(car33_rows)
print(f"\nDeals with CAR[-3,+3]: {len(car33)}")

# ── 3. WINSORIZE CAR[-3,+3] ───────────────────────────────────────────────────

lo, hi  = car33["CAR_3_3"].quantile([0.01, 0.99])
car33["CAR_3_3_w"] = car33["CAR_3_3"].clip(lo, hi)

# ── 4. AAR PLOT (Figure 5) ────────────────────────────────────────────────────

aar_stats = (
    ar_df.groupby("event_day")["ar"]
    .agg(mean="mean", se=lambda x: x.std(ddof=1) / np.sqrt(len(x)))
    .reset_index()
)
aar_stats["ci95"] = 1.96 * aar_stats["se"]

days  = aar_stats["event_day"].values
means = aar_stats["mean"].values * 100
ci95  = aar_stats["ci95"].values * 100

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(days, means, color="steelblue", width=0.7, zorder=3)
ax.errorbar(days, means, yerr=ci95, fmt="none", color="black",
            capsize=3, linewidth=0.8, zorder=4)
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")

ax.set_xlabel("Event day relative to announcement", fontsize=11)
ax.set_ylabel("AAR (%)", fontsize=11)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f%%"))
ax.set_xticks(list(EVENT_DAYS))
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
ax.set_title(
    "Average daily abnormal returns before and after the AI acquisition announcement\n"
    "(the past 10 days and the next 10 days)",
    fontsize=10
)
fig.tight_layout()
fig.savefig("figure_aar_plot.png", dpi=150)
plt.close()
print("\nSaved: figure_aar_plot.png")

# ── 5. H1 TABLE (Table 10) ────────────────────────────────────────────────────

def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

WINDOWS = [
    ("CAR_1_1",  "CAR [−1,+1]"),
    ("CAR_2_2",  "CAR [−2,+2]"),
    ("CAR_0_1",  "CAR [0,+1]"),
]

# Winsorize main-window CARs at 1%/99% (matching robustness check)
cars_w = cars_ref[["Deal ID", "CAR_1_1", "CAR_2_2", "CAR_0_1"]].copy()
for col in ["CAR_1_1", "CAR_2_2", "CAR_0_1"]:
    lo_, hi_ = cars_w[col].quantile([0.01, 0.99])
    cars_w[col] = cars_w[col].clip(lo_, hi_)

h1_rows = []
for col, label in WINDOWS:
    s = cars_w[col].dropna()
    n = len(s)
    mean   = s.mean()
    median = s.median()
    sd     = s.std(ddof=1)
    pct_pos= (s > 0).mean() * 100
    t_stat, p_t = stats.ttest_1samp(s, popmean=0)
    w_stat, p_w = stats.wilcoxon(s)
    h1_rows.append({
        "Window":    label,
        "N":         n,
        "Mean CAR":  mean,
        "Median CAR":median,
        "Std Dev":   sd,
        "% Positive":pct_pos,
        "t-stat":    t_stat,
        "p-val (t)": p_t,
        "Stars (t)": stars(p_t),
        "W-stat":    w_stat,
        "p-val (W)": p_w,
        "Stars (W)": stars(p_w),
    })

# Add [-3,+3]
s33 = car33["CAR_3_3_w"].dropna()
n33 = len(s33)
t33, pt33 = stats.ttest_1samp(s33, popmean=0)
w33, pw33 = stats.wilcoxon(s33)
h1_rows.append({
    "Window":    "CAR [−3,+3]",
    "N":         n33,
    "Mean CAR":  s33.mean(),
    "Median CAR":s33.median(),
    "Std Dev":   s33.std(ddof=1),
    "% Positive":(s33 > 0).mean() * 100,
    "t-stat":    t33,
    "p-val (t)": pt33,
    "Stars (t)": stars(pt33),
    "W-stat":    w33,
    "p-val (W)": pw33,
    "Stars (W)": stars(pw33),
})

h1_results = pd.DataFrame(h1_rows)
print("\n── H1 Results ───────────────────────────────────────────────────────────")
for _, r in h1_results.iterrows():
    print(f"  {r['Window']}: mean={r['Mean CAR']*100:.3f}%  "
          f"t={r['t-stat']:.3f}  p={r['p-val (t)']:.3f}{r['Stars (t)']}")

# ── 6. H2 REGRESSION (Table 11) ───────────────────────────────────────────────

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

CONTROL_LABELS = {
    "leverage_w":        "Leverage",
    "log_assets":        "Firm size",
    "tobin_q_w":         "Tobin's Q",
    "rel_size_w":        "Relative deal size",
    "private_target":    "Private target",
    "stock_deal":        "Stock deal",
    "mixed_deal":        "Mixed deal",
    "undisclosed_payment":"Undisclosed payment",
    "other_deal":        "Other deal",
    "diversifying":      "Diversifying",
    "cross_border":      "Cross-border",
    "rd_intensity_w":    "R&D intensity",
    "roa_w":             "ROA",
}

df_merged = df_reg.merge(car33[["Deal ID", "CAR_3_3_w"]], on="Deal ID", how="inner")
df_merged = df_merged.dropna(subset=["CAR_3_3_w", "holder67", "longholder"] + CONTROLS)
print(f"\nRegression sample (after merge): {len(df_merged)}")

dep_var = "CAR_3_3_w"
DV_SCALE = 100  # report in % points

year_dummies = pd.get_dummies(df_merged["year"], prefix="yr", drop_first=True).astype(int)

def run_ols(proxy_col, se_type="HC3"):
    y = df_merged[dep_var] * DV_SCALE
    X = pd.concat(
        [df_merged[[proxy_col] + CONTROLS].astype(float), year_dummies],
        axis=1
    )
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit(cov_type=se_type if se_type != "cluster" else "cluster",
                               cov_kwds={"groups": df_merged["PERMNO"]} if se_type == "cluster" else {})
    return model

m1 = run_ols("holder67",  "HC3")
m2 = run_ols("longholder","HC3")
m3 = run_ols("holder67",  "cluster")

print("\n── H2 Results (CAR[-3,+3]) ──────────────────────────────────────────────")
for name, m, prx in [("Model 1 (Holder67 HC3)", m1, "holder67"),
                      ("Model 2 (Longholder HC3)", m2, "longholder"),
                      ("Model 3 (Holder67 Cluster)", m3, "holder67")]:
    print(f"  {name}: coef={m.params[prx]*1:.3f}  "
          f"SE={m.bse[prx]*1:.3f}  p={m.pvalues[prx]:.3f}")
print(f"  Leverage (M1): coef={m1.params['leverage_w']:.3f}  p={m1.pvalues['leverage_w']:.3f}")

# ── 7. WRITE EXCEL — H1 TABLE (Table 10) ──────────────────────────────────────

FONT  = "Times New Roman"
THICK = Side(style="medium", color="000000")
THIN  = Side(style="thin",   color="000000")
NO    = Side(style=None)

def bdr(top=None, bottom=None):
    t = THICK if top    == "thick" else (THIN if top    == "thin" else NO)
    b = THICK if bottom == "thick" else (THIN if bottom == "thin" else NO)
    return Border(left=NO, right=NO, top=t, bottom=b)

def cell(ws, row, col, value="", bold=False, italic=False,
         align="left", top=None, bottom=None, indent=0):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(name=FONT, size=11, bold=bold, italic=italic)
    c.alignment = Alignment(horizontal=align, indent=indent)
    c.border    = bdr(top=top, bottom=bottom)
    return c

wb1 = openpyxl.Workbook()
ws  = wb1.active
ws.title = "Table 10"

N_COLS = 10
ws.merge_cells(f"A1:{get_column_letter(N_COLS)}1")
cell(ws, 1, 1, "Table 10", bold=True)
ws.merge_cells(f"A2:{get_column_letter(N_COLS)}2")
cell(ws, 2, 1,
     "Announcement-Period Abnormal Returns: Robustness Check, Additional Event Window",
     italic=True)
ws.row_dimensions[3].height = 4

ws.merge_cells("A4:F4"); cell(ws, 4, 1, "")
ws.merge_cells("G4:H4")
c = ws.cell(row=4, column=7, value="t-test (parametric)")
c.font = Font(name=FONT, size=11, italic=True)
c.alignment = Alignment(horizontal="center")
c.border = Border(left=NO, right=NO, top=NO, bottom=THIN)
ws.merge_cells("I4:J4")
c = ws.cell(row=4, column=9, value="Wilcoxon signed-rank")
c.font = Font(name=FONT, size=11, italic=True)
c.alignment = Alignment(horizontal="center")
c.border = Border(left=NO, right=NO, top=NO, bottom=THIN)
ws.row_dimensions[4].height = 14

headers = ["Event window", "N", "Mean CAR", "Median CAR",
           "Std Dev", "% Positive", "t-statistic", "p-value",
           "W-statistic", "p-value "]
for j, h in enumerate(headers, 1):
    cell(ws, 5, j, h, align="left" if j == 1 else "right",
         top="thick", bottom="thin")
ws.row_dimensions[5].height = 16

for i, (_, r) in enumerate(h1_results.iterrows()):
    row     = 6 + i
    is_last = (i == len(h1_results) - 1)
    bot     = "thick" if is_last else None
    vals = [
        r["Window"], int(r["N"]),
        f"{r['Mean CAR']*100:.3f}%{r['Stars (t)']}",
        f"{r['Median CAR']*100:.3f}%",
        f"{r['Std Dev']*100:.3f}%",
        f"{r['% Positive']:.1f}%",
        f"{r['t-stat']:.3f}",
        f"{r['p-val (t)']:.3f}",
        f"{r['W-stat']:.0f}",
        f"{r['p-val (W)']:.3f}",
    ]
    for j, v in enumerate(vals, 1):
        cell(ws, row, j, v, align="left" if j == 1 else "right", bottom=bot)
    ws.row_dimensions[row].height = 15

note_row = 6 + len(h1_results) + 1
ws.merge_cells(f"A{note_row}:{get_column_letter(N_COLS)}{note_row}")
c = ws.cell(row=note_row, column=1)
c.value = (
    "Note. N = 406. CARs are estimated using the market model with an estimation "
    "window of [−250, −11] relative to the announcement date and the CRSP "
    "value-weighted index as the market proxy. Mean CAR significance is assessed "
    "using a two-sided one-sample t-test against a null of zero (H1: CAR ≠ 0). "
    "The Wilcoxon signed-rank test is a non-parametric robustness check. % Positive "
    "reports the proportion of deals with a positive CAR. All CARs winsorized at "
    "the 1st and 99th percentiles. * p < 0.10. ** p < 0.05. *** p < 0.01."
)
c.font      = Font(name=FONT, size=11)
c.alignment = Alignment(horizontal="left", wrap_text=True)
ws.row_dimensions[note_row].height = 60

for j, w in enumerate([20, 6, 12, 13, 10, 12, 13, 10, 13, 10], 1):
    ws.column_dimensions[get_column_letter(j)].width = w

wb1.save("robust_h1_table.xlsx")
print("\nSaved: robust_h1_table.xlsx")

# ── 8. WRITE EXCEL — H2 TABLE (Table 11) ──────────────────────────────────────

PROXY_ROW = {
    "holder67":  ("Holder67",),
    "longholder":("Longholder",),
}

def fmt_coef(m, var):
    coef = m.params.get(var, np.nan)
    se   = m.bse.get(var, np.nan)
    p    = m.pvalues.get(var, np.nan)
    s    = stars(p)
    if pd.isna(coef):
        return ("", "")
    return (f"{coef:.3f}{s}", f"({se:.3f})")

wb2 = openpyxl.Workbook()
ws2 = wb2.active
ws2.title = "Table 11"

MODELS = [
    ("(1)", m1, "holder67",  "HC3"),
    ("(2)", m2, "longholder","HC3"),
    ("(3)", m3, "holder67",  "Firm-clustered"),
]
N_MCOLS = 1 + len(MODELS)

ws2.merge_cells(f"A1:{get_column_letter(N_MCOLS)}1")
cell(ws2, 1, 1, "Table 11", bold=True)
ws2.merge_cells(f"A2:{get_column_letter(N_MCOLS)}2")
cell(ws2, 2, 1,
     "OLS Regression Results: CEO Overconfidence and Acquirer CARs, "
     "Robustness Check: CAR [−3,+3] as Dependent Variable.",
     italic=True)
ws2.row_dimensions[3].height = 4

ws2.merge_cells(f"A4:{get_column_letter(N_MCOLS)}4")
cell(ws2, 4, 1, "Dependent variable: CAR [−3,+3] (winsorized, expressed in %). "
     "Model (3) uses firm-clustered standard errors.", italic=True)
ws2.row_dimensions[4].height = 14
ws2.row_dimensions[5].height = 4

# Column headers
cell(ws2, 6, 1, "Variable", top="thick", bottom="thin")
for j, (label, _, _, _) in enumerate(MODELS, 2):
    cell(ws2, 6, j, label, align="right", top="thick", bottom="thin")
ws2.row_dimensions[6].height = 16

current_row = 7

# ── Overconfidence proxy section ──
cell(ws2, current_row, 1, "Overconfidence proxy", italic=True)
current_row += 1
proxy_vars = {"holder67": "Holder67", "longholder": "Longholder"}
for pvar, plabel in proxy_vars.items():
    cell(ws2, current_row, 1, plabel, indent=1)
    for j, (_, m, mproxy, _) in enumerate(MODELS, 2):
        if mproxy == pvar:
            coef_str, se_str = fmt_coef(m, pvar)
        else:
            coef_str, se_str = "", ""
        cell(ws2, current_row, j, coef_str, align="right")
    current_row += 1
    cell(ws2, current_row, 1, "")
    for j, (_, m, mproxy, _) in enumerate(MODELS, 2):
        if mproxy == pvar:
            _, se_str = fmt_coef(m, pvar)
        else:
            se_str = ""
        cell(ws2, current_row, j, se_str, align="right")
    current_row += 1

# ── Controls section ──
cell(ws2, current_row, 1, "Controls", italic=True)
current_row += 1
for cvar in CONTROLS:
    clabel = CONTROL_LABELS.get(cvar, cvar)
    cell(ws2, current_row, 1, clabel, indent=1)
    for j, (_, m, _, _) in enumerate(MODELS, 2):
        coef_str, _ = fmt_coef(m, cvar)
        cell(ws2, current_row, j, coef_str, align="right")
    current_row += 1
    cell(ws2, current_row, 1, "")
    for j, (_, m, _, _) in enumerate(MODELS, 2):
        _, se_str = fmt_coef(m, cvar)
        cell(ws2, current_row, j, se_str, align="right")
    current_row += 1

# ── Constant ──
cell(ws2, current_row, 1, "Constant", indent=1)
for j, (_, m, _, _) in enumerate(MODELS, 2):
    coef_str, _ = fmt_coef(m, "const")
    cell(ws2, current_row, j, coef_str, align="right")
current_row += 1
cell(ws2, current_row, 1, "")
for j, (_, m, _, _) in enumerate(MODELS, 2):
    _, se_str = fmt_coef(m, "const")
    cell(ws2, current_row, j, se_str, align="right")
current_row += 1

# ── Footer rows ──
footer_rows = []
se_types  = [se for (_, _, _, se) in MODELS]
n_vals    = [len(df_merged)] * len(MODELS)
f_stats   = [m.fvalue for (_, m, _, _) in MODELS]
f_pvals   = [m.f_pvalue for (_, m, _, _) in MODELS]
r2_vals   = [m.rsquared for (_, m, _, _) in MODELS]
ar2_vals  = [m.rsquared_adj for (_, m, _, _) in MODELS]

for label, vals in [
    ("SE type",        se_types),
    ("Year fixed effects", ["Yes"]*len(MODELS)),
    ("N",              n_vals),
    ("F-statistic",    [f"{v:.3f}" for v in f_stats]),
    ("p-value (F)",    [f"{v:.3f}" for v in f_pvals]),
    ("R²",             [f"{v:.3f}" for v in r2_vals]),
    ("Adjusted R²",    [f"{v:.3f}" for v in ar2_vals]),
]:
    is_last = (label == "Adjusted R²")
    bot = "thick" if is_last else None
    cell(ws2, current_row, 1, label, bottom=bot)
    for j, v in enumerate(vals, 2):
        cell(ws2, current_row, j, str(v), align="right", bottom=bot)
    ws2.row_dimensions[current_row].height = 15
    current_row += 1

# ── Note ──
note_row2 = current_row + 1
ws2.merge_cells(f"A{note_row2}:{get_column_letter(N_MCOLS)}{note_row2}")
c = ws2.cell(row=note_row2, column=1)
c.value = (
    "Note. N = 238. The dependent variable is the winsorized CAR over the "
    "[−3,+3] event window, expressed in percentage points. All models estimated "
    "using OLS with HC3 heteroskedasticity-robust standard errors reported in "
    "parentheses, except Model (3) which uses firm-clustered standard errors. "
    "Holder67 equals one if the CEO holds exercisable options with positive "
    "estimated value in the fiscal year prior to the deal announcement. Longholder "
    "equals one if the CEO holds positive-value exercisable options in the final "
    "year of tenure. R&D intensity is R&D expenditure scaled by total assets, "
    "winsorized at 1%/99%. ROA is income before extraordinary items divided by "
    "total assets, winsorized at 1%/99%. Cash deal is the omitted payment method "
    "category. Year 2010 is the omitted year. CAR coefficients and standard errors "
    "are multiplied by 100 for readability. * p < 0.10. ** p < 0.05. *** p < 0.01 "
    "(two-tailed, except H2 evaluated one-tailed)."
)
c.font      = Font(name=FONT, size=11)
c.alignment = Alignment(horizontal="left", wrap_text=True)
ws2.row_dimensions[note_row2].height = 80

ws2.column_dimensions["A"].width = 24
for j in range(2, N_MCOLS + 1):
    ws2.column_dimensions[get_column_letter(j)].width = 14

wb2.save("robust_h2_table.xlsx")
print("Saved: robust_h2_table.xlsx")
print("\n── Done. ────────────────────────────────────────────────────────────────")
