import pandas as pd
import numpy as np
import statsmodels.api as sm

DEALS_FILE   = "../deals_master_final.xlsx"
PANEL_FILE   = "returns_exret_ff.csv"
FACTORS_FILE = "factors_daily_ff.csv"
OUTPUT_FILE  = "daily_aar_ff.csv"

MIN_OBS = 100
FACTOR_COLS = ["mktrf", "smb", "hml", "umd"]
EVT_START, EVT_END = -2, 2          # widest window actually tested (matches event windows)

print("Loading data...")
deals = pd.read_excel(DEALS_FILE)
panel = pd.read_csv(PANEL_FILE,   parse_dates=["date"])
fac   = pd.read_csv(FACTORS_FILE, parse_dates=["date"])

deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])
deals["PERMNO"] = deals["PERMNO"].astype(int)

trading_days = sorted(fac["date"].unique())
td_index = {d: i for i, d in enumerate(trading_days)}
fac_idx = fac.set_index("date")[FACTOR_COLS]

taus = list(range(EVT_START, EVT_END + 1))

deal_ar_market  = []   # list of dicts
deal_ar_carhart = []
used = 0

for _, deal in deals.iterrows():
    permno   = deal["PERMNO"]
    ann_date = deal["Announcement Date"]
    if pd.isna(ann_date):
        continue

    if ann_date in td_index:
        t0_idx = td_index[ann_date]
    else:
        future = [d for d in trading_days if d >= ann_date]
        if not future:
            continue
        t0_idx = td_index[future[0]]

    est_start = t0_idx - 250
    est_end   = t0_idx - 11
    if est_start < 0:
        continue
    est_dates = trading_days[est_start:est_end + 1]

    firm_exret = panel[panel["permno"] == permno].set_index("date")["exret"]
    if firm_exret.empty:
        continue

    est_y = firm_exret.reindex(est_dates).dropna()
    if len(est_y) < MIN_OBS:
        continue
    est_X = fac_idx.reindex(est_y.index)

    Xc = sm.add_constant(est_X.values)
    cp = sm.OLS(est_y.values, Xc).fit().params
    Xm = sm.add_constant(est_X[["mktrf"]].values)
    mp = sm.OLS(est_y.values, Xm).fit().params

    dm, dc = {}, {}
    for t in taus:
        idx = t0_idx + t
        if idx < 0 or idx >= len(trading_days):
            continue
        d = trading_days[idx]
        if d not in firm_exret.index or pd.isna(firm_exret.loc[d]):
            continue
        ex = firm_exret.loc[d]
        f  = fac_idx.loc[d].values
        dm[t] = ex - (mp[0] + mp[1] * f[0])
        dc[t] = ex - (cp[0] + cp[1]*f[0] + cp[2]*f[1] + cp[3]*f[2] + cp[4]*f[3])
    deal_ar_market.append(dm)
    deal_ar_carhart.append(dc)
    used += 1

print(f"Deals used: {used}")

rows = []
caar_m = caar_c = 0.0
# running per-deal cumulative carhart AR
deal_cum_c = [0.0] * len(deal_ar_carhart)

for t in taus:
    m_vals = [d[t] for d in deal_ar_market  if t in d]
    c_vals = [d[t] for d in deal_ar_carhart if t in d]
    aar_m = np.mean(m_vals) if m_vals else np.nan
    aar_c = np.mean(c_vals) if c_vals else np.nan
    caar_m += aar_m
    caar_c += aar_c

    # update each deal's cumulative carhart AR up to this tau
    cum_list = []
    for i, d in enumerate(deal_ar_carhart):
        if t in d:
            deal_cum_c[i] += d[t]
        cum_list.append(deal_cum_c[i])
    cum_arr = np.array(cum_list)
    se = cum_arr.std(ddof=1) / np.sqrt(len(cum_arr))
    lo = caar_c - 1.96 * se
    hi = caar_c + 1.96 * se

    rows.append({"tau": t,
                 "aar_market": aar_m, "aar_carhart": aar_c,
                 "caar_market": caar_m, "caar_carhart": caar_c,
                 "caar_ff_se": se, "caar_ff_lo": lo, "caar_ff_hi": hi,
                 "n": len(c_vals)})

res = pd.DataFrame(rows)
print(res[["tau","caar_market","caar_carhart","caar_ff_lo","caar_ff_hi","n"]].round(5).to_string(index=False))
res.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved: {OUTPUT_FILE}")
