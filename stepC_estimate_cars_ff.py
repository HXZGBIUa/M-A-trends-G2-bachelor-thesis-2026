import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

DEALS_FILE   = "../deals_master_final.xlsx"
PANEL_FILE   = "returns_exret_ff.csv"
FACTORS_FILE = "factors_daily_ff.csv"
OUTPUT_FILE  = "car_ff.csv"

MIN_OBS = 100                                  # same threshold as the market model
FACTOR_COLS = ["mktrf", "smb", "hml", "umd"]   # fixed estimation/prediction order

# 1. Load data
print("Loading data...")
deals = pd.read_excel(DEALS_FILE)
panel = pd.read_csv(PANEL_FILE,   parse_dates=["date"])
fac   = pd.read_csv(FACTORS_FILE, parse_dates=["date"])

deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])
deals["PERMNO"] = deals["PERMNO"].astype(int)

print(f"Deals: {len(deals)}")
print(f"Panel rows: {len(panel):,}")

# 2. Trading calendar from factor dates (all CRSP trading days, gap-free)
trading_days = sorted(fac["date"].unique())
td_index = {d: i for i, d in enumerate(trading_days)}
fac_idx = fac.set_index("date")[FACTOR_COLS]   # factors exist on every trading day

# 3. Compute CAR for each deal
results = []
skipped = {"no_crsp": 0, "no_ann_date": 0, "insufficient_est": 0, "no_event": 0}

for _, deal in deals.iterrows():
    permno   = deal["PERMNO"]
    ann_date = deal["Announcement Date"]
    deal_id  = deal["Deal ID"]

    if pd.isna(ann_date):
        skipped["no_ann_date"] += 1
        continue

    # Announcement date -> trading calendar (next trading day if not a trading day)
    if ann_date in td_index:
        t0_idx = td_index[ann_date]
    else:
        future = [d for d in trading_days if d >= ann_date]
        if not future:
            skipped["no_event"] += 1
            continue
        t0_idx = td_index[future[0]]

    # Windows (identical to the market model)
    est_start = t0_idx - 250
    est_end   = t0_idx - 11
    if est_start < 0:
        skipped["insufficient_est"] += 1
        continue

    est_dates   = trading_days[est_start:est_end + 1]
    ev_11_dates = trading_days[max(0, t0_idx - 1):t0_idx + 2]   # [-1,+1]
    ev_22_dates = trading_days[max(0, t0_idx - 2):t0_idx + 3]   # [-2,+2]
    ev_01_dates = trading_days[t0_idx:t0_idx + 2]               # [0,+1]

    # Firm excess returns
    firm_exret = panel[panel["permno"] == permno].set_index("date")["exret"]
    if firm_exret.empty:
        skipped["no_crsp"] += 1
        continue

    # Estimation window: firm's valid exret days, factors aligned on those dates
    est_y = firm_exret.reindex(est_dates).dropna()
    if len(est_y) < MIN_OBS:
        skipped["insufficient_est"] += 1
        continue
    est_X = fac_idx.reindex(est_y.index)   # all present (factors on every trading day)

    # Carhart OLS: exret = alpha + b*mktrf + s*smb + h*hml + u*umd
    X = sm.add_constant(est_X.values)
    model = sm.OLS(est_y.values, X).fit()
    params = model.params          # [alpha, b_mkt, b_smb, b_hml, b_umd]
    est_r2 = model.rsquared

    # CAR = sum of (actual exret - predicted exret) over the window
    def compute_car(event_dates):
        f = firm_exret.reindex(event_dates).dropna()
        if f.empty:
            return np.nan
        Xe = fac_idx.reindex(f.index).values
        predicted = params[0] + Xe @ params[1:]
        ar = f.values - predicted
        return ar.sum()

    results.append({
        "Deal ID":          deal_id,
        "PERMNO":           permno,
        "Announcement Date": ann_date,
        "Company Name (Buyer/Investor)": deal["Company Name (Buyer/Investor)"],
        "alpha":            params[0],
        "beta_mktrf":       params[1],
        "beta_smb":         params[2],
        "beta_hml":         params[3],
        "beta_umd":         params[4],
        "est_obs":          len(est_y),
        "est_r2":           est_r2,
        "CAR_1_1_ff":       compute_car(ev_11_dates),   # [-1,+1]
        "CAR_2_2_ff":       compute_car(ev_22_dates),   # [-2,+2]
        "CAR_0_1_ff":       compute_car(ev_01_dates),   # [0,+1]
    })

# 4. Results
df = pd.DataFrame(results)

print("\n=== CAR COMPUTATION SUMMARY (Carhart) ===")
print(f"Deals with CARs computed:    {len(df)}")
print(f"Skipped - no CRSP data:      {skipped['no_crsp']}")
print(f"Skipped - insufficient est:  {skipped['insufficient_est']}")
print(f"Skipped - no event date:     {skipped['no_event']}")
print(f"Skipped - no ann date:       {skipped['no_ann_date']}")

print("\n=== H1 PREVIEW: mean CAR, two-sided one-sample t-test (Carhart) ===")
for col, label in [("CAR_1_1_ff", "[-1,+1]"), ("CAR_2_2_ff", "[-2,+2]"), ("CAR_0_1_ff", "[0,+1]")]:
    s = df[col].dropna()
    t, p = stats.ttest_1samp(s, 0)
    print(f"{label}: mean={s.mean()*100:.2f}%, median={s.median()*100:.2f}%, "
          f"std={s.std()*100:.2f}%, %pos={(s>0).mean()*100:.1f}%, t={t:.3f}, p={p:.3f}")

print("\n=== Loadings + fit preview (feeds Step G diagnostics) ===")
print(df[["beta_mktrf", "beta_smb", "beta_hml", "beta_umd"]].mean())
print(f"Mean estimation R^2 (Carhart): {df['est_r2'].mean():.4f}")

# 5. Save
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved: {OUTPUT_FILE}")
