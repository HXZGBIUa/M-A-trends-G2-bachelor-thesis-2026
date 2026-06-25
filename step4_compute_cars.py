import pandas as pd
import numpy as np
from scipy import stats

DEALS_FILE  = "deals_master_final.xlsx"
RETURNS_FILE = "crsp_returns.csv"
MARKET_FILE  = "crsp_market_index.csv"
OUTPUT_FILE  = "cars.csv"

# Minimum trading days required in estimation window
MIN_OBS = 100

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading data...")
deals   = pd.read_excel(DEALS_FILE)
returns = pd.read_csv(RETURNS_FILE, parse_dates=["date"])
market  = pd.read_csv(MARKET_FILE,  parse_dates=["date"])

deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])
deals["PERMNO"] = deals["PERMNO"].astype(int)

print(f"Deals: {len(deals)}")
print(f"Return rows: {len(returns):,}")

# ── 2. Build trading calendar ─────────────────────────────────────────────────
trading_days = sorted(market["date"].unique())
td_index = {d: i for i, d in enumerate(trading_days)}

# Market returns as series indexed by date
mkt = market.set_index("date")["vwretd"]

# ── 3. Compute CAR for each deal ──────────────────────────────────────────────
results = []
skipped = {"no_crsp": 0, "no_ann_date": 0, "insufficient_est": 0, "no_event": 0}

for _, deal in deals.iterrows():
    permno   = deal["PERMNO"]
    ann_date = deal["Announcement Date"]
    deal_id  = deal["Deal ID"]

    # Skip if no announcement date
    if pd.isna(ann_date):
        skipped["no_ann_date"] += 1
        continue

    # Find announcement date in trading calendar
    # If exact date not a trading day, use next trading day
    if ann_date in td_index:
        t0_idx = td_index[ann_date]
    else:
        future = [d for d in trading_days if d >= ann_date]
        if not future:
            skipped["no_event"] += 1
            continue
        t0_idx = td_index[future[0]]

    # Define windows
    est_start = t0_idx - 250
    est_end   = t0_idx - 11
    if est_start < 0:
        skipped["insufficient_est"] += 1
        continue

    est_dates   = trading_days[est_start:est_end+1]
    ev_11_dates = trading_days[max(0, t0_idx-1):t0_idx+2]   # [-1,+1]
    ev_22_dates = trading_days[max(0, t0_idx-2):t0_idx+3]   # [-2,+2]
    ev_01_dates = trading_days[t0_idx:t0_idx+2]              # [0,+1]

    # Get firm returns
    firm_ret = returns[returns["permno"] == permno].set_index("date")["ret"]

    if firm_ret.empty:
        skipped["no_crsp"] += 1
        continue

    # Estimation window data
    est_firm = firm_ret.reindex(est_dates).dropna()
    est_mkt  = mkt.reindex(est_firm.index).dropna()
    common   = est_firm.index.intersection(est_mkt.index)

    if len(common) < MIN_OBS:
        skipped["insufficient_est"] += 1
        continue

    X = est_mkt.loc[common].values
    Y = est_firm.loc[common].values

    # OLS: Y = alpha + beta * X
    slope, intercept, r_value, _, _ = stats.linregress(X, Y)

    # Compute ARs and CARs for each event window
    def compute_car(event_dates):
        f = firm_ret.reindex(event_dates).dropna()
        m = mkt.reindex(f.index).dropna()
        common_ev = f.index.intersection(m.index)
        if common_ev.empty:
            return np.nan
        ar = f.loc[common_ev] - (intercept + slope * m.loc[common_ev])
        return ar.sum()

    car_11 = compute_car(ev_11_dates)
    car_22 = compute_car(ev_22_dates)
    car_01 = compute_car(ev_01_dates)

    results.append({
        "Deal ID":          deal_id,
        "PERMNO":           permno,
        "Announcement Date": ann_date,
        "Company Name (Buyer/Investor)": deal["Company Name (Buyer/Investor)"],
        "alpha":            intercept,
        "beta":             slope,
        "est_obs":          len(common),
        "est_r2":           r_value ** 2,
        "CAR_1_1":          car_11,   # [-1,+1]
        "CAR_2_2":          car_22,   # [-2,+2]
        "CAR_0_1":          car_01,   # [0,+1]
    })

# ── 4. Results ────────────────────────────────────────────────────────────────
df = pd.DataFrame(results)

print(f"\n=== CAR COMPUTATION SUMMARY ===")
print(f"Deals with CARs computed:    {len(df)}")
print(f"Skipped — no CRSP data:      {skipped['no_crsp']}")
print(f"Skipped — insufficient est:  {skipped['insufficient_est']}")
print(f"Skipped — no event date:     {skipped['no_event']}")
print(f"Skipped — no ann date:       {skipped['no_ann_date']}")

print(f"\n=== CAR STATISTICS [-1,+1] ===")
print(f"Mean CAR:    {df['CAR_1_1'].mean():.4f} ({df['CAR_1_1'].mean()*100:.2f}%)")
print(f"Median CAR:  {df['CAR_1_1'].median():.4f} ({df['CAR_1_1'].median()*100:.2f}%)")
print(f"Std dev:     {df['CAR_1_1'].std():.4f}")
print(f"% positive:  {(df['CAR_1_1'] > 0).mean()*100:.1f}%")

print(f"\nMean estimation R^2 (market model): {df['est_r2'].mean():.4f}")

# t-test: mean CAR significantly different from 0?
t_stat, p_val = stats.ttest_1samp(df["CAR_1_1"].dropna(), 0)
print(f"\nH1 test (two-sided t-test):")
print(f"  t-statistic: {t_stat:.4f}")
print(f"  p-value:     {p_val:.4f}")
if p_val < 0.01:
    print("  → Significant at 1% level")
elif p_val < 0.05:
    print("  → Significant at 5% level")
elif p_val < 0.10:
    print("  → Significant at 10% level")
else:
    print("  → Not significant")

# ── 5. Save ───────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved: {OUTPUT_FILE}")