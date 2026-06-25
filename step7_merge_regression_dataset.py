import pandas as pd
import numpy as np

DEALS_FILE  = "deals_master_final.xlsx"
CARS_FILE   = "cars.csv"
COMP_FILE   = "compustat_controls.csv"
EXEC_FILE   = "execucomp_overconfidence.csv"
OUTPUT_FILE = "regression_dataset.csv"

# ── 1. Load all files ─────────────────────────────────────────────────────────
print("Loading files...")
deals = pd.read_excel(DEALS_FILE, dtype={"Deal ID": str})
cars  = pd.read_csv(CARS_FILE,   dtype={"Deal ID": str})
comp  = pd.read_csv(COMP_FILE,   dtype={"Deal ID": str})
exc   = pd.read_csv(EXEC_FILE,   dtype={"Deal ID": str})

deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])

print(f"Deals:      {len(deals)}")
print(f"CARs:       {len(cars)}")
print(f"Compustat:  {len(comp[comp['note']=='ok'])}")
print(f"Execucomp:  {len(exc[exc['note']=='ok'])}")

# ── 2. Merge step by step ─────────────────────────────────────────────────────
df = cars[["Deal ID", "CAR_1_1", "CAR_2_2", "CAR_0_1",
           "alpha", "beta", "est_obs"]].copy()

df = df.merge(
    deals[["Deal ID", "Announcement Date", "PERMNO",
           "Company Name (Buyer/Investor)", "Company Name (Target/Issuer)",
           "Company Type At Deal (Target/Issuer)",
           "Deal Size (USD, MM)",
           "Cash (%) - Consideration", "Stock (%) - Consideration",
           "FactSet Sector (Buyer/Investor)", "FactSet Sector (Target/Issuer)",
           "Transaction Type", "Country (Target/Issuer)"]],
    on="Deal ID", how="left"
)

comp_ok = comp[comp["note"] == "ok"][[
    "Deal ID", "leverage", "log_assets", "tobin_q", "rel_size",
    "at", "market_cap_mm", "gvkey", "roa"
]]
df = df.merge(comp_ok, on="Deal ID", how="left")

exc_ok = exc[exc["note"] == "ok"][[
    "Deal ID", "holder67", "longholder", "ceo_name", "tdc1"
]]
df = df.merge(exc_ok, on="Deal ID", how="left")

print(f"\nAfter merge: {len(df)} rows")

# ── 3. Construct dummy variables ──────────────────────────────────────────────

# Private target dummy
df["private_target"] = (
    df["Company Type At Deal (Target/Issuer)"] == "Private"
).astype(int)

# Payment method — handle missing ("-") values properly
cash_raw  = df["Cash (%) - Consideration"].astype(str).str.strip()
stock_raw = df["Stock (%) - Consideration"].astype(str).str.strip()

# Flag undisclosed: both cash and stock are missing or "-"
cash_missing  = cash_raw.isin(["-", "nan", ""])
stock_missing = stock_raw.isin(["-", "nan", ""])
df["undisclosed_payment"] = (cash_missing & stock_missing).astype(int)

# Convert to numeric, treating "-" as NaN
cash_pct  = pd.to_numeric(df["Cash (%) - Consideration"],  errors="coerce")
stock_pct = pd.to_numeric(df["Stock (%) - Consideration"], errors="coerce")

# Treat missing stock/cash as 0 ("-" in SDC = no consideration of that type)
stock_pct_clean = stock_pct.fillna(0)
cash_pct_clean  = cash_pct.fillna(0)

# Mutually exclusive dummies
df["cash_deal"]  = (
    (cash_pct_clean == 100) & (stock_pct_clean == 0) &
    (df["undisclosed_payment"] == 0)
).astype(int)

df["stock_deal"] = (
    (stock_pct_clean > 0) & (cash_pct_clean == 0) &
    (df["undisclosed_payment"] == 0)
).astype(int)

df["mixed_deal"] = (
    (cash_pct_clean > 0) & (stock_pct_clean > 0) &
    (df["undisclosed_payment"] == 0)
).astype(int)

df["other_deal"] = (
    (df["cash_deal"] == 0) & (df["stock_deal"] == 0) &
    (df["mixed_deal"] == 0) & (df["undisclosed_payment"] == 0)
).astype(int)

# Diversifying acquisition dummy
df["diversifying"] = (
    df["FactSet Sector (Buyer/Investor)"] != df["FactSet Sector (Target/Issuer)"]
).astype(int)

# Cross-border dummy
df["cross_border"] = (
    df["Country (Target/Issuer)"] != "United States"
).astype(int)

# Post-ChatGPT dummy
df["post_chatgpt"] = (
    df["Announcement Date"] >= "2022-11-01"
).astype(int)

# Year
df["year"] = pd.to_datetime(df["Announcement Date"]).dt.year

# ── 4. Winsorize at 1%/99% ────────────────────────────────────────────────────
def winsorize(series, lower=0.01, upper=0.99):
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)

for var in ["tobin_q", "rel_size", "leverage", "roa", "CAR_1_1", "CAR_2_2", "CAR_0_1"]:
    df[f"{var}_w"] = winsorize(df[var])

print("Winsorization applied to: tobin_q, rel_size, leverage, roa, CARs")

# ── 5. Final regression sample ────────────────────────────────────────────────
key_vars = ["CAR_1_1", "leverage", "log_assets", "tobin_q",
            "rel_size", "holder67", "longholder"]

df_reg = df.dropna(subset=key_vars).copy()

# Drop negative book equity cases (Tobin's Q undefined)
neg_equity_ids = comp[comp["ceq"] < 0]["Deal ID"].tolist()
dropped_neg = df_reg[df_reg["Deal ID"].isin(neg_equity_ids)]
df_reg = df_reg[~df_reg["Deal ID"].isin(neg_equity_ids)].copy()
print(f"Dropped negative book equity: {len(dropped_neg)} deals")

print(f"\n=== FINAL REGRESSION SAMPLE ===")
print(f"Full merged dataset:      {len(df)}")
print(f"Complete cases (H2 reg):  {len(df_reg)}")
print(f"Missing overconfidence:   {df['holder67'].isna().sum()}")
print(f"Missing Compustat:        {df['leverage'].isna().sum()}")
print(f"Missing CARs:             {df['CAR_1_1'].isna().sum()}")
print(f"Missing ROA (in sample):  {df_reg['roa_w'].isna().sum()}")

print(f"\n=== PAYMENT METHOD BREAKDOWN ===")
for var in ["cash_deal", "stock_deal", "mixed_deal", "undisclosed_payment"]:
    n   = df_reg[var].sum()
    pct = df_reg[var].mean() * 100
    print(f"  {var:25s}: {n:.0f} ({pct:.1f}%)")

total = df_reg["cash_deal"].sum() + df_reg["stock_deal"].sum() + \
        df_reg["mixed_deal"].sum() + df_reg["undisclosed_payment"].sum()
print(f"  {'Total accounted for':25s}: {total:.0f} / {len(df_reg)}")

print(f"\n=== DESCRIPTIVE STATISTICS (regression sample) ===")
desc_vars = ["CAR_1_1_w", "holder67", "longholder", "leverage_w",
             "log_assets", "tobin_q_w", "rel_size_w", "roa_w",
             "private_target", "cash_deal", "stock_deal",
             "mixed_deal", "undisclosed_payment", "diversifying"]

print(df_reg[desc_vars].describe().round(4).to_string())

print(f"\n=== DUMMY VARIABLE COUNTS ===")
for var in ["private_target", "cash_deal", "stock_deal", "mixed_deal",
            "undisclosed_payment", "diversifying", "cross_border",
            "post_chatgpt", "holder67", "longholder"]:
    if var in df_reg.columns:
        n   = df_reg[var].sum()
        pct = df_reg[var].mean() * 100
        print(f"  {var:25s}: {n:.0f} ({pct:.1f}%)")

# ── 6. Save ───────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_FILE, index=False)
df_reg.to_csv("regression_dataset_complete.csv", index=False)

print(f"\nSaved: {OUTPUT_FILE} ({len(df)} rows)")
print(f"Saved: regression_dataset_complete.csv ({len(df_reg)} rows)")