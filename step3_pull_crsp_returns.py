import pandas as pd
import wrds

WRDS_USER   = "alvaroamadeo"
DEALS_FILE  = "deals_master_final.xlsx"

# Date range: 2 years before first deal to cover estimation window,
# 1 month after last deal to cover event window
START_DATE  = "2008-01-01"
END_DATE    = "2026-06-01"

# ── 1. Load PERMNO list ───────────────────────────────────────────────────────
deals = pd.read_excel(DEALS_FILE)
permnos = deals["PERMNO"].dropna().astype(int).unique().tolist()
print(f"Unique PERMNOs to pull: {len(permnos)}")

# ── 2. Connect to WRDS ────────────────────────────────────────────────────────
print("Connecting to WRDS...")
db = wrds.Connection(wrds_username=WRDS_USER)

# ── 3. Pull daily stock returns (DSF) ─────────────────────────────────────────
print(f"Pulling daily returns ({START_DATE} to {END_DATE})...")
print("This may take 1-2 minutes...")

permno_str = ",".join(str(p) for p in permnos)

returns = db.raw_sql(f"""
    SELECT permno, date, ret, prc, shrout, vol
    FROM crsp.dsf
    WHERE permno IN ({permno_str})
      AND date BETWEEN '{START_DATE}' AND '{END_DATE}'
    ORDER BY permno, date
""", date_cols=["date"])

print(f"Returns pulled: {len(returns):,} rows")
print(f"PERMNOs covered: {returns['permno'].nunique()}")

# ── 4. Pull market index (DSI) ────────────────────────────────────────────────
print("Pulling market index returns...")

market = db.raw_sql(f"""
    SELECT date, vwretd, ewretd
    FROM crsp.dsi
    WHERE date BETWEEN '{START_DATE}' AND '{END_DATE}'
    ORDER BY date
""", date_cols=["date"])

print(f"Market index rows: {len(market):,}")

db.close()

# ── 5. Basic checks ───────────────────────────────────────────────────────────
print("\n=== RETURNS CHECK ===")
print(f"Date range: {returns['date'].min()} to {returns['date'].max()}")
print(f"Missing returns (ret=NaN): {returns['ret'].isna().sum():,}")
print(f"PERMNOs in deals but NOT in CRSP: "
      f"{len(set(permnos) - set(returns['permno'].unique()))}")

missing = set(permnos) - set(returns["permno"].unique())
if missing:
    missing_names = deals[deals["PERMNO"].isin(missing)][
        ["PERMNO","Company Name (Buyer/Investor)"]
    ].drop_duplicates()
    print("Missing PERMNOs:")
    print(missing_names.to_string())

print("\n=== MARKET INDEX CHECK ===")
print(f"Date range: {market['date'].min()} to {market['date'].max()}")
print(f"Missing vwretd: {market['vwretd'].isna().sum()}")

# ── 6. Save ───────────────────────────────────────────────────────────────────
returns.to_csv("crsp_returns.csv", index=False)
market.to_csv("crsp_market_index.csv", index=False)