import wrds
import pandas as pd

# --- Config ---
START_DATE = "2008-07-01"
END_DATE   = "2024-12-31"
OUTFILE    = "factors_daily_ff.csv"
WRDS_USER  = "alvaroamadeo"

# --- Connect ---
db = wrds.Connection(wrds_username=WRDS_USER)

# --- Pull factors ---
query = f"""
    SELECT date, mktrf, smb, hml, rf, umd
    FROM ff.factors_daily
    WHERE date BETWEEN '{START_DATE}' AND '{END_DATE}'
    ORDER BY date
"""
factors = db.raw_sql(query, date_cols=["date"])
db.close()

# --- Sanity checks (paste this whole block back to me) ---
print("=== SHAPE ===")
print(factors.shape)

print("\n=== HEAD ===")
print(factors.head())

print("\n=== TAIL ===")
print(factors.tail())

print("\n=== DESCRIBE ===")
print(factors.describe())

print("\n=== DATE COVERAGE ===")
print("Min date:", factors["date"].min())
print("Max date:", factors["date"].max())

print("\n=== NaN COUNT (should be 0 across the board) ===")
print(factors.isna().sum())

print("\n=== SCALING CHECK ===")
print("mktrf abs max :", factors["mktrf"].abs().max())
print("mktrf abs mean:", factors["mktrf"].abs().mean())
# A daily mktrf should sit around +/-0.01 and almost never exceed +/-0.05.
if factors["mktrf"].abs().max() > 0.5:
    print(">>> WARNING: factors look like PERCENT, not decimal. STOP and investigate.")
else:
    print(">>> OK: factors look like decimals. Do NOT divide by 100.")

# --- Save ---
factors.to_csv(OUTFILE, index=False)
print(f"\nSaved {len(factors)} rows to {OUTFILE}")
