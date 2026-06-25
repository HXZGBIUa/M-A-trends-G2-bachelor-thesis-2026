import pandas as pd
import os

DEALS_FILE  = "deals_master_clean_new.xlsx"
OUTPUT_FILE = "deals_master_with_permnos.xlsx"

# Load base matches
matches = pd.read_excel("permno_all_matches.xlsx")
print(f"Base matches loaded: {len(matches)}")

# Load and merge all override files
override_files = ["permno_overrides.xlsx", "permno_additional_overrides.xlsx"]
for f in override_files:
    if os.path.exists(f):
        ov = pd.read_excel(f)
        matches = matches[~matches["acquirer_name"].isin(ov["acquirer_name"])]
        matches = pd.concat([matches, ov], ignore_index=True)
        print(f"Applied overrides from {f}: {len(ov)} entries")
    else:
        print(f"Warning: {f} not found — skipping")

# Keep only confirmed matches
matches = matches[matches["permno"].notna()].copy()
matches["permno"] = matches["permno"].astype(int)
print(f"Total confirmed matches: {len(matches)}")

# Load deals and merge
deals = pd.read_excel(DEALS_FILE, dtype={"Deal ID": str})
deals_out = deals.merge(
    matches[["acquirer_name", "permno", "ticker", "cusip"]],
    left_on="Company Name (Buyer/Investor)",
    right_on="acquirer_name", how="left"
).drop(columns=["acquirer_name"])

deals_out = deals_out.rename(columns={
    "permno": "PERMNO", "ticker": "Ticker", "cusip": "CUSIP"
})

# Reorder: PERMNO, Ticker, CUSIP right after acquirer name
cols = list(deals_out.columns)
for c in ["CUSIP", "Ticker", "PERMNO"]:
    if c in cols:
        cols.remove(c)
        cols.insert(cols.index("Company Name (Buyer/Investor)") + 1, c)
deals_out = deals_out[cols]

matched = deals_out["PERMNO"].notna().sum()
missing = deals_out["PERMNO"].isna().sum()
print(f"\nDeals matched:  {matched} / {len(deals_out)}")
print(f"Deals missing:  {missing}")

if missing > 0:
    missing_cos = deals_out[deals_out["PERMNO"].isna()]["Company Name (Buyer/Investor)"].unique()
    print(f"\nMissing acquirers ({len(missing_cos)}):")
    for c in sorted(missing_cos):
        print(f"  - {c}")

deals_out.to_excel(OUTPUT_FILE, index=False)
print(f"\nSaved: {OUTPUT_FILE}")
