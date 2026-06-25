import pandas as pd

#Config (paths set once)
RETURNS_FILE = "../crsp_returns.csv"     # original pipeline, one level up
FACTORS_FILE = "factors_daily_ff.csv"    # Step A output, this folder
OUTFILE      = "returns_exret_ff.csv"    # this folder

#Load (parse both dates to datetime to align merge keys)
ret = pd.read_csv(RETURNS_FILE, parse_dates=["date"])
fac = pd.read_csv(FACTORS_FILE, parse_dates=["date"])

print("=== INPUT SHAPES ===")
print("returns:", ret.shape)
print("factors:", fac.shape)

# Merge factors onto returns by date
merged = ret.merge(fac, on="date", how="left", validate="m:1")
print("\n=== AFTER MERGE ===")
print("merged:", merged.shape)

#Diagnose NaN factors
fac_min = fac["date"].min()
before_factor_start = (merged["date"] < fac_min).sum()
nan_within_range = merged.loc[merged["date"] >= fac_min, "mktrf"].isna().sum()

print("\n=== MERGE COVERAGE ===")
print("factor start date            :", fac_min.date())
print("rows before factor start      :", before_factor_start, "(expected unmatched, will drop)")
print("NaN mktrf within factor range :", nan_within_range, "(MUST be 0)")

if nan_within_range > 0:
    bad = merged.loc[(merged["date"] >= fac_min) & (merged["mktrf"].isna()), "date"].unique()
    print(">>> WARNING: unmatched trading days inside factor range. Investigate:")
    print(bad[:20])

#Drop pre-factor buffer rows (no factors, never used downstream)
merged = merged.dropna(subset=["mktrf"]).copy()
print("\nrows after dropping pre-factor buffer:", merged.shape[0])

#Build excess returns (RF subtracted exactly once)
merged["exret"] = merged["ret"] - merged["rf"]

#Keep only the columns needed downstream
cols = ["permno", "date", "ret", "rf", "exret", "mktrf", "smb", "hml", "umd"]
merged = merged[cols].sort_values(["permno", "date"]).reset_index(drop=True)

# Save
merged.to_csv(OUTFILE, index=False)
print(f"\nSaved {len(merged)} rows to {OUTFILE}")