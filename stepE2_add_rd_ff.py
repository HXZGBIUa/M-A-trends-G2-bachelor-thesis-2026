import pandas as pd

# Load FF dataset and the main dataset that already carries rd_intensity_w
ff  = pd.read_csv("regression_dataset_complete_ff.csv")
rd  = pd.read_csv("../regression_dataset_rd.csv")

print(f"FF dataset:   {len(ff)} rows")
print(f"Main dataset: {len(rd)} rows")

if "rd_intensity_w" in ff.columns:
    ff = ff.drop(columns=["rd_intensity_w"])
if "rd_intensity" in ff.columns:
    ff = ff.drop(columns=["rd_intensity"])
if "roa_w" in ff.columns:
    ff = ff.drop(columns=["roa_w"])
if "roa" in ff.columns:
    ff = ff.drop(columns=["roa"])

# Merge rd_intensity_w (and raw rd_intensity for completeness) on Deal ID
rd_cols = rd[["Deal ID", "rd_intensity", "rd_intensity_w", "roa", "roa_w"]].copy()
ff_merged = ff.merge(rd_cols, on="Deal ID", how="left")

# Diagnostics
n_missing = ff_merged["rd_intensity_w"].isna().sum()
print(f"Rows after merge: {len(ff_merged)}")
print(f"Missing rd_intensity_w after merge: {n_missing}")
print(f"Missing roa_w after merge:          {ff_merged['roa_w'].isna().sum()}")
if n_missing > 0:
    print("  WARNING: unmatched Deal IDs. Check that both datasets cover the same deals.")
print(f"\nrd_intensity_w summary:")
print(ff_merged["rd_intensity_w"].describe().round(4))
print(f"\nroa_w summary:")
print(ff_merged["roa_w"].describe().round(4))

# Save (overwrite)
ff_merged.to_csv("regression_dataset_complete_ff.csv", index=False)
print("\nSaved: regression_dataset_complete_ff.csv (rd_intensity_w added)")
