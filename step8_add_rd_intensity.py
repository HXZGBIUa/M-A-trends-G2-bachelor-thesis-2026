import wrds
import pandas as pd
import numpy as np

# ── 1. Load existing regression dataset ──────────────────────────────────────
df = pd.read_csv('regression_dataset_complete.csv')
print(f"Loaded: {len(df)} rows")

# ── 2. Zero-pad gvkeys to 6 characters to match Compustat format ─────────────
df['gvkey'] = df['gvkey'].astype(float).astype(int).astype(str).str.zfill(6)
print(f"Sample gvkeys: {df['gvkey'].head(3).tolist()}")

# ── 3. Connect to WRDS ───────────────────────────────────────────────────────
db = wrds.Connection(wrds_username='alvaroamadeo')

gvkey_list = ', '.join(f"'{g}'" for g in df['gvkey'].unique())

query = f"""
    SELECT gvkey, fyear, xrd, at
    FROM comp.funda
    WHERE gvkey IN ({gvkey_list})
      AND indfmt  = 'INDL'
      AND datafmt = 'STD'
      AND popsrc  = 'D'
      AND consol  = 'C'
      AND at > 0
"""

comp = db.raw_sql(query)
db.close()
print(f"Compustat rows pulled: {len(comp)}")

# ── 4. Zero-pad gvkeys in Compustat result to match ──────────────────────────
comp['gvkey'] = comp['gvkey'].astype(str).str.zfill(6)

# ── 5. Match on gvkey + at (rounded) to find the exact fiscal year row ───────
comp['at_r'] = comp['at'].round(3)
df['at_r']   = df['at'].round(3)

comp_xrd = comp[['gvkey', 'at_r', 'xrd']].drop_duplicates(subset=['gvkey', 'at_r'])

df_merged = df.merge(comp_xrd, on=['gvkey', 'at_r'], how='left')
df_merged.drop(columns='at_r', inplace=True)

# ── 6. Compute R&D intensity ─────────────────────────────────────────────────
df_merged['xrd'] = pd.to_numeric(df_merged['xrd'], errors='coerce').fillna(0)
df_merged['rd_intensity'] = df_merged['xrd'] / df_merged['at']

# ── 7. Winsorise at 1st and 99th percentiles ─────────────────────────────────
p1  = df_merged['rd_intensity'].quantile(0.01)
p99 = df_merged['rd_intensity'].quantile(0.99)
df_merged['rd_intensity_w'] = df_merged['rd_intensity'].clip(lower=p1, upper=p99)
print(f"Winsorisation bounds: [{p1:.4f}, {p99:.4f}]")

# ── 8. Diagnostics ───────────────────────────────────────────────────────────
n_zero    = (df_merged['xrd'] == 0).sum()
n_missing = df_merged['rd_intensity'].isna().sum()
print(f"Zero R&D (non-reporters): {n_zero} / {len(df_merged)}")
print(f"Unmatched rows:           {n_missing}")
print(f"roa_w carried through:    {'roa_w' in df_merged.columns} "
      f"(non-null {df_merged['roa_w'].notna().sum()}/{len(df_merged)})")
print(f"\nrd_intensity_w summary:")
print(df_merged['rd_intensity_w'].describe().round(4))

# ── 9. Save ───────────────────────────────────────────────────────────────────
df_merged.to_csv('regression_dataset_rd.csv', index=False)
print("\nSaved: regression_dataset_rd.csv")
