import pandas as pd
import numpy as np
import wrds

WRDS_USER   = "alvaroamadeo"
DEALS_FILE  = "deals_master_final.xlsx"
COMP_FILE   = "compustat_controls.csv"
OUTPUT_FILE = "execucomp_overconfidence.csv"

# ── 1. Load deals + gvkeys ────────────────────────────────────────────────────
deals = pd.read_excel(DEALS_FILE)
deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])
comp  = pd.read_csv(COMP_FILE)

deals = deals.merge(
    comp[["Deal ID", "gvkey"]].dropna(),
    on="Deal ID", how="left"
)

gvkeys = deals["gvkey"].dropna().unique().tolist()
gvkey_str = "','".join(str(int(float(g))).zfill(6) for g in gvkeys)
print(f"Unique GVKEYs: {len(gvkeys)}")

# ── 2. Connect and pull ───────────────────────────────────────────────────────
print("Connecting to WRDS...")
db = wrds.Connection(wrds_username=WRDS_USER)

print("Pulling Execucomp data...")
exec_data = db.raw_sql(f"""
    SELECT gvkey, year, execid, exec_fullname, ceoann,
           opt_unex_exer_est_val, opt_unex_exer_num,
           opt_unex_unexer_est_val, opt_unex_unexer_num,
           stock_unvest_val, shrown_tot,
           salary, tdc1
    FROM comp_execucomp.anncomp
    WHERE gvkey IN ('{gvkey_str}')
      AND year BETWEEN 2007 AND 2025
    ORDER BY gvkey, year
""")

db.close()
print(f"Execucomp rows: {len(exec_data):,}")

# ── 3. Keep CEO rows only ─────────────────────────────────────────────────────
ceos = exec_data[exec_data["ceoann"] == "CEO"].copy()
print(f"CEO-year rows: {len(ceos):,}")

# ── 4. Holder67 proxy ─────────────────────────────────────────────────────────
# = 1 if CEO holds exercisable in-the-money options (est value > 0) in that year
ceos["holder67_year"] = 0
mask = (
    ceos["opt_unex_exer_est_val"].notna() &
    ceos["opt_unex_exer_num"].notna() &
    (ceos["opt_unex_exer_num"] > 0) &
    (ceos["opt_unex_exer_est_val"] > 0)
)
ceos.loc[mask, "holder67_year"] = 1

# ── 5. Longholder proxy ───────────────────────────────────────────────────────
# = 1 if CEO held exercisable options in their last year at the firm
ceos_sorted = ceos.sort_values(["gvkey", "execid", "year"])
last_year = ceos_sorted.groupby(["gvkey", "execid"])["year"].max().reset_index()
last_year.columns = ["gvkey", "execid", "last_year"]
ceos = ceos.merge(last_year, on=["gvkey", "execid"], how="left")

ceos["longholder_year"] = 0
lh_mask = (
    (ceos["year"] == ceos["last_year"]) &
    ceos["opt_unex_exer_est_val"].notna() &
    (ceos["opt_unex_exer_est_val"] > 0)
)
ceos.loc[lh_mask, "longholder_year"] = 1

# Longholder = 1 if flagged at least once during tenure
lh_by_ceo = ceos.groupby(["gvkey", "execid"])["longholder_year"].max().reset_index()
lh_by_ceo.columns = ["gvkey", "execid", "longholder"]
ceos = ceos.merge(lh_by_ceo, on=["gvkey", "execid"], how="left")

# ── 6. Match to deals ─────────────────────────────────────────────────────────
print("Matching to deals...")
results = []

for _, deal in deals.iterrows():
    deal_id  = deal["Deal ID"]
    gvkey    = deal.get("gvkey")
    ann_date = deal["Announcement Date"]

    if pd.isna(gvkey):
        results.append({"Deal ID": deal_id, "note": "no_gvkey"})
        continue

    gvkey_fmt = str(int(float(gvkey))).zfill(6)
    ann_year  = ann_date.year

    # Try year before announcement first, then announcement year
    firm_ceos = ceos[
        (ceos["gvkey"] == gvkey_fmt) &
        (ceos["year"] == ann_year - 1)
    ]
    if firm_ceos.empty:
        firm_ceos = ceos[
            (ceos["gvkey"] == gvkey_fmt) &
            (ceos["year"] == ann_year)
        ]

    if firm_ceos.empty:
        results.append({"Deal ID": deal_id, "gvkey": gvkey_fmt, "note": "no_exec_data"})
        continue

    ceo_row = firm_ceos.iloc[0]
    results.append({
        "Deal ID":    deal_id,
        "gvkey":      gvkey_fmt,
        "exec_year":  ceo_row["year"],
        "ceo_name":   ceo_row["exec_fullname"],
        "holder67":   int(ceo_row["holder67_year"]),
        "longholder": int(ceo_row["longholder"]),
        "salary":     ceo_row["salary"],
        "tdc1":       ceo_row["tdc1"],
        "note":       "ok"
    })

# ── 7. Summary ────────────────────────────────────────────────────────────────
df = pd.DataFrame(results)
ok = df[df["note"] == "ok"]

print(f"\n=== EXECUCOMP MATCH SUMMARY ===")
print(f"Deals matched:       {len(ok)} / {len(deals)}")
print(f"No GVKEY:            {(df['note']=='no_gvkey').sum()}")
print(f"No Execucomp data:   {(df['note']=='no_exec_data').sum()}")

print(f"\n=== OVERCONFIDENCE PROXIES ===")
print(f"Holder67   = 1: {ok['holder67'].sum()} deals ({ok['holder67'].mean()*100:.1f}%)")
print(f"Longholder = 1: {ok['longholder'].sum()} deals ({ok['longholder'].mean()*100:.1f}%)")

# ── 8. Save ───────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved: {OUTPUT_FILE}")