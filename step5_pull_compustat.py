import pandas as pd
import numpy as np
import wrds

WRDS_USER  = "alvaroamadeo"
DEALS_FILE = "deals_master_final.xlsx"
RETURNS_FILE = "crsp_returns.csv"
OUTPUT_FILE  = "compustat_controls.csv"

# ── 1. Load deals ─────────────────────────────────────────────────────────────
deals = pd.read_excel(DEALS_FILE)
deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])
deals["PERMNO"] = deals["PERMNO"].astype(int)
permnos = deals["PERMNO"].unique().tolist()
print(f"Unique PERMNOs: {len(permnos)}")

# ── 2. Connect to WRDS ────────────────────────────────────────────────────────
print("Connecting to WRDS...")
db = wrds.Connection(wrds_username=WRDS_USER)

# ── 3. Get GVKEY via CCM link table ──────────────────────────────────────────
print("Pulling CRSP-Compustat link (CCM)...")
permno_str = ",".join(str(p) for p in permnos)

ccm = db.raw_sql(f"""
    SELECT lpermno AS permno, gvkey, linkdt, linkenddt, linktype, linkprim
    FROM crsp.ccmxpf_linktable
    WHERE lpermno IN ({permno_str})
      AND linktype IN ('LU','LC')
      AND linkprim IN ('P','C')
""", date_cols=["linkdt","linkenddt"])

print(f"CCM links found: {len(ccm)}")

# ── 4. Pull Compustat annual fundamentals ────────────────────────────────────
print("Pulling Compustat annual fundamentals...")

gvkeys = ccm["gvkey"].unique().tolist()
gvkey_str = "','".join(gvkeys)

comp = db.raw_sql(f"""
    SELECT gvkey, fyear, datadate,
           at, ceq, dltt, dlc, che, sale, ib,
           csho, prcc_f
    FROM comp.funda
    WHERE gvkey IN ('{gvkey_str}')
      AND indfmt = 'INDL'
      AND datafmt = 'STD'
      AND popsrc = 'D'
      AND consol = 'C'
      AND fyear BETWEEN 2007 AND 2025
    ORDER BY gvkey, fyear
""", date_cols=["datadate"])

print(f"Compustat rows: {len(comp):,}")
db.close()

# ── 5. Load CRSP returns for market cap ──────────────────────────────────────
print("Loading CRSP returns for market cap...")
crsp = pd.read_csv(RETURNS_FILE, parse_dates=["date"])
crsp["permno"] = crsp["permno"].astype(int)
crsp["market_cap"] = crsp["prc"].abs() * crsp["shrout"]  # shrout in thousands

# ── 6. Match each deal to fiscal year before announcement ────────────────────
print("Matching deals to fiscal year before announcement...")

results = []

for _, deal in deals.iterrows():
    permno   = deal["PERMNO"]
    ann_date = deal["Announcement Date"]
    deal_id  = deal["Deal ID"]
    deal_size = deal["Deal Size (USD, MM)"]

    # Find GVKEY for this PERMNO active at announcement date
    link = ccm[
        (ccm["permno"] == permno) &
        (ccm["linkdt"] <= ann_date) &
        ((ccm["linkenddt"] >= ann_date) | ccm["linkenddt"].isna())
    ]

    if link.empty:
        # Fallback: any link for this PERMNO
        link = ccm[ccm["permno"] == permno]

    if link.empty:
        results.append({"Deal ID": deal_id, "PERMNO": permno,
                        "Announcement Date": ann_date, "note": "no_ccm_link"})
        continue

    gvkey = link.iloc[0]["gvkey"]

    # Get fiscal year before announcement
    firm_comp = comp[comp["gvkey"] == gvkey].copy()
    firm_comp = firm_comp[firm_comp["datadate"] < ann_date]

    if firm_comp.empty:
        results.append({"Deal ID": deal_id, "PERMNO": permno,
                        "Announcement Date": ann_date, "note": "no_compustat"})
        continue

    # Most recent fiscal year before announcement
    row = firm_comp.sort_values("datadate").iloc[-1]

    # Market cap from CRSP: closest date before announcement
    firm_crsp = crsp[crsp["permno"] == permno]
    firm_crsp = firm_crsp[firm_crsp["date"] <= ann_date]

    if not firm_crsp.empty:
        mktcap = firm_crsp.sort_values("date").iloc[-1]["market_cap"] / 1000  # convert to MM
    else:
        mktcap = np.nan

    # Construct variables
    at   = row["at"] if pd.notna(row["at"]) and row["at"] > 0 else np.nan
    ceq  = row["ceq"]
    dltt = float(row["dltt"]) if pd.notna(row["dltt"]) else 0
    dlc  = float(row["dlc"]) if pd.notna(row["dlc"]) else 0
    debt = dltt + dlc
    che  = row["che"]  if pd.notna(row["che"])  else np.nan
    sale = row["sale"] if pd.notna(row["sale"]) else np.nan
    ib   = float(row["ib"]) if pd.notna(row["ib"]) else np.nan

    leverage   = debt / at if pd.notna(at) and at > 0 else np.nan
    log_assets = np.log(at) if pd.notna(at) and at > 0 else np.nan
    tobin_q    = (mktcap + debt) / at if pd.notna(mktcap) and pd.notna(at) and at > 0 else np.nan
    rel_size   = deal_size / mktcap if pd.notna(mktcap) and mktcap > 0 else np.nan
    roa        = ib / at if pd.notna(ib) and pd.notna(at) and at > 0 else np.nan

    results.append({
        "Deal ID":          deal_id,
        "PERMNO":           permno,
        "gvkey":            gvkey,
        "Announcement Date": ann_date,
        "fiscal_year":      row["fyear"],
        "datadate":         row["datadate"],
        "at":               at,
        "ceq":              ceq,
        "debt":             debt,
        "che":              che,
        "sale":             sale,
        "ib":               ib,
        "market_cap_mm":    mktcap,
        "leverage":         leverage,
        "log_assets":       log_assets,
        "tobin_q":          tobin_q,
        "rel_size":         rel_size,
        "roa":              roa,
        "note":             "ok"
    })

# ── 7. Summary ────────────────────────────────────────────────────────────────
df = pd.DataFrame(results)
ok = df[df["note"] == "ok"]

print(f"\n=== COMPUSTAT MATCH SUMMARY ===")
print(f"Deals matched:       {len(ok)} / {len(deals)}")
print(f"No CCM link:         {(df['note']=='no_ccm_link').sum()}")
print(f"No Compustat data:   {(df['note']=='no_compustat').sum()}")

print(f"\n=== KEY VARIABLE STATS ===")
for var in ["leverage","log_assets","tobin_q","rel_size","roa"]:
    print(f"{var:12s}: mean={ok[var].mean():.3f}, "
          f"median={ok[var].median():.3f}, "
          f"missing={ok[var].isna().sum()}")

# ── 8. Save ───────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved: {OUTPUT_FILE}")