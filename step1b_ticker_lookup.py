import pandas as pd
import wrds

WRDS_USER = "alvaroamadeo"

# Companies where we know the correct ticker
known_tickers = {
    # From original deals_master_clean.xlsx (100% verified)
    "CEB, Inc.":                           "CEB",
    "DHI Group, Inc.":                     "DHX",
    "Lexmark International, Inc.":         "LXK",
    "PROS Holdings, Inc.":                 "PRG",
    "Transgenomic, Inc.":                  "TBIO",
    "Innovus Pharmaceuticals, Inc.":       "IDEV",
    "Superior Group of Cos., Inc.":        "SGC",
    "Maxar Intelligence, Inc.":            "MAXR",

    # Well-known public companies (high confidence)
    "AspenTech Corp.":                     "AZPN",
    "CA Technologies, Inc.":              "CA",
    "CSRA, Inc.":                          "CSRA",
    "Rocket Cos., Inc.":                   "RKT",
    "SPX Corp.":                           "SPXC",
    "Dayforce, Inc.":                      "CDAY",
    "Helix Technologies, Inc.":            "HLIX",
    "Asensus Surgical, Inc.":              "ASXC",
    "Fiscalnote Holdings, Inc.":           "NOTE",
    "TIBCO Software, Inc.":                "TIBX",
    "Amergent Hospitality Group, Inc.":    "AMHG",
    "BowFlex, Inc.":                       "BFX",
    "Sterling Bancorp, Inc. (Michigan)":   "SBT",
    "Mobivity Holdings Corp.":             "MFON",
    "Oncotelic Therapeutics, Inc.":        "OTLC",
    "Logiq, Inc.":                         "LGIQ",
    "X Corp. (United States)":             "TWTR",
}

# Companies to DROP (not in CRSP: private, foreign, or subsidiary)
to_drop = [
    "Hamilton Thorne Ltd.",            # TSX listed, not CRSP
    "LAMY",                            # Korean listed
    "Oath, Inc.",                      # Verizon subsidiary, private
    "UKG, Inc.",                       # private
    "Idemia Identity & Security USA LLC", # private
    "Newfold Digital Holdings Group, Inc.", # private
    "Hines Global Income Trust, Inc.", # private non-traded REIT
    "Teledyne FLIR LLC",               # subsidiary, not separately listed
    "Auctane, Inc.",                   # private
    "Empower AI, Inc.",                # private government contractor
]

print("Connecting to WRDS...")
db = wrds.Connection(wrds_username=WRDS_USER)
sn = db.raw_sql("""
    SELECT permno, comnam, ticker, ncusip, namedt, nameenddt
    FROM crsp.stocknames
    WHERE exchcd IN (1, 2, 3)
""", date_cols=["namedt", "nameenddt"])
db.close()
print(f"CRSP stocknames loaded: {len(sn):,} rows\n")

results = []
not_found = []

for company, ticker in known_tickers.items():
    match = sn[sn["ticker"] == ticker]
    if not match.empty:
        # Take most recent entry for this ticker
        mr = match.sort_values("nameenddt", ascending=False).iloc[0]
        results.append({
            "acquirer_name": company,
            "crsp_name":     mr["comnam"],
            "permno":        int(mr["permno"]),
            "ticker":        mr["ticker"],
            "cusip":         mr["ncusip"],
            "status":        "TICKER_CONFIRMED"
        })
        print(f"  ✓ {company:45s} → {ticker} → PERMNO {mr['permno']}")
    else:
        not_found.append(company)
        print(f"  ✗ {company:45s} → {ticker} NOT IN CRSP")

df_results = pd.DataFrame(results)
df_results.to_excel("permno_additional_overrides.xlsx", index=False)

print(f"\nConfirmed: {len(results)}")
print(f"Not found in CRSP: {len(not_found)}")
if not_found:
    print("  →", not_found)

# Save drop list
pd.DataFrame({"acquirer_name": to_drop, "reason": "not_in_crsp"}).to_excel("permno_drop_list.xlsx", index=False)
print(f"\nDrop list saved: {len(to_drop)} companies → permno_drop_list.xlsx")
print("\nNext: run step2_apply_permnos.py")
