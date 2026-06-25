import re, time
import pandas as pd
import wrds
import yfinance as yf
from rapidfuzz import process, fuzz

DEALS_FILE   = "deals_master_clean_new.xlsx"
WRDS_USER    = "alvaroamadeo"
FUZZY_AUTO   = 95   # score for auto-accept from name matching
FUZZY_MIN    = 80   # minimum score to attempt ticker confirmation

STRIP = re.compile(
    r'\b(inc|corp|co|ltd|llc|plc|sa|nv|ag|se|lp|llp|holdings|holding|'
    r'group|technologies|technology|systems|solutions|services|'
    r'international|enterprises|partners|associates|communications|'
    r'the|and|of|&)\b\.?', re.IGNORECASE
)

def clean(name):
    if not isinstance(name, str): return ""
    name = name.upper().strip()
    name = re.sub(r'[^\w\s]', ' ', name)
    name = STRIP.sub(' ', name)
    return re.sub(r'\s+', ' ', name).strip()

def yf_ticker_search(company_name):
    """Search Yahoo Finance for a company and return best US equity ticker."""
    try:
        results = yf.Search(company_name, max_results=5).quotes
        for r in results:
            # Prefer US-listed equities (no dot in ticker = US exchange)
            ticker = r.get('symbol', '')
            type_  = r.get('quoteType', '')
            exch   = r.get('exchange', '')
            if type_ == 'EQUITY' and '.' not in ticker and exch in ('NYQ','NMS','NGM','NCM','ASE','PCX','NYSEArca'):
                return ticker
        # Fallback: return first equity regardless of exchange
        for r in results:
            if r.get('quoteType') == 'EQUITY':
                return r.get('symbol', '')
    except Exception:
        pass
    return None

# ── 1. Load deals ─────────────────────────────────────────────────────────────
deals = pd.read_excel(DEALS_FILE, dtype={"Deal ID": str})
deals["Announcement Date"] = pd.to_datetime(deals["Announcement Date"])
acquirers = (
    deals.groupby("Company Name (Buyer/Investor)")["Announcement Date"]
    .min().reset_index()
    .rename(columns={"Company Name (Buyer/Investor)": "acquirer_name",
                     "Announcement Date": "ann_date"})
)
print(f"Unique acquirers: {len(acquirers)}")

# ── 2. Pull CRSP stocknames ───────────────────────────────────────────────────
print("Connecting to WRDS...")
db = wrds.Connection(wrds_username=WRDS_USER)
sn = db.raw_sql("""
    SELECT permno, comnam, ticker, ncusip, namedt, nameenddt
    FROM crsp.stocknames
    WHERE exchcd IN (1, 2, 3)
""", date_cols=["namedt", "nameenddt"])
db.close()
sn["comnam_clean"] = sn["comnam"].apply(clean)
print(f"CRSP stocknames: {len(sn):,} rows")

# ── 3. Pass 1 — Fuzzy name match ─────────────────────────────────────────────
print("\nPass 1: Fuzzy name matching...")
acquirers["name_clean"] = acquirers["acquirer_name"].apply(clean)
results = {}

for _, row in acquirers.iterrows():
    name, ann_dt = row["name_clean"], row["ann_date"]
    window = sn[
        (sn["namedt"]    <= ann_dt + pd.DateOffset(years=2)) &
        (sn["nameenddt"] >= ann_dt - pd.DateOffset(years=2))
    ]
    if len(window) < 10:
        window = sn
    match = process.extractOne(name, window["comnam_clean"].tolist(), scorer=fuzz.token_sort_ratio)
    if match:
        mr = window[window["comnam_clean"] == match[0]].iloc[0]
        results[row["acquirer_name"]] = {
            "crsp_name": mr["comnam"], "permno": int(mr["permno"]),
            "ticker": mr["ticker"], "cusip": mr["ncusip"],
            "score": match[1],
            "method": "FUZZY_AUTO" if match[1] >= FUZZY_AUTO else "NEEDS_CONFIRM"
        }
    else:
        results[row["acquirer_name"]] = {"score": 0, "method": "UNMATCHED"}

auto_done  = {k: v for k, v in results.items() if v["method"] == "FUZZY_AUTO"}
need_check = {k: v for k, v in results.items() if v["method"] != "FUZZY_AUTO"}
print(f"  Auto confirmed:  {len(auto_done)}")
print(f"  Need Pass 2:     {len(need_check)}")

# ── 4. Pass 2 — Yahoo Finance ticker → exact CRSP ticker match ───────────────

confirmed_via_ticker = {}
still_missing = {}

for i, (company, prev) in enumerate(need_check.items()):
    ticker = yf_ticker_search(company)
    time.sleep(0.3)  # be polite to Yahoo API

    if ticker:
        # Exact ticker match in CRSP (date-aware)
        ann_dt = acquirers[acquirers["acquirer_name"] == company]["ann_date"].iloc[0]
        window = sn[
            (sn["namedt"]    <= ann_dt + pd.DateOffset(years=2)) &
            (sn["nameenddt"] >= ann_dt - pd.DateOffset(years=2))
        ]
        if len(window) < 10:
            window = sn
        match = window[window["ticker"] == ticker]
        if not match.empty:
            mr = match.iloc[0]
            confirmed_via_ticker[company] = {
                "crsp_name": mr["comnam"], "permno": int(mr["permno"]),
                "ticker": mr["ticker"], "cusip": mr["ncusip"],
                "score": 100, "method": "TICKER_MATCH"
            }
            status = f"✓ {ticker} → PERMNO {mr['permno']}"
        else:
            # Ticker found on Yahoo but not in CRSP window — try full table
            match_full = sn[sn["ticker"] == ticker]
            if not match_full.empty:
                mr = match_full.sort_values("nameenddt", ascending=False).iloc[0]
                confirmed_via_ticker[company] = {
                    "crsp_name": mr["comnam"], "permno": int(mr["permno"]),
                    "ticker": mr["ticker"], "cusip": mr["ncusip"],
                    "score": 95, "method": "TICKER_MATCH_FULL"
                }
                status = f"✓ {ticker} → PERMNO {mr['permno']} (full table)"
            else:
                still_missing[company] = {"yf_ticker": ticker, "note": "ticker not in CRSP"}
                status = f"✗ {ticker} found but not in CRSP"
    else:
        still_missing[company] = {"yf_ticker": None, "note": "not found on Yahoo Finance"}
        status = "✗ not found on Yahoo Finance"

    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(need_check)}] processed...")

print(f"\n  Ticker-confirmed: {len(confirmed_via_ticker)}")
print(f"  Still missing:    {len(still_missing)}")

# ── 5. Combine and save ───────────────────────────────────────────────────────
all_matched = {**auto_done, **confirmed_via_ticker}

df_matched = pd.DataFrame([
    {"acquirer_name": k, **v} for k, v in all_matched.items()
])
df_missing = pd.DataFrame([
    {"acquirer_name": k, **v} for k, v in still_missing.items()
])

df_matched.to_excel("permno_all_matches.xlsx", index=False)
df_missing.to_excel("permno_still_missing.xlsx", index=False)

print(f"\n{'='*50}")
print(f"TOTAL MATCHED:   {len(df_matched)} / {len(acquirers)}")
print(f"STILL MISSING:   {len(df_missing)}")
print(f"{'='*50}")
print("Outputs: permno_all_matches.xlsx, permno_still_missing.xlsx")