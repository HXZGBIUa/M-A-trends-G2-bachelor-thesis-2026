import wrds
db = wrds.Connection(wrds_username="alvaroamadeo")
cols = db.raw_sql("""
    SELECT column_name 
    FROM information_schema.columns 
    WHERE table_schema = 'comp_execucomp' 
      AND table_name = 'anncomp'
    ORDER BY column_name
""")
db.close()
print(cols["column_name"].tolist())
