"""Step 8 - Load everything into the database used by the API (SQLite; zero setup)."""
import sqlite3

import pandas as pd

from .config import DB_PATH


def write(tables: dict):
    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as con:
        for name, df in tables.items():
            df.to_sql(name, con, index=False)
        con.execute("CREATE INDEX ix_js_job ON job_skills(job_id)")
        con.execute("CREATE INDEX ix_js_skill ON job_skills(skill)")
        con.execute("CREATE INDEX ix_jobs_role ON jobs(role)")
        con.execute("CREATE INDEX ix_jobs_city ON jobs(city)")
    print(f"[db] wrote {len(tables)} tables -> {DB_PATH}")
