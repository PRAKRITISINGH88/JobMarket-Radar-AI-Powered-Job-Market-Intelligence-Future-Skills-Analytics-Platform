"""Step 2 - Data cleaning & preprocessing."""
import re

import pandas as pd

from .config import CLEAN_JOBS, RAW_JOBS


def exp_band(y: float) -> str:
    if y < 1:
        return "Fresher (0-1)"
    if y < 3:
        return "Junior (1-3)"
    if y < 6:
        return "Mid (3-6)"
    return "Senior (6+)"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.copy()
    df["description"] = (df["description"].fillna("").astype(str)
                         .str.replace(r"<[^>]+>", " ", regex=True)
                         .str.replace(r"\s+", " ", regex=True).str.strip())
    df["city"] = df["city"].fillna("Unknown").str.strip().str.title().replace({"Delhi Ncr": "Delhi NCR"})
    df["posted_date"] = pd.to_datetime(df["posted_date"], errors="coerce")
    df = df.dropna(subset=["posted_date"])
    df = df[df["description"].str.len() > 15]                     # drop empty descriptions
    df = df.drop_duplicates(subset=["job_title", "company", "city", "posted_date", "description"])
    df["experience_years"] = pd.to_numeric(df["experience_years"], errors="coerce").fillna(0).clip(0, 30)
    df["exp_band"] = df["experience_years"].apply(exp_band)
    # salary is NOT imputed: most real postings do not disclose it and invented values would bias the salary model
    df["salary_disclosed"] = df["salary_lpa"].notna().astype(int)
    df["month"] = df["posted_date"].dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m")
    df = df.reset_index(drop=True)
    print(f"[preprocess] {n0:,} -> {len(df):,} rows after cleaning")
    return df


def main():
    df = clean(pd.read_csv(RAW_JOBS))
    df.to_csv(CLEAN_JOBS, index=False)
    print(f"[preprocess] saved -> {CLEAN_JOBS}")


if __name__ == "__main__":
    main()
