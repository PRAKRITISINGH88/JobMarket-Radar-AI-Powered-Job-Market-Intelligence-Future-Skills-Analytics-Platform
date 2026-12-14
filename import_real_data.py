"""Convert ANY real job-postings CSV (Kaggle / Naukri / LinkedIn exports) into the project format.

Usage (run from the project folder):
    python -m src.import_real_data path\\to\\your_file.csv
    python -m src.import_real_data file.csv --max-rows 50000 --dayfirst
    python -m src.import_real_data file.csv --map title="Job Title" description="Job Desc" date="Posted On"
    python -m src.import_real_data file.csv --assume-date 2026-06-01     (file has NO date column)

Then:  python run_pipeline.py      and      python start.py
"""
import argparse
import re
import shutil
import sys

import numpy as np
import pandas as pd

from .config import REAL

CANDIDATES = {
    "title": ["job_title", "jobtitle", "title", "job title", "position", "designation", "role", "job_role"],
    "description": ["description", "job_description", "job description", "jobdescription", "job_desc", "details", "description_snippet", "requirements"],
    "skills": ["skills", "key skills", "keyskills", "key_skills", "skill", "required_skills", "skills_required", "tagsandskills"],
    "company": ["company", "company_name", "companyname", "employer", "organization", "company name"],
    "city": ["location", "city", "job_location", "joblocation", "locations", "work_location"],
    "experience": ["experience", "experience_required", "exp", "job experience", "experience_range", "experience_years", "work_experience", "job experience required"],
    "salary": ["salary", "salary_range", "salary_lpa", "ctc", "pay", "salary offered", "salary_text"],
    "date": ["posted_date", "date_posted", "posted_at", "posted", "date", "posting_date", "post date", "posted on", "created_date", "listed_on", "first_posted_at", "scraped_at", "crawl_timestamp"],
    "industry": ["industry", "role_category", "category", "sector", "functional area", "industry_type", "functional_area"],
}

# role detection from the job title - ORDER MATTERS (first match wins)
ROLE_RULES = [
    ("AI/ML Engineer", ["machine learning", "ml engineer", "ai engineer", "ai/ml", "aiml", "deep learning", "nlp", "computer vision", "generative", "genai", "llm", "artificial intelligence"]),
    ("Data Scientist", ["data scien"]),
    ("Data Engineer", ["data engineer", "big data", "bigdata", "etl", "data pipeline", "data platform", "databricks", "snowflake"]),
    ("Business Analyst", ["business analy", "business system analy", "product analyst"]),
    ("Data Analyst", ["data analy", "bi developer", "bi analyst", "power bi", "tableau", "mis ", "reporting analy", "analytics", "insights analyst"]),
    ("Cloud Engineer", ["cloud", "devops", "sre", "site reliability", "aws", "azure", "gcp", "infrastructure", "platform engineer"]),
    ("Software Developer", ["software", "developer", "programmer", "full stack", "fullstack", "backend", "back end", "frontend", "front end",
                            "java ", "python", "react", ".net", "sde", "web develop"]),
]
# (substring -> (canonical city, lat, lon))
CITY_RULES = [
    (["bengaluru", "bangalore"], "Bengaluru", 12.97, 77.59), (["hyderabad", "secunderabad"], "Hyderabad", 17.38, 78.48),
    (["pune"], "Pune", 18.52, 73.86), (["chennai"], "Chennai", 13.08, 80.27),
    (["mumbai", "navi mumbai", "thane"], "Mumbai", 19.08, 72.88),
    (["delhi", "gurgaon", "gurugram", "noida", "ghaziabad", "faridabad", "greater noida"], "Delhi NCR", 28.61, 77.21),
    (["kolkata", "calcutta"], "Kolkata", 22.57, 88.36), (["ahmedabad"], "Ahmedabad", 23.02, 72.57),
    (["chandigarh", "mohali", "panchkula"], "Chandigarh", 30.73, 76.78), (["jaipur"], "Jaipur", 26.91, 75.79),
    (["ludhiana"], "Ludhiana", 30.90, 75.86), (["indore"], "Indore", 22.72, 75.86), (["kochi", "cochin"], "Kochi", 9.93, 76.27),
    (["coimbatore"], "Coimbatore", 11.02, 76.96), (["lucknow"], "Lucknow", 26.85, 80.95), (["nagpur"], "Nagpur", 21.15, 79.09),
    (["trivandrum", "thiruvananthapuram"], "Thiruvananthapuram", 8.52, 76.94), (["bhubaneswar"], "Bhubaneswar", 20.30, 85.82),
]


def find_col(df, key, overrides):
    if key in overrides:
        if overrides[key] not in df.columns:
            sys.exit(f"Column '{overrides[key]}' (for {key}) not found. Available: {list(df.columns)}")
        return overrides[key]
    lower = {c.lower().strip(): c for c in df.columns}
    for cand in CANDIDATES[key]:
        if cand in lower:
            return lower[cand]
    return None


def to_role(title):
    t = f" {str(title).lower()} "
    for role, kws in ROLE_RULES:
        # keyword must start at a word start (so "etl" does not match "metlife")
        if any(re.search(r"(?<![a-z0-9])" + re.escape(k), t) for k in kws):
            return role
    return None


def to_city(loc):
    t = str(loc).lower()
    for kws, name, lat, lon in CITY_RULES:
        if any(k in t for k in kws):
            return name, lat, lon
    return "Other", np.nan, np.nan


def parse_exp(x):
    m = re.findall(r"\d+(?:\.\d+)?", str(x))
    return float(m[0]) if m else np.nan  # minimum of ranges such as "2-5 yrs"


def parse_salary_lpa(x):
    s = str(x).lower().replace(",", "")
    if s in ("nan", "none", "") or "not disclosed" in s or "not specified" in s:
        return np.nan
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return np.nan
    v = float(np.mean(nums[:2]))
    if v >= 1000:          # rupees per year
        v = v / 1e5
    if "month" in s or "pm" in s.split():  # per month -> per year
        v = v * 12 / 1e5 if v >= 1000 else v
    return round(v, 2) if 0 < v <= 150 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--max-rows", type=int, default=50000, help="random sample size (keeps the pipeline fast)")
    ap.add_argument("--dayfirst", action="store_true", help="dates like 25/12/2025")
    ap.add_argument("--assume-date", help="use this date for every row if the file has no date column")
    ap.add_argument("--map", nargs="*", default=[], help='manual column mapping, e.g. title="Job Title"')
    ap.add_argument("--encoding", default=None)
    a = ap.parse_args()

    overrides = dict(m.split("=", 1) for m in a.map)
    try:
        raw = pd.read_csv(a.csv, encoding=a.encoding, low_memory=False, on_bad_lines="skip")
    except UnicodeDecodeError:
        raw = pd.read_csv(a.csv, encoding="latin-1", low_memory=False, on_bad_lines="skip")
    print(f"[import] read {len(raw):,} rows, columns: {list(raw.columns)}")

    col = {k: find_col(raw, k, overrides) for k in CANDIDATES}
    print("[import] detected columns:", {k: v for k, v in col.items()})
    if not col["title"]:
        sys.exit("Could not find the job TITLE column. Use --map title=\"<your column>\"")
    if not (col["description"] or col["skills"]):
        sys.exit("Need a description and/or skills column. Use --map description=\"<your column>\"")

    df = pd.DataFrame()
    df["job_title"] = raw[col["title"]].astype(str)
    # description + skills tags are combined so the NLP extractor sees both
    desc = raw[col["description"]].fillna("").astype(str) if col["description"] else ""
    sk = raw[col["skills"]].fillna("").astype(str) if col["skills"] else ""
    if col["skills"]:
        sk = sk.str.replace(r"[\[\]'\"]", "", regex=True)
        df["description"] = (desc + ". Skills: " + sk) if col["description"] else ("Skills: " + sk)
    else:
        df["description"] = desc
    df["company"] = raw[col["company"]].fillna("Unknown").astype(str) if col["company"] else "Unknown"
    df["industry"] = raw[col["industry"]].fillna("Unknown").astype(str) if col["industry"] else "Unknown"
    loc = raw[col["city"]] if col["city"] else pd.Series(["Other"] * len(raw))
    c3 = loc.map(to_city)
    df["city"], df["lat"], df["lon"] = c3.map(lambda x: x[0]), c3.map(lambda x: x[1]), c3.map(lambda x: x[2])
    df["experience_years"] = raw[col["experience"]].map(parse_exp) if col["experience"] else np.nan
    df["salary_lpa"] = raw[col["salary"]].map(parse_salary_lpa) if col["salary"] else np.nan

    if col["date"]:
        d = pd.to_datetime(raw[col["date"]], errors="coerce", dayfirst=a.dayfirst, utc=True).dt.tz_localize(None)
        df["posted_date"] = d.dt.strftime("%Y-%m-%d")
    elif a.assume_date:
        df["posted_date"] = a.assume_date
        print("[import] WARNING: no date column -> all rows share one date; trend/forecast pages will be empty.")
    else:
        sys.exit("No date column found. Trend analysis needs posting dates. Use --map date=\"<column>\" "
                 "or --assume-date YYYY-MM-DD (single snapshot; forecasting will be skipped).")

    df["role"] = df["job_title"].map(to_role)
    dropped = df["role"].isna().sum()
    df = df.dropna(subset=["role", "posted_date"])
    print(f"[import] kept {len(df):,} rows in the 6 target roles; dropped {dropped:,} other roles / bad dates")
    if df.empty:
        sys.exit("Nothing left after filtering. Check the title column and ROLE_RULES in this file.")
    if len(df) > a.max_rows:
        df = df.sample(a.max_rows, random_state=42)
        print(f"[import] sampled {a.max_rows:,} rows")
    df = df.reset_index(drop=True)
    df.insert(0, "job_id", range(len(df)))

    months = pd.to_datetime(df["posted_date"]).dt.to_period("M").nunique()
    print(f"[import] distinct months: {months} | cities: {df['city'].value_counts().head(6).to_dict()}")
    if months < 24:
        print("[import] NOTE: fewer than 24 months -> forecasting is skipped and trends use a shorter window.")

    from pathlib import Path
    out = REAL / f"converted_{Path(a.csv).stem}.csv"
    df.to_csv(out, index=False)
    print(f"[import] saved -> {out}\nNext:  python run_pipeline.py     (the pipeline loads every file in data/real/ automatically)")


if __name__ == "__main__":
    main()
