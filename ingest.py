"""Step 1 - Load the REAL datasets in data/real/ and map them to ONE unified schema.

  indian_tech_jobs_*.csv     Naukri scrape, single snapshot date, rich skill tags + salary      -> jobs
  LinkedIn_Jobs_Data_India*  LinkedIn export (Mar-2023..Feb-2024, mostly Jan-2024)              -> jobs (tech roles only)
  Indian_Fresher_Salary*     500 fresher offers, no posting dates                               -> freshers (own table)

Unified columns: job_id, source, snapshot, job_title, role, company, industry, city, lat, lon,
experience_years, salary_lpa, posted_date, age_days, work_mode, company_size, description
"""
import html
import re

import numpy as np
import pandas as pd

from .config import REAL
from .import_real_data import to_city, to_role

NAUKRI_ROLE = {"Machine Learning Engineer": "AI/ML Engineer", "Python Developer": "Software Developer"}
LI_EXP = {"Internship": 0, "Entry level": 1, "Associate": 3, "Mid-Senior level": 6, "Director": 12, "Executive": 15}
COLS = ["source", "snapshot", "job_title", "role", "company", "industry", "city", "lat", "lon", "experience_years",
        "salary_lpa", "posted_date", "age_days", "work_mode", "company_size", "description"]


def _na(s):
    s = s.fillna("").astype(str).str.strip()
    return s.where(~s.str.lower().isin(["not available", "nan", "none", "n/a"]), "")


def norm_city(loc):
    if "remote" in str(loc).lower() and not any(k in str(loc).lower() for k in ("bangalore", "mumbai", "delhi")):
        return "Remote", np.nan, np.nan
    return to_city(loc)


def _rel_days(x):
    m = re.search(r"(\d+)\s*(minute|hour|day|week|month)", str(x).lower())
    if not m:
        return np.nan
    n, u = int(m.group(1)), m.group(2)
    return {"minute": 0, "hour": 0, "day": n, "week": 7 * n, "month": 30 * n}[u]


def load_naukri(path):
    r = pd.read_csv(path, low_memory=False)
    scraped = pd.to_datetime(r["scraped_at"], errors="coerce")
    days = pd.to_numeric(r["days_since_posted"], errors="coerce").fillna(0).clip(lower=0)
    skills, desc = _na(r["skills_required"]), _na(r["job_description"])
    text = (desc + " . Skills: " + skills).where(skills != "", desc).str.strip(" .")
    c3 = r["primary_city"].fillna(r["location"]).map(norm_city)
    sal = pd.to_numeric(r["salary_midpoint_lpa"], errors="coerce")
    sal = sal.where(r["salary_disclosed"].astype(bool) & sal.between(1, 150))
    df = pd.DataFrame({
        "source": "Naukri", "snapshot": f"Naukri {scraped.max():%b-%Y}", "job_title": r["job_title"].astype(str),
        "role": r["role_category"].map(lambda x: NAUKRI_ROLE.get(x, x)), "company": r["company_name"].fillna("Unknown"),
        "industry": "Unknown", "city": c3.map(lambda x: x[0]), "lat": c3.map(lambda x: x[1]), "lon": c3.map(lambda x: x[2]),
        "experience_years": pd.to_numeric(r["experience_min_yrs"], errors="coerce"), "salary_lpa": sal,
        "posted_date": (scraped - pd.to_timedelta(days, unit="D")).dt.strftime("%Y-%m-%d"), "age_days": days,
        "work_mode": r["work_mode"].fillna("Unknown"), "company_size": r["company_size_bucket"].fillna("Unknown"),
        "description": text})
    return df[COLS]


def load_linkedin(path):
    r = pd.read_csv(path)
    r["title"] = r["title"].map(lambda t: html.unescape(str(t)))
    r["role"] = r["title"].map(to_role)
    r = r.dropna(subset=["role"]).copy()
    pub = pd.to_datetime(r["publishedAt"], errors="coerce")
    scraped = pub.max()
    rel = r["postedTime"].map(_rel_days)
    pub = pub.fillna(scraped - pd.to_timedelta(rel.fillna(0), unit="D"))
    c3 = r["city"].map(norm_city)
    df = pd.DataFrame({
        "source": "LinkedIn", "snapshot": f"LinkedIn {scraped:%b-%Y}", "job_title": r["title"], "role": r["role"],
        "company": r["companyName"].fillna("Unknown"), "industry": r["sector"].fillna("Unknown"),
        "city": c3.map(lambda x: x[0]), "lat": c3.map(lambda x: x[1]), "lon": c3.map(lambda x: x[2]),
        "experience_years": r["experienceLevel"].map(LI_EXP), "salary_lpa": np.nan,
        "posted_date": pub.dt.strftime("%Y-%m-%d"), "age_days": (scraped - pub).dt.days,
        "work_mode": "Unknown", "company_size": "Unknown",
        "description": r["description"].fillna("").map(lambda t: html.unescape(str(t)))})
    return df[COLS]


def load_freshers(path):
    f = pd.read_csv(path)
    f["skills"] = f["skills"].fillna("")
    return f


def load_converted(path):
    """Files produced by `python -m src.import_real_data your.csv` (generic converter for any other dataset)."""
    r = pd.read_csv(path)
    d = pd.to_datetime(r["posted_date"], errors="coerce")
    top = d.max()
    out = pd.DataFrame({"source": "Custom", "snapshot": f"{path.stem.replace('converted_', '')} {top:%b-%Y}", "job_title": r["job_title"],
                        "role": r["role"], "company": r["company"], "industry": r.get("industry", "Unknown"), "city": r["city"],
                        "lat": r["lat"], "lon": r["lon"], "experience_years": r["experience_years"], "salary_lpa": r["salary_lpa"],
                        "posted_date": d.dt.strftime("%Y-%m-%d"), "age_days": (top - d).dt.days, "work_mode": "Unknown",
                        "company_size": "Unknown", "description": r["description"]})
    return out[COLS]


def find(pattern):
    hits = sorted(REAL.glob(pattern))
    return hits[0] if hits else None


def load_all():
    """Returns (jobs, freshers, dataset_info)."""
    frames, info, fresh = [], [], None
    p = find("indian_tech_jobs*.csv")
    if p:
        d = load_naukri(p)
        frames.append(d)
        info.append({"name": "Naukri India tech jobs", "file": p.name, "rows_loaded": len(d), "used_for": "skills, salary model, momentum, locations",
                     "period": f"single scrape {d['snapshot'].iat[0]}", "note": "One snapshot date: posting age is relative (days since posted); only ~12% of rows disclose salary."})
    p = find("LinkedIn*.csv") or find("LinkedIn*.zip")
    if p:
        d = load_linkedin(p)
        frames.append(d)
        info.append({"name": "LinkedIn Jobs India", "file": p.name, "rows_loaded": len(d), "used_for": "skills, roles, locations, 2024 snapshot",
                     "period": f"{d['posted_date'].min()} to {d['posted_date'].max()}", "note": "Only tech/data-role titles kept; ~60% of rows are from Jan-2024, so no usable monthly series."})
    for p in sorted(REAL.glob("converted_*.csv")):
        d = load_converted(p)
        frames.append(d)
        info.append({"name": f"Custom: {p.stem.replace('converted_', '')}", "file": p.name, "rows_loaded": len(d), "used_for": "skills, roles, locations",
                     "period": f"{d['posted_date'].min()} to {d['posted_date'].max()}", "note": "Added with src.import_real_data."})
    p = find("Indian_Fresher*.csv")
    if p:
        fresh = load_freshers(p)
        info.append({"name": "Indian fresher salary & skills", "file": p.name, "rows_loaded": len(fresh), "used_for": "Fresher page only",
                     "period": "no posting dates (graduation years 2023-2025)", "note": "Salary shows ~no relationship with degree, company type or internships - treated descriptively only."})
    if not frames:
        raise SystemExit("No datasets found in data/real/. Put your CSV files there.")
    jobs = pd.concat(frames, ignore_index=True)
    jobs.insert(0, "job_id", range(len(jobs)))
    return jobs, fresh, info
