"""Generate a realistic SYNTHETIC India-focused job-posting dataset.

Why synthetic? Real postings can't be redistributed in a zip and scraping is
restricted. The generator bakes in realistic trends (GenAI rising, Hadoop falling,
seasonality, city/role differences) so every downstream module has real work to do.

To use REAL data (e.g. from Kaggle), see docs/USING_REAL_DATA.md - you only need a CSV
with the same columns as data/raw/job_postings_raw.csv.
"""
import numpy as np
import pandas as pd

from .config import END_MONTH, N_JOBS, RAW_JOBS, SEED, START_MONTH
from .skills_taxonomy import SKILL_CATEGORY, TAXONOMY

ROLE_SKILLS = {
    "Data Analyst": {"SQL": 9, "Excel": 8, "Power BI": 7, "Tableau": 4, "Python": 6, "Statistics": 4,
                     "Data Visualization": 4, "Communication": 4, "Looker": 1, "Pandas": 3, "ETL": 2,
                     "Problem Solving": 3, "A/B Testing": 1.5, "Generative AI": 0.2},
    "Data Scientist": {"Python": 9, "Machine Learning": 8, "SQL": 6, "Statistics": 6, "Pandas": 5,
                       "Scikit-learn": 5, "Deep Learning": 3, "NLP": 3, "TensorFlow": 2, "PyTorch": 2,
                       "R": 2, "A/B Testing": 2, "Data Visualization": 3, "Communication": 3,
                       "Generative AI": 0.3, "LLM": 0.2, "Hadoop": 1.2, "Spark": 2, "Problem Solving": 3},
    "AI/ML Engineer": {"Python": 9, "Machine Learning": 8, "Deep Learning": 6, "PyTorch": 4, "TensorFlow": 4,
                       "NLP": 4, "Computer Vision": 3, "MLOps": 1.5, "Docker": 3, "AWS": 3, "Git": 3,
                       "Generative AI": 0.4, "LLM": 0.3, "LangChain": 0.08, "FastAPI": 1.5, "Kubernetes": 1,
                       "Problem Solving": 2},
    "Software Developer": {"Java": 7, "JavaScript": 6, "Python": 5, "SQL": 5, "React": 4, "Spring Boot": 4,
                           "REST APIs": 5, "Git": 5, "Data Structures": 4, "Docker": 3, "TypeScript": 2.5,
                           "MongoDB": 2, "CI/CD": 2, "Teamwork": 3, "C++": 2, "Go": 1, "Communication": 3,
                           "Generative AI": 0.12},
    "Cloud Engineer": {"AWS": 9, "Azure": 6, "GCP": 4, "Docker": 5, "Kubernetes": 5, "Terraform": 3,
                       "Linux": 5, "CI/CD": 5, "Python": 4, "Git": 3, "Problem Solving": 2,
                       "Communication": 2, "Leadership": 1, "MLOps": 0.3},
    "Data Engineer": {"SQL": 9, "Python": 8, "Spark": 6, "Airflow": 4, "ETL": 6, "Kafka": 3, "AWS": 5,
                      "Azure": 3, "Snowflake": 1.5, "Databricks": 0.8, "dbt": 0.3, "Hadoop": 3, "Hive": 2.5,
                      "Data Warehousing": 4, "Scala": 1.5, "GCP": 2, "Git": 2, "Teamwork": 2},
}
# monthly log-growth of each skill's weight (positive = emerging, negative = declining)
GROWTH = {"Generative AI": 0.04, "LLM": 0.043, "LangChain": 0.05, "Databricks": 0.045, "Snowflake": 0.03,
          "dbt": 0.05, "MLOps": 0.035, "FastAPI": 0.03, "Kubernetes": 0.015, "Terraform": 0.015,
          "TypeScript": 0.015, "Power BI": 0.01, "Looker": 0.01, "Hadoop": -0.04, "Hive": -0.03,
          "MapReduce": -0.03, "Scala": -0.015, "R": -0.012, "TensorFlow": -0.01, "Excel": -0.004}

CITIES = {  # name: (weight, lat, lon, salary multiplier, AI-skill bias)
    "Bengaluru": (24, 12.97, 77.59, 1.20, 1.35), "Hyderabad": (15, 17.38, 78.48, 1.10, 1.15),
    "Pune": (12, 18.52, 73.86, 1.00, 1.00), "Chennai": (9, 13.08, 80.27, 0.97, 0.95),
    "Mumbai": (10, 19.08, 72.88, 1.15, 0.95), "Delhi NCR": (17, 28.61, 77.21, 1.10, 1.05),
    "Kolkata": (4, 22.57, 88.36, 0.85, 0.80), "Ahmedabad": (3, 23.02, 72.57, 0.85, 0.80),
    "Chandigarh": (3, 30.73, 76.78, 0.90, 0.85), "Jaipur": (3, 26.91, 75.79, 0.80, 0.75),
}
INDUSTRIES = ["IT Services", "Banking & Finance", "E-commerce", "Healthcare", "Telecom",
              "Manufacturing", "EdTech", "Consulting"]
ROLE_WEIGHT = {"Data Analyst": 22, "Data Scientist": 15, "AI/ML Engineer": 12, "Software Developer": 30,
               "Cloud Engineer": 11, "Data Engineer": 10}
ROLE_SALARY = {"Data Analyst": 5.5, "Data Scientist": 9, "AI/ML Engineer": 11, "Software Developer": 7,
               "Cloud Engineer": 9, "Data Engineer": 9.5}
PREFIX = ["Nimbus", "Quanta", "Zenith", "Orbit", "Vertex", "Lumen", "Apex", "Nova", "Helix", "Pinnacle",
          "Sapphire", "Cobalt", "Aurora", "Meridian", "Catalyst", "Falcon", "Indus", "Bharat", "Ganga", "Vega"]
SUFFIX = ["Technologies", "Analytics", "Systems", "Solutions", "Labs", "Digital", "Software", "Consulting"]
TEMPLATES = [
    "Strong hands-on experience with {s} is required.", "You will work extensively with {s} on daily tasks.",
    "Proficiency in {s} is a must have.", "Good working knowledge of {s} is expected.",
    "Experience using {s} in production environments.", "Familiarity with {s} will be an added advantage.",
    "Responsibilities include building solutions using {s}.", "Demonstrated expertise in {s}.",
]
SOFT_TEMPLATES = ["Excellent {s} are essential for this role.", "We value {s}.", "Candidates should demonstrate {s}."]


def _months():
    return pd.period_range(START_MONTH, END_MONTH, freq="M")


def generate(n_jobs: int = N_JOBS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = _months()
    T = len(months)
    # posting volume grows over time with a mild hiring seasonality
    vol = np.array([1 + 0.012 * t + 0.12 * np.sin(2 * np.pi * (m.month - 2) / 12) for t, m in enumerate(months)])
    month_idx = rng.choice(T, size=n_jobs, p=vol / vol.sum())

    roles, rw = list(ROLE_WEIGHT), np.array(list(ROLE_WEIGHT.values()), float)
    cities, cw = list(CITIES), np.array([CITIES[c][0] for c in CITIES], float)
    companies = [f"{p} {s}" for p in PREFIX for s in SUFFIX]
    ai_skills = {s for s, c in SKILL_CATEGORY.items() if c == "AI & ML"}
    rows = []
    for jid in range(n_jobs):
        t = int(month_idx[jid])
        role = rng.choice(roles, p=rw / rw.sum())
        city = rng.choice(cities, p=cw / cw.sum())
        exp = int(np.clip(rng.gamma(2.2, 1.6), 0, 12))
        pool = ROLE_SKILLS[role]
        names = list(pool)
        w = np.array([pool[s] * np.exp(GROWTH.get(s, 0) * t) *
                      (CITIES[city][4] if s in ai_skills else 1) for s in names])
        k = int(rng.integers(5, 10))
        k = min(k, len(names))
        chosen = list(rng.choice(names, size=k, replace=False, p=w / w.sum()))
        sentences = []
        for s in chosen:
            alias = str(rng.choice(TAXONOMY[s][1]))
            alias = alias.upper() if len(alias) <= 3 and rng.random() < .6 else alias.title() if rng.random() < .5 else alias
            tmpl = rng.choice(SOFT_TEMPLATES if SKILL_CATEGORY[s] == "Soft Skills" else TEMPLATES)
            sentences.append(str(tmpl).format(s=alias))
        rng.shuffle(sentences)
        intro = f"We are hiring a {role} to join our {rng.choice(INDUSTRIES)} team in {city}. "
        outro = f" Minimum {exp} years of experience. Apply now."
        desc = intro + " ".join(sentences) + outro
        salary = ROLE_SALARY[role] * CITIES[city][3] + 1.4 * exp + rng.normal(0, 1.2)
        title = str(rng.choice([role, f"Senior {role}", f"Junior {role}", f"{role} - Remote"])) if rng.random() < .5 else role
        rows.append({
            "job_id": jid, "job_title": title, "role": role, "company": str(rng.choice(companies)),
            "industry": str(rng.choice(INDUSTRIES)), "city": city, "lat": CITIES[city][1], "lon": CITIES[city][2],
            "experience_years": exp, "salary_lpa": round(max(salary, 2.0), 2),
            "posted_date": (months[t].to_timestamp() + pd.Timedelta(days=int(rng.integers(0, 28)))).strftime("%Y-%m-%d"),
            "description": desc, "skills_truth": "|".join(sorted(chosen)),
        })
    df = pd.DataFrame(rows)
    # inject realistic messiness so preprocessing has real work
    df.loc[df.sample(frac=0.03, random_state=1).index, "salary_lpa"] = np.nan
    df.loc[df.sample(frac=0.01, random_state=2).index, "description"] = ""
    df.loc[df.sample(frac=0.01, random_state=3).index, "city"] = df["city"].str.upper()
    df.loc[df.sample(frac=0.02, random_state=4).index, "description"] = "<p>" + df["description"] + "</p>"
    dupes = df.sample(frac=0.02, random_state=5)
    return pd.concat([df, dupes], ignore_index=True)


def main():
    df = generate()
    df.to_csv(RAW_JOBS, index=False)
    print(f"[generate] wrote {len(df):,} raw postings -> {RAW_JOBS}")


if __name__ == "__main__":
    main()
