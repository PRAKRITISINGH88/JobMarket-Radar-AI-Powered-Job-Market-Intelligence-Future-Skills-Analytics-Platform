"""Step 7 - Curriculum Drift Analysis: which in-demand skills do course syllabi not cover?"""
import pandas as pd

from .config import CURRICULUM
from .skill_extraction import extract_skills

SAMPLE = [
    ("Programming in Python", "Python programming, data structures, algorithms, git"),
    ("Database Management Systems", "SQL, relational databases, MySQL, normalization"),
    ("Statistics for Data Science", "Statistics, hypothesis testing, probability, Excel"),
    ("Machine Learning", "Machine learning, scikit-learn, pandas, numpy, model evaluation"),
    ("Java Programming", "Core Java, OOP, collections"),
    ("Web Technologies", "HTML, CSS, JavaScript, REST APIs"),
    ("Big Data Analytics", "Hadoop, MapReduce, Hive"),
    ("Data Visualization", "Data visualization, Tableau, dashboards"),
    ("Operating Systems", "Linux, shell scripting, process management"),
    ("Soft Skills", "Communication skills, teamwork"),
]


def ensure_sample():
    if not CURRICULUM.exists():
        pd.DataFrame(SAMPLE, columns=["course", "topics"]).to_csv(CURRICULUM, index=False)


def drift(trends: pd.DataFrame) -> pd.DataFrame:
    """Edit data/curriculum/curriculum.csv with YOUR university syllabus (course, topics)."""
    ensure_sample()
    cur = pd.read_csv(CURRICULUM)
    covered = {}
    for course, topics in zip(cur["course"], cur["topics"]):
        for s in extract_skills(topics):
            covered.setdefault(s, []).append(course)
    t = trends[trends["status"] != "niche"].copy()
    t["covered"] = t["skill"].isin(covered).astype(int)
    t["covered_in"] = t["skill"].map(lambda s: "; ".join(covered.get(s, [])))
    t["gap_score"] = ((1 - t["covered"]) * t["share_all"]).round(3)
    t["outdated"] = ((t["covered"] == 1) & (t["status"] == "fading")).astype(int)
    return t[["skill", "category", "share_all", "status", "covered", "covered_in", "gap_score", "outdated"]].sort_values("gap_score", ascending=False).reset_index(drop=True)
