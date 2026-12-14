"""Loads the trained models (models/*.joblib) and serves predictions. Plain functions - no web framework needed."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS
from src.predict import encode_rows

from . import queries as q


@lru_cache(maxsize=1)
def _salary():
    f = MODELS / "salary.joblib"
    if not f.exists():
        raise FileNotFoundError("Salary model not found. Run:  python run_pipeline.py")
    return joblib.load(f)


@lru_cache(maxsize=1)
def _role():
    f = MODELS / "role.joblib"
    if not f.exists():
        raise FileNotFoundError("Role model not found. Run:  python run_pipeline.py")
    return joblib.load(f)


def salary_options():
    m = _salary()["meta"]
    return {"roles": m["roles"], "cities": m["cities"] + ["Other"], "work_modes": m["work_modes"],
            "company_sizes": m["company_sizes"], "skills": m["skills"], "defaults": m["defaults"]}


def _salary_point(role, city, exp, work_mode, size, skills):
    b = _salary()
    row = pd.DataFrame([{"role": role, "city": city, "experience_years": float(exp), "work_mode": work_mode, "company_size": size, "skills": list(skills)}])
    X = encode_rows(row, b["meta"])
    lo, mid, hi = (float(np.exp(b["models"][a].predict(X)[0])) for a in (0.1, 0.5, 0.9))
    return min(lo, mid), mid, max(hi, mid)


def predict_salary(role, city, experience, work_mode, company_size, skills):
    meta = _salary()["meta"]
    if role not in meta["roles"]:
        raise ValueError(f"Unknown role '{role}'. Choose one of {meta['roles']}")
    known = [s for s in skills if s in meta["skills"]]
    lo, mid, hi = _salary_point(role, city, experience, work_mode, company_size, known)
    return {"p10_lpa": round(lo, 1), "median_lpa": round(mid, 1), "p90_lpa": round(hi, 1),
            "skills_used": known, "skills_ignored": [s for s in skills if s not in meta["skills"]],
            "note": "80% range learned from ~2.3k Naukri postings that DISCLOSE salary; employers that hide salary may pay differently."}


def career_advice(skills, target_role=None, experience=2.0, top_gaps=12):
    r = _role()
    vec = np.array([[1.0 if s in skills else 0.0 for s in r["skills"]]])
    if vec.sum() == 0:
        raise ValueError("Select at least one skill the model knows.")
    P = r["model"].predict_proba(vec)[0]
    ranking = sorted(zip(r["classes"], P), key=lambda x: -x[1])
    roles = [{"role": c, "probability_pct": round(float(p) * 100, 1)} for c, p in ranking]
    target = target_role if target_role in r["classes"] else ranking[0][0]
    prof = q._q("SELECT skill, share FROM role_profile WHERE role = ? ORDER BY share DESC", [target])
    owned = set(skills)
    sal = _salary()["meta"]
    d = sal["defaults"]
    base = None
    if target in sal["roles"]:
        base = _salary_point(target, d["city"], experience, d["work_mode"], d["company_size"], [s for s in skills if s in sal["skills"]])[1]
    gaps = []
    for row in prof:
        if row["skill"] in owned or row["share"] < 3:
            continue
        uplift = None
        if base is not None and row["skill"] in sal["skills"]:
            mid = _salary_point(target, d["city"], experience, d["work_mode"], d["company_size"], [s for s in skills if s in sal["skills"]] + [row["skill"]])[1]
            uplift = round(mid - base, 2)
        gaps.append({"skill": row["skill"], "role_demand_pct": row["share"], "salary_uplift_lpa": uplift})
    top10 = [p["skill"] for p in prof[:10]]
    return {"role_fit": roles, "target_role": target, "skills_known_to_model": [s for s in skills if s in r["skills"]],
            "skills_ignored": [s for s in skills if s not in r["skills"]], "top10_role_skills_you_have": [s for s in top10 if s in owned],
            "coverage_pct": round(len([s for s in top10 if s in owned]) / max(len(top10), 1) * 100),
            "learn_next": gaps[:top_gaps],
            "note": "Uplift = change in the model's predicted salary when the skill is added: an association, not a guarantee."}


def career_options():
    r = _role()
    return {"roles": r["classes"], "skills": r["skills"]}
