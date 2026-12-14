"""All database logic lives here as plain functions (easy to test, no web framework needed)."""
import json
import sqlite3

import pandas as pd

from src.config import DB_PATH


def _q(sql, params=()):
    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found. Run:  python run_pipeline.py")
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql_query(sql, con, params=params)
    return json.loads(df.to_json(orient="records"))


def _where(role=None, city=None, exp_band=None, source=None, alias="j"):
    clauses, params = [], []
    for col, val in (("role", role), ("city", city), ("exp_band", exp_band), ("source", source)):
        if val and val != "All":
            clauses.append(f"{alias}.{col} = ?")
            params.append(val)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def meta():
    out = {}
    for r in _q("SELECT * FROM meta"):
        try:
            out[r["key"]] = json.loads(r["value"])
        except (TypeError, ValueError):
            out[r["key"]] = r["value"]
    return out


def filters():
    return {"roles": [r["role"] for r in _q("SELECT role FROM jobs GROUP BY role HAVING COUNT(*) >= 30 ORDER BY COUNT(*) DESC")],
            "cities": [r["city"] for r in _q("SELECT city FROM jobs GROUP BY city ORDER BY COUNT(*) DESC")],
            "exp_bands": ["Fresher (0-1)", "Junior (1-3)", "Mid (3-6)", "Senior (6+)"],
            "sources": [r["source"] for r in _q("SELECT DISTINCT source FROM jobs")],
            "skills": [r["skill"] for r in _q("SELECT skill FROM skill_trends ORDER BY share_all DESC")],
            "categories": [r["category"] for r in _q("SELECT DISTINCT category FROM skill_trends ORDER BY category")]}


def overview():
    k = _q("""SELECT COUNT(*) AS total_jobs, COUNT(DISTINCT company) AS companies, COUNT(DISTINCT city) AS cities,
              SUM(CASE WHEN salary_lpa IS NOT NULL THEN 1 ELSE 0 END) AS with_salary, ROUND(AVG(salary_lpa),2) AS avg_salary_lpa FROM jobs""")[0]
    k["skills_tracked"] = _q("SELECT COUNT(DISTINCT skill) AS n FROM job_skills")[0]["n"]
    k["median_salary_lpa"] = _q("SELECT ROUND(AVG(salary_lpa),2) AS m FROM (SELECT salary_lpa FROM jobs WHERE salary_lpa IS NOT NULL ORDER BY salary_lpa LIMIT 2 - (SELECT COUNT(*) FROM jobs WHERE salary_lpa IS NOT NULL) % 2 OFFSET (SELECT (COUNT(*) - 1) / 2 FROM jobs WHERE salary_lpa IS NOT NULL))")[0]["m"]
    m = meta()
    return {"kpis": k, "sources": _q("SELECT source, snapshot, COUNT(*) AS jobs, MIN(posted_date) AS first_date, MAX(posted_date) AS last_date FROM jobs GROUP BY source, snapshot"),
            "roles": _q("SELECT role, COUNT(*) AS jobs, ROUND(AVG(salary_lpa),2) AS avg_salary FROM jobs GROUP BY role HAVING COUNT(*) >= 30 ORDER BY jobs DESC"),
            "work_modes": _q("SELECT work_mode, COUNT(*) AS jobs FROM jobs WHERE work_mode != 'Unknown' GROUP BY work_mode ORDER BY jobs DESC"),
            "exp_bands": _q("SELECT exp_band, COUNT(*) AS jobs FROM jobs GROUP BY exp_band"),
            "top_skills": top_skills(limit=12),
            "rising": _q("SELECT skill, lift_pct, share_new, share_old FROM skill_trends WHERE status='rising' ORDER BY lift_pct DESC LIMIT 6"),
            "fading": _q("SELECT skill, lift_pct, share_new, share_old FROM skill_trends WHERE status='fading' ORDER BY lift_pct LIMIT 6"),
            "data_source": m.get("data_source", "unknown"), "datasets": m.get("datasets", [])}


def top_skills(role=None, city=None, exp_band=None, category=None, source=None, limit=20):
    where, params = _where(role, city, exp_band, source)
    total = _q(f"SELECT COUNT(*) AS n FROM jobs j{where}", params)[0]["n"] or 1
    cat = ""
    if category and category != "All":
        cat = (" AND " if where else " WHERE ") + "s.category = ?"
        params = params + [category]
    rows = _q(f"""SELECT s.skill, s.category, COUNT(*) AS jobs FROM job_skills s JOIN jobs j ON j.job_id = s.job_id
                  {where}{cat} GROUP BY s.skill, s.category ORDER BY jobs DESC LIMIT ?""", params + [limit])
    for r in rows:
        r["demand_pct"] = round(r["jobs"] / total * 100, 2)
    return rows


def _matrix(group_col, limit):
    skills = [r["skill"] for r in top_skills(limit=limit)]
    ph = ",".join("?" * len(skills))
    rows = _q(f"""SELECT j.{group_col} AS grp, s.skill, COUNT(*) AS c FROM job_skills s JOIN jobs j ON j.job_id=s.job_id
                  WHERE s.skill IN ({ph}) GROUP BY j.{group_col}, s.skill""", skills)
    totals = {r["grp"]: r["jobs"] for r in _q(f"SELECT {group_col} AS grp, COUNT(*) AS jobs FROM jobs GROUP BY {group_col} HAVING COUNT(*) >= 30")}
    rows = [r for r in rows if r["grp"] in totals]
    for r in rows:
        r["pct"] = round(r["c"] / totals[r["grp"]] * 100, 1)
    return {"skills": skills, "groups": sorted(totals), "cells": rows}


def role_skill_matrix(limit=15):
    return _matrix("role", limit)


def city_skill_heatmap(limit=12):
    return _matrix("city", limit)


def skill_ladder():
    rows = _q("SELECT exp_band, skill, pct FROM skill_by_exp")
    order = ["Fresher (0-1)", "Junior (1-3)", "Mid (3-6)", "Senior (6+)"]
    skills = [r["skill"] for r in _q("SELECT skill FROM skill_by_exp GROUP BY skill ORDER BY SUM(c) DESC LIMIT 15")]
    return {"bands": order, "skills": skills, "cells": [r for r in rows if r["skill"] in skills]}


def snapshot_compare(skills):
    if not skills:
        return []
    ph = ",".join("?" * len(skills))
    return _q(f"SELECT snapshot, skill, sdi, count, postings FROM skill_snapshot WHERE skill IN ({ph}) ORDER BY snapshot", skills)


def salary_premium(limit=20):
    return _q("SELECT * FROM salary_premium ORDER BY premium_lpa DESC")[:limit] + []


def salary_premium_all():
    return _q("SELECT * FROM salary_premium ORDER BY premium_lpa DESC")


def momentum(status=None):
    if status and status != "All":
        return _q("SELECT * FROM skill_trends WHERE status = ? ORDER BY lift_pct DESC", [status])
    return _q("SELECT * FROM skill_trends ORDER BY lift_pct DESC")


def forecast_status():
    m = meta()
    demo = _q("SELECT skill FROM demo_forecast_metrics ORDER BY mae_naive DESC")
    return {"readiness": m.get("forecast_readiness"), "real_forecast_skills": _q("SELECT DISTINCT skill FROM forecast"),
            "demo_skills": [r["skill"] for r in demo], "cohorts": m.get("momentum_cohorts")}


def forecast_demo(skill):
    rows = _q("SELECT month, sdi, type, lower, upper, model FROM demo_forecast WHERE skill = ? ORDER BY month", [skill])
    mt = _q("SELECT * FROM demo_forecast_metrics WHERE skill = ?", [skill])
    return {"skill": skill, "series": rows, "metrics": mt[0] if mt else None, "simulated": True}


def forecast_demo_metrics():
    rows = _q("SELECT * FROM demo_forecast_metrics ORDER BY skill")
    n = max(len(rows), 1)
    return {"skills": rows, "summary": {
        "n_skills": len(rows), "mean_mae_naive": round(sum(r["mae_naive"] for r in rows) / n, 4),
        "mean_mae_linear": round(sum(r["mae_linear_trend"] for r in rows) / n, 4), "mean_mae_rf": round(sum(r["mae_random_forest"] for r in rows) / n, 4),
        "best_model_counts": pd.Series([r["best_model"] for r in rows]).value_counts().to_dict()}}


def model_metrics():
    m = meta()
    return m.get("models", {})


def cooccurrence(limit=25):
    return _q("SELECT * FROM cooccurrence ORDER BY jobs DESC LIMIT ?", [limit])


def locations():
    cities = _q("""SELECT city, ROUND(AVG(lat),3) AS lat, ROUND(AVG(lon),3) AS lon, COUNT(*) AS jobs,
                   ROUND(AVG(salary_lpa),2) AS avg_salary FROM jobs GROUP BY city HAVING COUNT(*) >= 20 ORDER BY jobs DESC""")
    for c in cities:
        c["top_skills"] = ", ".join(s["skill"] for s in top_skills(city=c["city"], limit=5))
    return cities


def clusters():
    return _q("SELECT * FROM clusters ORDER BY size DESC")


def curriculum(limit=25):
    return _q("SELECT * FROM curriculum_gap ORDER BY gap_score DESC LIMIT ?", [limit])


def freshers():
    m = meta()
    return {"summary": m.get("fresher_summary", {}), "by_role": _q("SELECT * FROM fresher_by_role ORDER BY salary DESC"),
            "by_degree": _q("SELECT * FROM fresher_by_degree ORDER BY salary DESC"),
            "by_company_type": _q("SELECT * FROM fresher_by_company_type ORDER BY salary DESC"),
            "skills": _q("SELECT * FROM fresher_skills ORDER BY n DESC LIMIT 15")}


def jobs_sample(role=None, city=None, limit=25):
    where, params = _where(role, city)
    return _q(f"SELECT job_id, source, job_title, company, city, experience_years, salary_lpa, posted_date FROM jobs j{where} "
              "ORDER BY posted_date DESC LIMIT ?", params + [limit])
