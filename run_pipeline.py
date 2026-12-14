"""Run the full pipeline on the REAL datasets in data/real/ :   python run_pipeline.py
(add --no-demo to skip the simulated forecasting demo, ~1 min faster)"""
import json
import sys
import time

import pandas as pd

from src import (analytics, build_db, clustering, curriculum, forecasting, freshers, generate_data, ingest, predict,
                 preprocess, skill_extraction)
from src.config import CLEAN_JOBS, DEMO_N_JOBS, MOMENTUM_NEW_DAYS, MOMENTUM_OLD_DAYS


def demo_forecast():
    """The forecasting ENGINE needs 24+ months. Real data has none, so we validate the engine on a SIMULATED series
    and label it as such everywhere (tables demo_*)."""
    print("[demo] simulating a 59-month posting history to demonstrate the forecasting engine ...")
    sim = preprocess.clean(generate_data.generate(DEMO_N_JOBS))
    js = skill_extraction.extract_all(sim)
    sm = analytics.skill_monthly(sim, js)
    fc, fm = forecasting.run(sm, force=True)
    print(f"[demo] {fm.skill.nunique()} skills | mean MAE naive={fm.mae_naive.mean():.3f} | best-of-3={fm[['mae_naive','mae_linear_trend','mae_random_forest']].min(axis=1).mean():.3f}")
    return fc, fm


def main(demo=True):
    t0 = time.time()
    jobs, fresh, dataset_info = ingest.load_all()
    jobs = preprocess.clean(jobs)
    jobs.to_csv(CLEAN_JOBS, index=False)

    js = skill_extraction.extract_all(jobs)
    print(f"[skills] {len(js):,} job-skill pairs, {js['skill'].nunique()} distinct skills, "
          f"{js['job_id'].nunique() / len(jobs):.1%} of postings have >=1 skill")

    sm = analytics.skill_monthly(jobs, js)
    snap = analytics.skill_snapshot(jobs, js)
    trends = analytics.momentum(jobs, js)
    print("[momentum] ", trends["status"].value_counts().to_dict())
    print("[momentum] rising:", trends[trends.status == "rising"].skill.head(8).tolist())
    print("[momentum] fading:", trends[trends.status == "fading"].skill.tail(6).tolist())
    co = analytics.cooccurrence(js, len(jobs))
    ladder = analytics.skill_by_experience(jobs, js)
    prof = analytics.role_profile(jobs, js)
    prem = analytics.salary_premium(jobs, js)

    ready = forecasting.readiness(sm)
    fc, fm = forecasting.run(sm)
    print("[forecast] readiness:", ready)

    jobs, cl, cl_info = clustering.cluster_jobs(jobs, js)
    print(f"[cluster] k={cl_info['best_k']}")
    models = predict.train_all(jobs, js)
    cur = curriculum.drift(trends)

    tables = {}
    fres_summary = {}
    if fresh is not None:
        tables, fres_summary = freshers.analyse(fresh)
        tables["freshers"] = fresh
    n_new = int((jobs["age_days"] <= MOMENTUM_NEW_DAYS).sum())
    n_old = int((jobs["age_days"] >= MOMENTUM_OLD_DAYS).sum())
    meta = pd.DataFrame([{"key": k, "value": json.dumps(v)} for k, v in {
        "data_source": "real", "datasets": dataset_info, "cluster_info": cl_info, "forecast_readiness": ready,
        "momentum_cohorts": {"new_days": MOMENTUM_NEW_DAYS, "old_days": MOMENTUM_OLD_DAYS, "n_new": n_new, "n_old": n_old},
        "models": {k: {a: b for a, b in v.items()} for k, v in models.items()}, "fresher_summary": fres_summary,
        "extraction_note": "No ground truth in real data: run `python -m src.audit make` / `score` to measure precision & recall by hand."}.items()])
    keep = ["job_id", "source", "snapshot", "job_title", "role", "company", "industry", "city", "lat", "lon", "experience_years",
            "exp_band", "salary_lpa", "posted_date", "month", "age_days", "work_mode", "company_size", "cluster_id"]
    out = {"jobs": jobs[keep].assign(posted_date=jobs["posted_date"].dt.strftime("%Y-%m-%d")), "job_skills": js, "skill_monthly": sm,
           "skill_snapshot": snap, "skill_trends": trends, "cooccurrence": co, "skill_by_exp": ladder, "role_profile": prof,
           "salary_premium": prem, "forecast": fc, "forecast_metrics": fm, "clusters": cl, "curriculum_gap": cur, "meta": meta, **tables}
    if demo:
        dfc, dfm = demo_forecast()
        out["demo_forecast"], out["demo_forecast_metrics"] = dfc, dfm
    build_db.write(out)
    print(f"[done] pipeline finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(demo="--no-demo" not in sys.argv)
