"""Fresher dataset analysis (descriptive + an honest 'is there signal?' test)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict

from .config import SEED


def analyse(f: pd.DataFrame):
    """Returns (tables dict, summary dict)."""
    sk = f.assign(skill=f["skills"].str.split(",")).explode("skill")
    sk["skill"] = sk["skill"].str.strip()
    tables = {
        "fresher_by_role": f.groupby("role").agg(offers=("offer_made", "mean"), salary=("salary_lpa", "mean"), n=("job_id", "count")).round(3).reset_index(),
        "fresher_by_degree": f.groupby("degree").agg(salary=("salary_lpa", "mean"), n=("job_id", "count")).round(3).reset_index(),
        "fresher_by_company_type": f.groupby("company_type").agg(salary=("salary_lpa", "mean"), n=("job_id", "count")).round(3).reset_index(),
        "fresher_skills": sk.groupby("skill").agg(n=("job_id", "count"), salary=("salary_lpa", "mean")).round(3).reset_index().sort_values("n", ascending=False),
    }
    # does anything predict salary? 5-fold CV R^2 of a random forest on all available features
    X = pd.get_dummies(f[["role", "company_type", "city", "degree", "work_type"]]).astype(float)
    X["intern"], X["remote"], X["grad"], X["exp"] = f["internship_experience"], f["remote"], f["graduation_year"], f["experience_required"]
    for s in sk["skill"].value_counts().head(12).index:
        X[f"s_{s}"] = f["skills"].str.contains(s, regex=False).astype(float)
    def cv_r2(cols):
        m = RandomForestRegressor(200, min_samples_leaf=5, random_state=SEED)
        pred = cross_val_predict(m, X[cols], f["salary_lpa"], cv=KFold(5, shuffle=True, random_state=SEED))
        return float(1 - ((f["salary_lpa"] - pred) ** 2).sum() / ((f["salary_lpa"] - f["salary_lpa"].mean()) ** 2).sum())

    role_cols = [c for c in X.columns if c.startswith("role_")]
    other = [c for c in X.columns if c not in role_cols]
    r2_all, r2_role, r2_other = cv_r2(list(X.columns)), cv_r2(role_cols), cv_r2(other)
    r2 = r2_all
    numeric = f[["experience_required", "internship_experience", "selection_rounds", "interview_count", "coding_test", "aptitude_test", "offer_made"]]
    corr = {c: round(float(np.corrcoef(numeric[c], f["salary_lpa"])[0, 1]), 3) for c in numeric.columns}
    summary = {"rows": int(len(f)), "mean_salary_lpa": round(float(f["salary_lpa"].mean()), 2), "offer_rate": round(float(f["offer_made"].mean()), 3),
               "cv_r2_salary": round(float(r2), 3), "salary_correlations": corr,
               "cv_r2_all_features": round(r2_all, 3), "cv_r2_role_only": round(r2_role, 3), "cv_r2_without_role": round(r2_other, 3),
               "verdict": (f"Cross-validated R^2 using only ROLE = {r2_role:.2f}; using everything = {r2_all:.2f}; using everything EXCEPT role = {r2_other:.2f}. "
                           "So role carries the signal, while degree, company type, city, internships and skills add almost nothing. "
                           "Treat this 500-row file as descriptive context, not as a basis for a salary model.")}
    return tables, summary
