"""Step 6 - Supervised prediction models trained on the REAL data.

1. Salary model   : predicts expected salary (LPA) + an 80% range from role, city, experience, work mode,
                    company size and skills. Gradient boosting (median + 10th/90th percentile).
2. Role model     : predicts which role a skill set fits best (multinomial logistic regression).
Both are evaluated honestly: cross-validation, comparison with simple baselines, interval coverage on a hold-out set,
and permutation importance for explainability.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from .config import MODELS, SEED

N_SKILLS_SALARY = 60
N_SKILLS_ROLE = 80


# --------------------------------------------------------------------------- encoding
def encode_rows(rows: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """rows has columns: role, city, experience_years, work_mode, company_size, skills (list)."""
    cols = meta["columns"]
    pos = {c: i for i, c in enumerate(cols)}
    A = np.zeros((len(rows), len(cols)))
    A[:, pos["experience_years"]] = rows["experience_years"].astype(float).to_numpy()
    for i, r in enumerate(rows.itertuples()):
        city = r.city if r.city in meta["cities"] else "Other"
        for c in (f"role={r.role}", f"city={city}", f"work_mode={r.work_mode}", f"size={r.company_size}"):
            if c in pos:
                A[i, pos[c]] = 1.0
        for sk in r.skills:
            c = f"skill={sk}"
            if c in pos:
                A[i, pos[c]] = 1.0
    return pd.DataFrame(A, columns=cols)


def _salary_frame(jobs, js):
    d = jobs[jobs["salary_lpa"].notna() & jobs["experience_years"].notna()].copy()
    d["skills"] = d["job_id"].map(js.groupby("job_id")["skill"].apply(list)).apply(lambda v: v if isinstance(v, list) else [])
    return d


def train_salary(jobs: pd.DataFrame, js: pd.DataFrame) -> dict:
    d = _salary_frame(jobs, js)
    if len(d) < 300:
        return {"status": "skipped", "reason": f"only {len(d)} postings disclose salary"}
    top = js[js["job_id"].isin(d["job_id"])]["skill"].value_counts().head(N_SKILLS_SALARY).index.tolist()
    cities = [c for c in d["city"].value_counts().head(10).index.tolist() if c != "Other"]
    roles = sorted(d["role"].unique())
    modes, sizes = sorted(d["work_mode"].unique()), sorted(d["company_size"].unique())
    cols = (["experience_years"] + [f"role={r}" for r in roles] + [f"city={c}" for c in cities + ["Other"]] +
            [f"work_mode={m}" for m in modes] + [f"size={s}" for s in sizes] + [f"skill={s}" for s in top])
    meta = {"columns": cols, "cities": cities, "roles": roles, "work_modes": modes, "company_sizes": sizes, "skills": top,
            "defaults": {"city": d["city"].mode().iat[0], "work_mode": d["work_mode"].mode().iat[0], "company_size": d["company_size"].mode().iat[0]}}
    X, y = encode_rows(d, meta), np.log(d["salary_lpa"].to_numpy(float))

    def gbr(alpha=None):
        kw = dict(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, min_samples_leaf=10, random_state=SEED)
        return GradientBoostingRegressor(loss="quantile", alpha=alpha, **kw) if alpha else GradientBoostingRegressor(**kw)

    # --- 5-fold CV of the point model vs baselines (errors in LPA)
    kf = KFold(5, shuffle=True, random_state=SEED)
    mae_m, mae_b, mae_rb, r2s = [], [], [], []
    d = d.reset_index(drop=True)
    for tr, te in kf.split(X):
        m = gbr().fit(X.iloc[tr], y[tr])
        pred = np.exp(m.predict(X.iloc[te]))
        true = np.exp(y[te])
        mae_m.append(np.abs(pred - true).mean())
        mae_b.append(np.abs(np.median(np.exp(y[tr])) - true).mean())
        band = pd.cut(d["experience_years"], [-1, 2, 5, 9, 99], labels=False)
        grp = pd.DataFrame({"k": d["role"] + band.astype(str), "s": np.exp(y)}).iloc[tr].groupby("k")["s"].median()
        base = d["role"].iloc[te] + band.iloc[te].astype(str)
        mae_rb.append(np.abs(base.map(grp).fillna(np.median(np.exp(y[tr]))).to_numpy() - true).mean())
        r2s.append(1 - ((np.log(pred) - y[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    # --- hold-out: interval coverage + permutation importance
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    q10, q50, q90 = gbr(0.1).fit(Xtr, ytr), gbr(0.5).fit(Xtr, ytr), gbr(0.9).fit(Xtr, ytr)
    lo, hi = q10.predict(Xte), q90.predict(Xte)
    coverage = float(((yte >= lo) & (yte <= hi)).mean())
    imp = permutation_importance(q50, Xte, yte, n_repeats=5, random_state=SEED, scoring="neg_mean_absolute_error")
    imp_df = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False).head(15)
    imp_df["feature"] = imp_df["feature"].str.replace("skill=", "skill: ").str.replace("role=", "role: ").str.replace("city=", "city: ")
    # --- final models on all data
    final = {a: gbr(a).fit(X, y) for a in (0.1, 0.5, 0.9)}
    joblib.dump({"models": final, "meta": meta}, MODELS / "salary.joblib")
    return {"status": "ok", "n_train": int(len(d)), "cv_mae_lpa": round(float(np.mean(mae_m)), 2),
            "baseline_global_median_mae": round(float(np.mean(mae_b)), 2), "baseline_role_exp_median_mae": round(float(np.mean(mae_rb)), 2),
            "cv_r2_log": round(float(np.mean(r2s)), 3), "interval_80_coverage": round(coverage, 3),
            "importance": imp_df.round(4).to_dict("records")}


def train_role(jobs: pd.DataFrame, js: pd.DataFrame) -> dict:
    ok_roles = jobs["role"].value_counts()
    ok_roles = ok_roles[ok_roles >= 100].index
    d = jobs[jobs["role"].isin(ok_roles)]
    j = js[js["job_id"].isin(d["job_id"])]
    top = j["skill"].value_counts().head(N_SKILLS_ROLE).index.tolist()
    M = pd.crosstab(j["job_id"], j["skill"]).reindex(columns=top, fill_value=0).clip(upper=1)
    M = M.reindex(d["job_id"]).fillna(0)
    keep = M.sum(axis=1) > 0                       # a posting with no skill signal cannot be classified
    X, y = M[keep.to_numpy()].to_numpy(float), d["role"].to_numpy()[keep.to_numpy()]
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    acc, top3 = [], []
    for tr, te in skf.split(X, y):
        m = LogisticRegression(max_iter=400, C=1.0).fit(X[tr], y[tr])
        P = m.predict_proba(X[te])
        acc.append((m.classes_[P.argmax(1)] == y[te]).mean())
        top3.append(np.mean([yy in m.classes_[np.argsort(p)[::-1][:3]] for yy, p in zip(y[te], P)]))
    maj = pd.Series(y).value_counts(normalize=True).iloc[0]
    final = LogisticRegression(max_iter=400, C=1.0).fit(X, y)
    joblib.dump({"model": final, "skills": top, "classes": final.classes_.tolist()}, MODELS / "role.joblib")
    return {"status": "ok", "n_train": int(len(y)), "classes": final.classes_.tolist(), "cv_accuracy": round(float(np.mean(acc)), 3),
            "cv_top3_accuracy": round(float(np.mean(top3)), 3), "majority_baseline": round(float(maj), 3)}


def train_all(jobs, js):
    out = {"salary": train_salary(jobs, js), "role": train_role(jobs, js)}
    for k, v in out.items():
        print(f"[predict] {k}: " + json.dumps({a: b for a, b in v.items() if a != 'importance'}))
    return out
