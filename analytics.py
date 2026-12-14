"""Step 4 - Job-market analytics: Skill Demand Index, emerging/declining detection, co-occurrence."""
import numpy as np
import pandas as pd

from .config import MIN_SHARE
from .skills_taxonomy import SKILL_CATEGORY


def skill_monthly(jobs: pd.DataFrame, js: pd.DataFrame) -> pd.DataFrame:
    """Skill Demand Index (SDI) = % of that month's postings that mention the skill."""
    total = jobs.groupby("month").size().rename("postings")
    cnt = (js.merge(jobs[["job_id", "month"]], on="job_id").groupby(["month", "skill"]).size().rename("count"))
    idx = pd.MultiIndex.from_product([total.index, sorted(js["skill"].unique())], names=["month", "skill"])
    out = cnt.reindex(idx, fill_value=0).reset_index().merge(total.reset_index(), on="month")
    out["sdi"] = (out["count"] / out["postings"] * 100).round(3)
    out["category"] = out["skill"].map(SKILL_CATEGORY)
    return out


def skill_trends(sm: pd.DataFrame) -> pd.DataFrame:
    """Emerging Skill Detection: compare last 12 months with the 12 before + linear slope."""
    rows = []
    for skill, g in sm.sort_values("month").groupby("skill"):
        y = g["sdi"].to_numpy()
        w = max(1, min(12, len(y) // 2))          # window = 12 months, or half the history if shorter
        last, prev = y[-w:].mean(), (y[-2 * w:-w].mean() if len(y) >= 2 * w else y[:-w].mean())
        yy = y[-2 * w:]
        slope = np.polyfit(np.arange(len(yy)), yy, 1)[0] if len(yy) >= 2 else 0.0
        growth = (last - prev) / prev * 100 if prev > 0 else (np.inf if last > 0 else 0)
        if max(last, prev) < MIN_SHARE:
            status = "niche"
        elif growth >= 25 and slope > 0:
            status = "emerging"
        elif growth <= -20 and slope < 0:
            status = "declining"
        else:
            status = "stable"
        rows.append({"skill": skill, "category": SKILL_CATEGORY[skill], "sdi_last12": round(last, 3),
                     "sdi_prev12": round(prev, 3), "growth_pct": round(float(min(growth, 9999)), 1),
                     "slope_per_month": round(float(slope), 4), "status": status})
    return pd.DataFrame(rows).sort_values("growth_pct", ascending=False).reset_index(drop=True)


def cooccurrence(js: pd.DataFrame, n_jobs: int, top_n: int = 30) -> pd.DataFrame:
    """Which skills are demanded together? support, confidence and lift for top skills."""
    top = js["skill"].value_counts().head(top_n).index.tolist()
    sub = js[js["skill"].isin(top)]
    X = pd.crosstab(sub["job_id"], sub["skill"]).clip(upper=1)
    co = X.T.dot(X)
    p = np.diag(co.values) / n_jobs
    rows = []
    for i, a in enumerate(co.index):
        for j, b in enumerate(co.columns):
            if i < j and co.iloc[i, j] > 0:
                pab = co.iloc[i, j] / n_jobs
                rows.append({"skill_a": a, "skill_b": b, "jobs": int(co.iloc[i, j]), "support_pct": round(pab * 100, 2),
                             "lift": round(pab / (p[i] * p[j]), 3)})
    return pd.DataFrame(rows).sort_values("jobs", ascending=False).reset_index(drop=True)


# ======================================================================================
#  REAL-DATA ANALYTICS (single-snapshot friendly)
# ======================================================================================
from math import erfc, sqrt  # noqa: E402

from .config import MIN_COHORT, MOMENTUM_NEW_DAYS, MOMENTUM_OLD_DAYS  # noqa: E402


def skill_snapshot(jobs: pd.DataFrame, js: pd.DataFrame) -> pd.DataFrame:
    """Skill Demand Index per data snapshot (e.g. LinkedIn Feb-2024 vs Naukri Jun-2025)."""
    tot = jobs.groupby("snapshot").size().rename("postings")
    cnt = js.merge(jobs[["job_id", "snapshot"]], on="job_id").groupby(["snapshot", "skill"]).size().rename("count")
    out = cnt.reset_index().merge(tot.reset_index(), on="snapshot")
    out["sdi"] = (out["count"] / out["postings"] * 100).round(3)
    out["category"] = out["skill"].map(SKILL_CATEGORY)
    return out


def _bh_fdr(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        q[i] = prev
    return q


def momentum(jobs: pd.DataFrame, js: pd.DataFrame) -> pd.DataFrame:
    """Skill MOMENTUM = share of FRESH postings (<=7 days old) vs STANDING postings (>=21 days old).

    * Shares are direct-standardised to the overall role mix, so a skill is not called 'rising'
      just because fresh postings contain more ML-engineer roles.
    * Two-proportion z-test on the standardised difference, 95% CI, Benjamini-Hochberg FDR across skills.
    * This is a CROSS-SECTIONAL signal (what employers list now vs what is still open), not a time series.
    """
    j = jobs[jobs["age_days"].notna()].copy()
    new = j[j["age_days"] <= MOMENTUM_NEW_DAYS]
    old = j[j["age_days"] >= MOMENTUM_OLD_DAYS]
    if len(new) < MIN_COHORT or len(old) < MIN_COHORT:
        return pd.DataFrame(columns=["skill", "category", "jobs", "share_all", "share_new", "share_old", "diff_pp", "lift_pct",
                                     "ci_low", "ci_high", "p_value", "q_value", "status"])
    roles = [r for r in j["role"].unique() if (new["role"] == r).sum() >= 30 and (old["role"] == r).sum() >= 30]
    w = j[j["role"].isin(roles)]["role"].value_counts(normalize=True)
    has = pd.crosstab(js["job_id"], js["skill"]).clip(upper=1)
    has = has.reindex(j["job_id"]).fillna(0)
    has.index = j.index
    n_all = len(j)
    rows = []
    for skill in has.columns:
        h = has[skill]
        if h.sum() < 30:
            continue
        est = {}
        for name, cohort in (("new", new), ("old", old)):
            p_tot, var = 0.0, 0.0
            for r in roles:
                idx = cohort.index[cohort["role"] == r]
                n = len(idx)
                p = h.loc[idx].mean()
                p_tot += w[r] * p
                var += w[r] ** 2 * p * (1 - p) / n
            est[name] = (p_tot, var)
        d = est["new"][0] - est["old"][0]
        se = sqrt(est["new"][1] + est["old"][1]) or 1e-9
        pval = erfc(abs(d / se) / sqrt(2))
        rows.append({"skill": skill, "category": SKILL_CATEGORY[skill], "jobs": int(h.sum()), "share_all": round(h.sum() / n_all * 100, 2),
                     "share_new": round(est["new"][0] * 100, 2), "share_old": round(est["old"][0] * 100, 2),
                     "diff_pp": round(d * 100, 2), "lift_pct": round((est["new"][0] / est["old"][0] - 1) * 100, 1) if est["old"][0] > 0 else np.nan,
                     "ci_low": round((d - 1.96 * se) * 100, 2), "ci_high": round((d + 1.96 * se) * 100, 2), "p_value": pval})
    out = pd.DataFrame(rows)
    out["q_value"] = _bh_fdr(out["p_value"].to_numpy())
    def status(r):
        if r["share_all"] < 0.5:
            return "niche"
        if r["q_value"] < 0.05 and r["diff_pp"] > 0 and (r["lift_pct"] >= 20 or np.isnan(r["lift_pct"])):
            return "rising"
        if r["q_value"] < 0.05 and r["diff_pp"] < 0 and r["lift_pct"] <= -17:
            return "fading"
        return "stable"
    out["status"] = out.apply(status, axis=1)
    out["p_value"] = out["p_value"].map(lambda v: float(f"{v:.3g}"))
    out["q_value"] = out["q_value"].map(lambda v: float(f"{v:.3g}"))
    return out.sort_values("lift_pct", ascending=False).reset_index(drop=True)


def skill_by_experience(jobs: pd.DataFrame, js: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    """Skill ladder: % of postings in each experience band that need the skill."""
    top = js["skill"].value_counts().head(top_n).index
    m = js[js["skill"].isin(top)].merge(jobs[["job_id", "exp_band"]], on="job_id")
    tot = jobs.groupby("exp_band").size()
    out = m.groupby(["exp_band", "skill"]).size().rename("c").reset_index()
    out["pct"] = (out["c"] / out["exp_band"].map(tot) * 100).round(1)
    return out[["exp_band", "skill", "c", "pct"]]


def role_profile(jobs: pd.DataFrame, js: pd.DataFrame, min_share: float = 1.0) -> pd.DataFrame:
    """P(skill | role) - what each role asks for (used by the Career Advisor)."""
    tot = jobs.groupby("role").size()
    m = js.merge(jobs[["job_id", "role"]], on="job_id").groupby(["role", "skill"]).size().rename("c").reset_index()
    m["share"] = (m["c"] / m["role"].map(tot) * 100).round(2)
    m["n_role"] = m["role"].map(tot)
    return m[(m["share"] >= min_share) & (m["n_role"] >= 30)].sort_values(["role", "share"], ascending=[True, False])


def salary_premium(jobs: pd.DataFrame, js: pd.DataFrame, min_rows: int = 40) -> pd.DataFrame:
    """Role- and experience-adjusted salary premium (LPA) per skill, via OLS with 95% CI.
    ASSOCIATION, not causation: employers who list a skill may differ in other ways."""
    d = jobs[jobs["salary_lpa"].notna() & jobs["experience_years"].notna()].reset_index(drop=True)
    if len(d) < 200:
        return pd.DataFrame(columns=["skill", "category", "n_with", "median_with", "median_without", "premium_lpa", "ci_low", "ci_high"])
    has = pd.crosstab(js["job_id"], js["skill"]).clip(upper=1).reindex(d["job_id"]).fillna(0).reset_index(drop=True)
    base = pd.get_dummies(d["role"], drop_first=True).astype(float)
    base["exp"], base["exp2"] = d["experience_years"], d["experience_years"] ** 2
    base.insert(0, "const", 1.0)
    y = d["salary_lpa"].to_numpy(float)
    rows = []
    for s in has.columns:
        h = has[s].to_numpy(float)
        if h.sum() < min_rows or (1 - h).sum() < min_rows:
            continue
        X = np.column_stack([base.to_numpy(float), h])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        s2 = res @ res / (len(y) - X.shape[1])
        se = sqrt(s2 * np.linalg.pinv(X.T @ X)[-1, -1])
        rows.append({"skill": s, "category": SKILL_CATEGORY[s], "n_with": int(h.sum()),
                     "median_with": round(float(np.median(y[h == 1])), 2), "median_without": round(float(np.median(y[h == 0])), 2),
                     "premium_lpa": round(float(beta[-1]), 2), "ci_low": round(float(beta[-1] - 1.96 * se), 2),
                     "ci_high": round(float(beta[-1] + 1.96 * se), 2)})
    return pd.DataFrame(rows).sort_values("premium_lpa", ascending=False).reset_index(drop=True)
