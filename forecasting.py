"""Step 5 - Skill trend forecasting with TIME-BASED validation.

For every skill we compare 3 models on rolling-origin hold-outs (never random splits!):
  * naive        : repeat last observed value
  * linear trend : straight line through last 12 months
  * random forest: recursive forecast on lag features (predicts month-to-month change)
The best model per skill (lowest validation MAE) is refit on all data and forecasts HORIZON months.
Predicted values are flagged type='predicted' so they are never confused with actual demand.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .config import HOLDOUT, HORIZON, MIN_SHARE, SEED

LAGS = 6


def _feat(h):
    last = h[-1]
    return [last] + [h[-k] - last for k in range(2, LAGS + 1)]


def f_naive(y, h):
    return [y[-1]] * h


def f_trend(y, h):
    x = np.arange(12)
    b, a = np.polyfit(x, y[-12:], 1)
    return [max(a + b * (12 + i), 0) for i in range(h)]


def f_rf(y, h):
    y = list(y)
    X = [_feat(y[:t]) for t in range(LAGS, len(y))]
    T = [y[t] - y[t - 1] for t in range(LAGS, len(y))]
    m = RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=SEED, n_jobs=1).fit(X, T)
    hist, out = list(y), []
    for _ in range(h):
        nxt = max(hist[-1] + m.predict([_feat(hist)])[0], 0)
        hist.append(nxt)
        out.append(nxt)
    return out


MODELS = {"naive": f_naive, "linear_trend": f_trend, "random_forest": f_rf}


def validate(y, folds=2):
    """Rolling-origin evaluation: train on [:n-k*H], test on next H months."""
    errs = {m: [] for m in MODELS}
    for k in range(folds, 0, -1):
        cut = len(y) - k * HOLDOUT
        train, test = y[:cut], y[cut:cut + HOLDOUT]
        for name, fn in MODELS.items():
            errs[name].append(np.abs(np.array(fn(train, HOLDOUT)) - test).mean())
    return {m: float(np.mean(v)) for m, v in errs.items()}


def readiness(sm: pd.DataFrame) -> dict:
    """Is there enough REAL history to forecast? Needs FORECAST_MIN_MONTHS contiguous months with enough postings."""
    from .config import FORECAST_MIN_MONTHS, FORECAST_MIN_POSTINGS
    per = sm.drop_duplicates("month").set_index("month")["postings"].sort_index()
    ok = per[per >= FORECAST_MIN_POSTINGS]
    best = run_len = 0
    prev = None
    for m in ok.index:
        p = pd.Period(m, "M")
        run_len = run_len + 1 if prev is not None and p == prev + 1 else 1
        best, prev = max(best, run_len), p
    return {"months_with_data": int(len(per)), "usable_contiguous_months": int(best), "required_months": FORECAST_MIN_MONTHS,
            "min_postings_per_month": FORECAST_MIN_POSTINGS, "ready": bool(best >= FORECAST_MIN_MONTHS)}


def run(sm: pd.DataFrame, force: bool = False):
    months = sorted(sm["month"].unique())
    if not force and not readiness(sm)["ready"]:
        print("[forecast] not enough contiguous monthly history -> forecasting locked (no fake forecast)")
        return (pd.DataFrame(columns=["skill", "month", "sdi", "type", "lower", "upper", "model"]),
                pd.DataFrame(columns=["skill", "mae_naive", "mae_linear_trend", "mae_random_forest", "best_model", "improvement_vs_naive_pct"]))
    future = [str(p) for p in pd.period_range(pd.Period(months[-1], "M") + 1, periods=HORIZON, freq="M")]
    metric_rows, fc_rows = [], []
    for skill, g in sm.groupby("skill"):
        g = g.sort_values("month")
        y = g["sdi"].to_numpy(float)
        if y.mean() < MIN_SHARE:
            continue
        mae = validate(y)
        best = min(mae, key=mae.get)
        pred = MODELS[best](y, HORIZON)
        sigma = mae[best] * 1.25  # MAE -> approx. std; interval widens with horizon
        for mth, v in zip(g["month"], y):
            fc_rows.append((skill, mth, round(v, 3), "actual", None, None, None))
        for h, (mth, v) in enumerate(zip(future, pred), 1):
            w = 1.64 * sigma * np.sqrt(h)
            fc_rows.append((skill, mth, round(v, 3), "predicted", round(max(v - w, 0), 3), round(v + w, 3), best))
        metric_rows.append({"skill": skill, **{f"mae_{k}": round(v, 4) for k, v in mae.items()},
                            "best_model": best, "improvement_vs_naive_pct": round((1 - mae[best] / max(mae["naive"], 1e-9)) * 100, 1)})
    fc = pd.DataFrame(fc_rows, columns=["skill", "month", "sdi", "type", "lower", "upper", "model"])
    mt = pd.DataFrame(metric_rows).sort_values("mae_naive", ascending=False).reset_index(drop=True)
    return fc, mt
