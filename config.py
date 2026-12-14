"""Central configuration for JobMarket Radar."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
REAL = DATA / "real"
MODELS = ROOT / "models"
PROC = DATA / "processed"
CURRICULUM = DATA / "curriculum" / "curriculum.csv"
DB_PATH = DATA / "jobmarket.db"
for _p in (RAW, PROC, REAL, MODELS, CURRICULUM.parent):
    _p.mkdir(parents=True, exist_ok=True)

RAW_JOBS = RAW / "job_postings_raw.csv"
CLEAN_JOBS = PROC / "job_postings_clean.csv"

# Synthetic data window (monthly). Replace RAW_JOBS with a real dataset to use real data.
START_MONTH = "2022-01"
END_MONTH = "2026-11"
N_JOBS = 20000
SEED = 42

# Forecasting
HOLDOUT = 6      # months used for time-based validation
HORIZON = 6      # months forecast into the future
MIN_SHARE = 0.5  # (%) skills below this average share are not forecast/classified

# Real-data analysis
MOMENTUM_NEW_DAYS = 7      # "fresh" postings: listed within the last 7 days
MOMENTUM_OLD_DAYS = 21     # "standing" postings: listed 3+ weeks ago
MIN_COHORT = 300
DEMO_N_JOBS = 12000        # size of the SIMULATED series that demonstrates the forecasting engine
FORECAST_MIN_MONTHS = 24   # real forecasting needs this many contiguous months with enough postings
FORECAST_MIN_POSTINGS = 200
