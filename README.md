# 📡 JobMarket Radar — AI-Powered Job Market & Future Skills Intelligence (India)

Final-year Data Science capstone built on **real** Indian job data (Naukri + LinkedIn + fresher offers).
It extracts skills with NLP, finds which skills are **rising or fading**, **predicts salary**, **recommends what to learn next**,
and shows everything in an interactive dashboard.

## ▶ Run it in VS Code

1. **File → Open Folder…** → the folder that directly contains `start.py`. Open a terminal (``Ctrl+` ``).
2. Create the environment and install packages (Python 3.10+):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Start:
   ```powershell
   python start.py
   ```
   Browser opens at **http://localhost:8000** (API docs: `/docs`). A pre-built database and trained models are included, so it starts instantly.
   To rebuild everything from the raw files: `python run_pipeline.py` (about 70 seconds). Tests: `pip install pytest` then `python -m pytest -q`.

## The 9 dashboard pages
| Page | What you get |
|---|---|
| Overview | KPIs, roles, top skills, rising/fading skills, honest data banner |
| Skill Demand | Filter by role/city/experience/source · role×skill heatmap · **skill ladder** by experience · **salary premium per skill** (with 95% CI) · platform comparison |
| **Future Outlook** | **Skill Momentum** (statistically tested rising/fading skills) + **Forecast Engine** (locked for real data, demonstrated on a clearly-labelled simulation) |
| **Salary Predictor** | Choose role, city, experience, skills → expected salary + 80% range (gradient boosting) + model report card |
| **Career Advisor** | Choose your skills → best-fit roles (%), coverage of a target role, **what to learn next** with estimated salary uplift |
| Location Intelligence | India map, city table, city×skill heatmap |
| Skill Insights | Skill co-occurrence (lift), job-profile clusters, curriculum drift |
| Freshers | The 500-row fresher file, with an honest "what does it really show?" verdict |
| Data & Method | Datasets, pipeline, limitations |

## Headline results (from the real data)
| | |
|---|---|
| Postings analysed | 22,848 (Naukri 22.6k + LinkedIn 0.2k) after cleaning/de-duplication, 90 skills, 6,969 companies |
| Rising skills (fresh vs standing postings) | Azure Data Factory, Kafka, **Generative AI** (1.8% → 6.0%), LangChain, **Databricks** (1.7% → 5.0%), LLM, Azure |
| Fading skills | MongoDB, Git, HTML/CSS, C++, Market Research, Data Mining |
| Salary model | 5-fold CV error **5.3 LPA** vs 8.2 (global median) and 6.1 (role+experience median) baselines; R² 0.57 (log salary) |
| Role model | **60%** accuracy over 6 roles (majority baseline 29%), **91.5%** top-3 accuracy |
| Highest salary premiums (adjusted) | NLP (+6.7 LPA), Generative AI (+6.3), CI/CD (+5.4), LLM (+4.7) |

## How it is built (and why it is honest)
| Step | File |
|---|---|
| 1 Load & unify 3 datasets | `src/ingest.py` |
| 2 Clean (HTML, duplicates, cities; salary is **not** imputed) | `src/preprocess.py` |
| 3 NLP skill extraction (90-skill taxonomy, alias normalisation) | `src/skill_extraction.py`, `src/skills_taxonomy.py` |
| 4 Analytics: demand, **momentum (role-standardised, z-test, FDR)**, co-occurrence, ladder, salary premium (OLS+CI) | `src/analytics.py` |
| 5 ML: salary model, role model, permutation importance | `src/predict.py` |
| 6 Clustering, curriculum drift, fresher analysis | `src/clustering.py`, `src/curriculum.py`, `src/freshers.py` |
| 7 Forecast engine (naive / trend / random forest, rolling time validation) | `src/forecasting.py` |
| 8 SQLite + FastAPI + dashboard | `src/build_db.py`, `backend/`, `frontend/` |
| Manual accuracy audit of extraction | `src/audit.py` |

## ⚠️ Read this before your viva
* **Why there is no real month-by-month forecast.** The Naukri file is a *single scrape date* (2025-06-10); LinkedIn is ~60% one month; the fresher file has no dates.
  A real time-series forecast needs 24+ monthly snapshots. Inventing one would be wrong, so the dashboard shows **Skill Momentum** (cross-sectional, tested) instead,
  keeps the forecast engine **locked** for real data, and demonstrates/validates it on a **simulated** series that is labelled SIMULATED everywhere.
* **How to unlock real forecasting:** every month, save a fresh export (Naukri/LinkedIn) into `data/real/` and re-run `python run_pipeline.py`. After 24 monthly snapshots the engine activates by itself.
* Salary is disclosed in only ~12% of Naukri postings; the salary model learns from those and may be biased towards employers who publish pay.
* Premiums / "salary uplift" are associations, not causal effects.
* Skill extraction accuracy on real text is unmeasured until you run the audit: `python -m src.audit make`, fix `data/audit/to_label.csv`, then `python -m src.audit score`.
* `data/curriculum/curriculum.csv` is a SAMPLE syllabus — put your university's real syllabus there and re-run.
* The uploaded US Talent-Acquisition PDF is a different country and a narrative report without row-level data, so it is not used in the analysis.

## Adding more data
Put the file in `data/real/`. Any other job CSV: `python -m src.import_real_data yourfile.csv --dayfirst` (auto-detects columns; see `--help`), then `python run_pipeline.py`.
