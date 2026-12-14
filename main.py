"""FastAPI backend.  Run:  python -m uvicorn backend.main:app --reload   ->  http://localhost:8000  (API docs: /docs)"""
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import predictors as pr
from . import queries as q

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
app = FastAPI(title="JobMarket Radar API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


def _split(s: str):
    return [x.strip() for x in s.split(",") if x.strip()]


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/filters")
def filters():
    return _safe(q.filters)


@app.get("/api/overview")
def overview():
    return _safe(q.overview)


# ---------------------------------------------------------------- skills
@app.get("/api/skills/top")
def top_skills(role: Optional[str] = None, city: Optional[str] = None, exp_band: Optional[str] = None,
               category: Optional[str] = None, source: Optional[str] = None, limit: int = Query(20, ge=1, le=60)):
    return _safe(q.top_skills, role, city, exp_band, category, source, limit)


@app.get("/api/skills/role-matrix")
def role_matrix(limit: int = Query(15, ge=5, le=30)):
    return _safe(q.role_skill_matrix, limit)


@app.get("/api/skills/ladder")
def ladder():
    return _safe(q.skill_ladder)


@app.get("/api/skills/snapshot")
def snapshot(skills: str = Query(..., description="comma separated skill names")):
    return _safe(q.snapshot_compare, _split(skills))


@app.get("/api/skills/premium")
def premium():
    return _safe(q.salary_premium_all)


@app.get("/api/skills/momentum")
def momentum(status: Optional[str] = None):
    return _safe(q.momentum, status)


@app.get("/api/skills/cooccurrence")
def cooc(limit: int = Query(25, ge=5, le=100)):
    return _safe(q.cooccurrence, limit)


# ---------------------------------------------------------------- forecasting engine
@app.get("/api/forecast/status")
def fstatus():
    return _safe(q.forecast_status)


@app.get("/api/forecast/demo/metrics")
def fdemo_metrics():
    return _safe(q.forecast_demo_metrics)


@app.get("/api/forecast/demo/{skill}")
def fdemo(skill: str):
    res = _safe(q.forecast_demo, skill)
    if not res["series"]:
        raise HTTPException(404, f"No demo forecast for '{skill}'")
    return res


# ---------------------------------------------------------------- ML predictions
@app.get("/api/models/metrics")
def model_metrics():
    return _safe(q.model_metrics)


@app.get("/api/predict/options")
def salary_options():
    return _safe(pr.salary_options)


@app.get("/api/predict/salary")
def salary(role: str, city: str, experience: float = Query(2, ge=0, le=30), work_mode: str = "On-site",
           company_size: str = "Small/Startup (<100)", skills: str = ""):
    return _safe(pr.predict_salary, role, city, experience, work_mode, company_size, _split(skills))


@app.get("/api/career/options")
def career_options():
    return _safe(pr.career_options)


@app.get("/api/career/advice")
def career(skills: str, target_role: Optional[str] = None, experience: float = Query(2, ge=0, le=30)):
    return _safe(pr.career_advice, _split(skills), target_role, experience)


# ---------------------------------------------------------------- other pages
@app.get("/api/locations")
def locations():
    return _safe(q.locations)


@app.get("/api/locations/heatmap")
def heatmap():
    return _safe(q.city_skill_heatmap)


@app.get("/api/clusters")
def clusters():
    return _safe(q.clusters)


@app.get("/api/curriculum")
def curriculum():
    return _safe(q.curriculum)


@app.get("/api/freshers")
def freshers():
    return _safe(q.freshers)


@app.get("/api/jobs")
def jobs(role: Optional[str] = None, city: Optional[str] = None, limit: int = Query(25, ge=1, le=100)):
    return _safe(q.jobs_sample, role, city, limit)


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
