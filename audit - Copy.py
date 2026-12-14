"""Measure the REAL accuracy of skill extraction by hand-labelling 200 random postings.

  python -m src.audit make      -> writes data/audit/to_label.csv   (columns: job_id, text, predicted_skills, true_skills)
  (open it in Excel, fix the true_skills column: skills separated by |, then save)
  python -m src.audit score     -> prints precision / recall / F1
"""
import sys

import pandas as pd

from .config import DATA
from .skill_extraction import extract_skills

AUD = DATA / "audit"
AUD.mkdir(exist_ok=True)
FILE = AUD / "to_label.csv"


def make():
    from . import ingest, preprocess
    jobs, _, _ = ingest.load_all()
    jobs = preprocess.clean(jobs)
    s = jobs.sample(200, random_state=7)
    out = pd.DataFrame({"job_id": s["job_id"], "text": s["description"].str.slice(0, 700)})
    out["predicted_skills"] = out["text"].map(lambda t: "|".join(extract_skills(t)))
    out["true_skills"] = out["predicted_skills"]       # start from the prediction; you only FIX mistakes
    out.to_csv(FILE, index=False)
    print(f"Wrote {FILE}. Edit 'true_skills' (use | between skills), then run: python -m src.audit score")


def score():
    d = pd.read_csv(FILE).fillna("")
    tp = fp = fn = 0
    for p, t in zip(d["predicted_skills"], d["true_skills"]):
        P, T = set(filter(None, p.split("|"))), set(filter(None, t.split("|")))
        tp, fp, fn = tp + len(P & T), fp + len(P - T), fn + len(T - P)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"precision={pr:.3f} recall={rc:.3f} F1={2 * pr * rc / max(pr + rc, 1e-9):.3f}  (n=200 postings)")


if __name__ == "__main__":
    {"make": make, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
