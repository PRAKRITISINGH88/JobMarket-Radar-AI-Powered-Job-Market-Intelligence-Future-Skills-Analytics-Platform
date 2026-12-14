"""Step 3 - NLP skill extraction.

Approach: dictionary / taxonomy matching with word-boundary regexes (fast, explainable,
no GPU needed). Every alias is normalised to a canonical skill. An optional spaCy
PhraseMatcher version is described in docs/BLUEPRINT.md.
"""
import re

import pandas as pd

from .config import CLEAN_JOBS
from .skills_taxonomy import SKILL_CATEGORY, TAXONOMY


def _compile():
    pats = {}
    for skill, (_, aliases) in TAXONOMY.items():
        # very short names ("R", "Go") only match via explicit aliases, otherwise they hit normal words
        names = aliases + ([skill] if len(skill) > 2 else [])
        alts = sorted({a.lower() for a in names}, key=len, reverse=True)
        body = "|".join(re.escape(a) for a in alts)
        # boundaries that also protect C++, C#, node.js, JavaScript vs Java ...
        pats[skill] = re.compile(rf"(?<![a-z0-9+#.])(?:{body})(?![a-z0-9+#])")
    return pats


_PATTERNS = _compile()


def extract_skills(text: str) -> list:
    t = str(text).lower()
    return [s for s, p in _PATTERNS.items() if p.search(t)]


def extract_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for jid, text in zip(df["job_id"], df["description"]):
        for s in extract_skills(text):
            rows.append((jid, s, SKILL_CATEGORY[s]))
    return pd.DataFrame(rows, columns=["job_id", "skill", "category"])


def evaluate(df: pd.DataFrame, js: pd.DataFrame) -> dict:
    """Micro precision/recall/F1 against the generator's ground truth (synthetic data only)."""
    if "skills_truth" not in df.columns:
        return {}
    truth = {(j, s) for j, ss in zip(df["job_id"], df["skills_truth"].fillna("")) for s in ss.split("|") if s}
    pred = set(zip(js["job_id"], js["skill"]))
    tp = len(truth & pred)
    p = tp / max(len(pred), 1)
    r = tp / max(len(truth), 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def main():
    df = pd.read_csv(CLEAN_JOBS)
    js = extract_all(df)
    print(f"[skills] {len(js):,} job-skill pairs, {js['skill'].nunique()} distinct skills")
    print("[skills] extraction quality vs ground truth:", evaluate(df, js))


if __name__ == "__main__":
    main()
