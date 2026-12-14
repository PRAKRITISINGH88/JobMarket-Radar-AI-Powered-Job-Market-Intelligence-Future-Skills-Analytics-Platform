"""Step 6 - Job-profile clustering (TF-IDF over skills + K-Means)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from .config import SEED


def cluster_jobs(jobs: pd.DataFrame, js: pd.DataFrame, k_range=range(4, 9)):
    docs = js.groupby("job_id")["skill"].apply(lambda s: "|".join(s))
    docs = docs.reindex(jobs["job_id"]).fillna("")
    has = (docs != "").to_numpy()                      # postings with no extracted skill cannot be clustered
    docs = docs[has]
    vec = TfidfVectorizer(tokenizer=lambda t: t.split("|"), token_pattern=None, lowercase=False)
    X = vec.fit_transform(docs.values)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(X.shape[0], size=min(3000, X.shape[0]), replace=False)
    scores = {}
    for k in k_range:
        lab = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit_predict(X[sample])
        scores[k] = silhouette_score(X[sample], lab)
    best_k = max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X)
    terms = np.array(vec.get_feature_names_out())
    jobs = jobs.copy()
    jobs["cluster_id"] = -1
    jobs.loc[has, "cluster_id"] = km.labels_
    rows = []
    for c in range(best_k):
        top = terms[np.argsort(km.cluster_centers_[c])[::-1][:6]].tolist()
        members = jobs[jobs["cluster_id"] == c]
        rows.append({"cluster_id": c, "label": " + ".join(top[:3]), "size": len(members),
                     "top_skills": ", ".join(top), "dominant_role": members["role"].mode().iat[0],
                     "avg_salary_lpa": round(members["salary_lpa"].mean(), 2)})
    return jobs, pd.DataFrame(rows), {"best_k": int(best_k), "silhouette": {int(k): round(v, 4) for k, v in scores.items()}}
