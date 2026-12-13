"""Decode imagined object categories from fMRI (Generic Object Decoding data).

Train on brain activity while subjects SAW 50 categories,
test on activity while they IMAGINED the same categories.
"""
import os

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

API = "https://api.figshare.com/v2/articles/7387130"


def download(name, urls):
    if os.path.exists(name):
        return
    with requests.get(urls[name], stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(name + ".part", "wb") as out:
            for chunk in r.iter_content(1024 * 1024):
                out.write(chunk)
    os.replace(name + ".part", name)


def load(name):
    with h5py.File(name, "r") as h:
        data = h["dataset"][:]
        keys = [k.decode() for k in h["metadata/key"][:]]
        meta = h["metadata/value"][:]

    def col(key):
        return data[:, meta[keys.index(key)] == 1]

    dtype, run, cat = (col(k)[:, 0].astype(int)
                       for k in ("DataType", "Run", "category_index"))

    # Normalize higher visual cortex signal within each run
    X = pd.DataFrame(col("ROI_HVC"))
    g = X.groupby([dtype, run])
    X = ((X - g.transform("mean")) / g.transform("std")).fillna(0).to_numpy()
    return X, dtype, cat


def main():
    response = requests.get(API, timeout=60)
    response.raise_for_status()
    urls = {f["name"]: f["download_url"] for f in response.json()["files"]}
    hit1 = hit5 = total = 0

    for s in range(1, 6):
        name = f"Subject{s}.h5"
        download(name, urls)
        X, dtype, cat = load(name)
        seen, imag = dtype == 2, dtype == 3  # 2 = perception, 3 = imagery

        model = make_pipeline(
            SelectKBest(f_classif, k=min(500, X.shape[1])),
            LogisticRegression(C=0.01, max_iter=3000),
        ).fit(X[seen], cat[seen])

        order = model.classes_[np.argsort(-model.predict_proba(X[imag]), axis=1)]
        truth = cat[imag]
        a = (order[:, 0] == truth).sum()
        b = (order[:, :5] == truth[:, None]).any(1).sum()
        hit1, hit5, total = hit1 + a, hit5 + b, total + len(truth)
        print(f"Subject {s}: Top-1 {a / len(truth):.1%} | Top-5 {b / len(truth):.1%}")

    for label, hits, chance in (("Top-1", hit1, 0.02), ("Top-5", hit5, 0.10)):
        p = binomtest(int(hits), int(total), chance, alternative="greater").pvalue
        print(f"All subjects {label}: {hits / total:.1%} (chance {chance:.0%}), p = {p:.2g}")


if __name__ == "__main__":
    main()
