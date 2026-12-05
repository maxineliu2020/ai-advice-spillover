"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

Shared data loading.

Builds a wide read-level table from the public Collab-CXR file data_public.txt.gz:
one row per experimental read = (design, reader experiment_id, patient_id, treatment),
one column per pathology (104), holding the reader's reported probability.
Reference columns (US / Vietnam panel means, CheXbert labels) and AI predictions are
case x pathology attributes and are returned as separate wide tables.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data_public.txt.gz"
CACHE = ROOT / "data" / "cache_wide.pkl"
EXPECTED_SHA256 = "dc510cb01da6d1eaf00f12d73d987867a6985381b5abe0446eeda4ed3e52f0a9"

TARGETS = ["41_cardiomegaly", "28_pleural_effusion", "10_consolidation",
           "12_atelectasis", "24_pneumothorax"]  # five findings used by Nour & Noor


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load():
    """Return dict with reads (index table), Y (reads x 104 probabilities), case-level tables.

    The raw file is checked on every call; the cache is used only if it was built from that same file."""
    assert DATA.exists(), "data/data_public.txt.gz not found; run src/run_all.py to download it"
    h = sha256(DATA)
    assert h == EXPECTED_SHA256, "data_public.txt.gz hash mismatch"
    if CACHE.exists():
        cached = pd.read_pickle(CACHE)
        if isinstance(cached, dict) and cached.get("source_sha256") == h:
            return cached
    cols = ["design", "experiment_id", "uid_clean", "patient_id", "pathology", "treatment",
            "probability", "visible", "level", "with_ai", "with_ch", "group_ground_truth",
            "alg_pred", "chexbert_label", "gt_average_us", "gt_average_vietnam",
            "gt_binary_simple_us", "gt_binary_simple_vietnam", "gt_average_all", "experiment_session", "round"]
    d = pd.read_csv(DATA, sep="\t", usecols=cols, low_memory=False)
    paths = sorted(d["pathology"].unique())
    # case x pathology attributes (identical across readers)
    case = d.groupby(["patient_id", "pathology"]).agg(
        alg=("alg_pred", "first"), chex=("chexbert_label", "first"),
        us=("gt_average_us", "first"), vn=("gt_average_vietnam", "first"),
        us_bin=("gt_binary_simple_us", "first"), vn_bin=("gt_binary_simple_vietnam", "first"), allmean=("gt_average_all", "first"),
        level=("level", "first")).reset_index()
    e = d[(~d["group_ground_truth"]) & (d["treatment"] != "warmup") & d["design"].isin([1, 2])]
    key = ["design", "experiment_id", "uid_clean", "patient_id", "treatment", "with_ai", "with_ch",
           "experiment_session", "round"]
    Y = e.pivot_table(index=key, columns="pathology", values="probability", aggfunc="first")
    V = e.pivot_table(index=key, columns="pathology", values="visible", aggfunc="first")
    Y = Y[paths]
    V = V[paths].astype(float)
    reads = Y.index.to_frame(index=False)
    out = {"reads": reads, "Y": Y.reset_index(drop=True), "V": V.reset_index(drop=True),
           "case": case, "paths": paths, "source_sha256": h}
    pd.to_pickle(out, CACHE)
    return out


def wide_case(case, col, paths):
    """case x pathology attribute as patient_id x pathology wide table."""
    return case.pivot(index="patient_id", columns="pathology", values=col)[paths]


def ai_labels(case):
    return sorted(case.loc[case["alg"].notna(), "pathology"].unique())


def infer_parents(data):
    """Infer interface hierarchy: parent of a level-L finding is the level L-1 finding whose
    'reported probability > 0' best matches the child's visibility flag (balanced accuracy).
    Purely data-derived: an inferred, not official, hierarchy."""
    Y, V, case = data["Y"], data["V"], data["case"]
    lvl = case.groupby("pathology")["level"].first()
    parents = {}
    for k in data["paths"]:
        L = lvl[k]
        if L == 0:
            continue
        v = V[k].values > 0.5
        best, bp = -1, None
        for p in lvl.index[lvl == L - 1]:
            s = Y[p].values > 0
            # parent must be positive whenever child visible: P(s|v) high, P(v|s) high
            if v.sum() == 0 or s.sum() == 0:
                continue
            score = (s[v].mean() + v[s].mean()) / 2
            if score > best:
                best, bp = score, p
        parents[k] = (bp, round(float(best), 4))
    return parents


def ancestors(k, parents):
    out = []
    while k in parents and parents[k][0] is not None:
        k = parents[k][0]
        out.append(k)
    return out
