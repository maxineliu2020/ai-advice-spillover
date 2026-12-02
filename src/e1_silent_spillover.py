"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

E1: Does showing the AI panel change readers' reports on findings the AI says nothing about?

Under the within-read exclusion restriction used by row-level selective-display policies
("a finding's report depends only on whether ITS OWN suggestion is shown"), findings without
any AI suggestion ("AI-silent") must have zero display effect. Collab-CXR randomizes the whole
AI panel per read, so this sharp null is testable by randomization inference.

Outcome transformation: Y minus case mean minus reader mean (computed on all reads regardless
of arm) -- invariant to the assignment, so within-stratum permutation p-values are exact
(Monte-Carlo) for the sharp null of no effect on every silent finding.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

SEED = 20261201
NPERM = 2000
OUT = C.ROOT / "results"


def classify(paths, ai, parents):
    """Silent finding classes: A = has an AI ancestor in the interface hierarchy;
    D = has an AI descendant (silent parent); U = neither (hierarchy-unrelated)."""
    desc = {k: set() for k in paths}
    for k in paths:
        for a in C.ancestors(k, parents):
            desc[a].add(k)
    cls = {}
    for k in paths:
        if k in ai:
            continue
        anc = set(C.ancestors(k, parents))
        if anc & set(ai):
            cls[k] = "A"
        elif desc[k] & set(ai):
            cls[k] = "D"
        else:
            cls[k] = "U"
    return cls


def residualize(Y, reads):
    R = Y.copy()
    R = R - R.groupby(reads["patient_id"].values).transform("mean")
    R = R - R.groupby(reads["experiment_id"].values).transform("mean")
    return R.values


def strata(reads, design):
    if design == 1:
        return reads["experiment_id"].astype(str) + "|" + reads["with_ch"].astype(str)
    return (reads["experiment_id"].astype(str) + "|" + reads["patient_id"].astype(str)
            + "|" + reads["with_ch"].astype(str))


def permute_within(a, groups, rng):
    """Permute treatment vector a within groups (vectorised via random sort keys)."""
    key = rng.random(len(a))
    order = np.lexsort((key, groups))
    base = np.lexsort((np.arange(len(a)), groups))
    out = np.empty_like(a)
    out[base] = a[order]
    return out


def effects(R, a):
    a = a.astype(bool)
    return R[a].mean(0) - R[~a].mean(0)


def run(design, data, cls, outcome="prob"):
    reads = data["reads"]
    m = (reads["design"] == design).values
    rd = reads[m].reset_index(drop=True)
    Y = data["Y"][m].reset_index(drop=True)
    if outcome == "abserr_us":  # absolute error vs US 5-reader panel mean (all findings have it)
        us = C.wide_case(data["case"], "us", data["paths"])
        Y = (Y - us.loc[rd["patient_id"]].reset_index(drop=True)).abs()
    sil = [k for k in data["paths"] if k in cls]
    R = residualize(Y[sil], rd)
    a = rd["with_ai"].values.astype(int)
    g = pd.factorize(strata(rd, design))[0]
    obs = effects(R, a)
    rng = np.random.default_rng(SEED + design)
    perm = np.empty((NPERM, len(sil)))
    for b in range(NPERM):
        perm[b] = effects(R, permute_within(a, g, rng))
    sd = perm.std(0)
    z = obs / sd
    res = {"design": design, "outcome": outcome, "n_reads": int(len(rd)),
           "n_readers": int(rd["experiment_id"].nunique()), "n_silent": len(sil)}
    groups = {"all": sil, **{c: [k for k in sil if cls[k] == c] for c in "ADU"}}
    for name, ks in groups.items():
        idx = [sil.index(k) for k in ks]
        T = (z[idx] ** 2).sum()
        Tp = ((perm[:, idx] / sd[idx]) ** 2).sum(1)
        mean_obs = obs[idx].mean()
        mean_perm = perm[:, idx].mean(1)
        res[name] = {"k": len(ks), "omnibus_chi2": float(T),
                     "p_omnibus": float((1 + (Tp >= T).sum()) / (NPERM + 1)),
                     "mean_effect": float(mean_obs),
                     "p_mean_two_sided": float((1 + (np.abs(mean_perm) >= abs(mean_obs)).sum()) / (NPERM + 1)),
                     "sum_effect": float(obs[idx].sum())}
    per = pd.DataFrame({"pathology": sil, "class": [cls[k] for k in sil], "effect": obs,
                        "perm_sd": sd, "z": z,
                        "p_perm": [(1 + (np.abs(perm[:, i]) >= abs(obs[i])).sum()) / (NPERM + 1)
                                   for i in range(len(sil))]})
    return res, per


def main():
    data = C.load()
    parents = C.infer_parents(data)
    ai = C.ai_labels(data["case"])
    cls = classify(data["paths"], ai, parents)
    pd.DataFrame([{"pathology": k, "parent": parents.get(k, (None, None))[0],
                   "parent_score": parents.get(k, (None, None))[1], "ai_label": k in ai,
                   "silent_class": cls.get(k, "AI")} for k in data["paths"]]).to_csv(
        OUT / "hierarchy_inferred.csv", index=False)
    allres = []
    for outcome in ["prob", "abserr_us"]:
        for design in [1, 2]:
            res, per = run(design, data, cls, outcome)
            allres.append(res)
            per.to_csv(OUT / f"e1_silent_effects_D{design}_{outcome}.csv", index=False)
            print(json.dumps(res, indent=1))
    (OUT / "e1_summary.json").write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
