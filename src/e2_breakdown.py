"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

E2: How much cross-finding spillover would overturn a row-level selective-display policy?

Policy audited: the published surrogate tree of Nour & Noor (upstream repo, frozen commit 284c436),
re-derived by running the authors' own script (Nour & Noor, commit 284c436). It decides per case x pathology
using alg_pred, case_difficulty (from gt_average_all) and case_ai_accuracy (1 - |alg - CheXbert|);
we recompute these features exactly as their code does, on all reads (no train/test split: this is a
structural audit, not a performance validation).

Quantities (per design, five target findings, normalized per-row loss):
  q        share of reads whose five decisions are mixed (some shown, some hidden)
  V_splice value from splicing bundle arms row by row (identified by the experiment)
  V_always, V_never
  delta*   breakdown spillover: the average per-row loss shift on rows of mixed reads at which the
           policy's advantage over always-AI disappears:  delta* = (V_always - V_splice) / (q)
           (rows of non-mixed reads are evaluated at an observed bundle, so carry no spillover).
Benchmark: E1 measured display effects on AI-silent findings, which face exactly the
counterfactual of a hidden row in a mixed read ("own suggestion absent, other suggestions shown").
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OUT = C.ROOT / "results"
SEED = 7
NBOOT = 1000


def tree(alg, diff, acc):
    """Surrogate tree as printed by the authors' script: 1 = show AI."""
    left = (alg <= 0.175) & (diff <= 0.815)
    right = (alg > 0.175) & (acc <= 0.515) & (alg <= 0.535)
    return (left | right).astype(int)


def case_features(case):
    c = case[case["pathology"].isin(C.TARGETS)].copy()
    g = c["allmean"].clip(0.01, 0.99)
    c["diff"] = 1 - 2 * (g - 0.5).abs()
    c["acc"] = 1 - (c["alg"] - c["chex"]).abs()
    c["pi"] = tree(c["alg"], c["diff"], c["acc"])
    return c.pivot(index="patient_id", columns="pathology", values="pi")[C.TARGETS]


def arm_means(data, design, ref):
    """Case x target mean loss in AI reads (m1) and no-AI reads (m0); read counts per case."""
    reads = data["reads"]
    m = (reads["design"] == design).values
    rd = reads[m].reset_index(drop=True)
    Y = data["Y"][m].reset_index(drop=True)[C.TARGETS]
    R = C.wide_case(data["case"], ref, data["paths"])[C.TARGETS].loc[rd["patient_id"]].reset_index(drop=True)
    L = (Y - R).abs()
    L["pid"] = rd["patient_id"].values
    L["ai"] = rd["with_ai"].values
    m1 = L[L.ai].groupby("pid")[C.TARGETS].mean()
    m0 = L[~L.ai].groupby("pid")[C.TARGETS].mean()
    n = L.groupby("pid").size()
    return m1, m0, n


def values(pi, m1, m0, n):
    w = n / n.sum()
    mixed = ((pi.sum(1) > 0) & (pi.sum(1) < len(C.TARGETS))).astype(float)
    splice = (pi * m1 + (1 - pi) * m0).mean(1)
    va = m1.mean(1)
    vn = m0.mean(1)
    q = float((w * mixed).sum())
    out = {"q_mixed": q, "V_splice": float((w * splice).sum()), "V_always": float((w * va).sum()),
           "V_never": float((w * vn).sum()), "ai_shown_rows": float((w * pi.mean(1)).sum())}
    out["gain_vs_always"] = out["V_always"] - out["V_splice"]
    out["delta_star"] = out["gain_vs_always"] / q if q > 0 else np.nan
    return out


def main():
    data = C.load()
    pi_all = case_features(data["case"])
    rng = np.random.default_rng(SEED)
    rows = []
    for design in [1, 2]:
        for ref in ["chex", "us_bin", "us"]:
            m1, m0, n = arm_means(data, design, ref)
            pi = pi_all.loc[m1.index]
            est = values(pi, m1, m0, n)
            ids = m1.index.values
            boots = []
            for b in range(NBOOT):  # case-cluster bootstrap (readers held fixed)
                s = rng.choice(ids, len(ids), replace=True)
                bm1, bm0, bn = m1.loc[s].reset_index(drop=True), m0.loc[s].reset_index(drop=True), n.loc[s].reset_index(drop=True)
                bp = pi.loc[s].reset_index(drop=True)
                boots.append(values(bp, bm1, bm0, bn))
            B = pd.DataFrame(boots)
            rec = {"design": design, "reference": ref, **est}
            for k in ["q_mixed", "gain_vs_always", "delta_star"]:
                rec[k + "_ci"] = [float(B[k].quantile(0.025)), float(B[k].quantile(0.975))]
            rows.append(rec)
            print(json.dumps(rec))
    (OUT / "e2_breakdown.json").write_text(json.dumps(rows, indent=1))
    pd.DataFrame(rows).to_csv(OUT / "e2_breakdown.csv", index=False)


if __name__ == "__main__":
    main()
