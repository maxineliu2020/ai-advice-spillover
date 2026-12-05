"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

E1 re-run with a permutation that follows how the experiment assigned conditions.

The readers did not get AI on a read-by-read basis. Conditions came in blocks of
consecutive reads:
  Design 1: one session, four blocks of 15 reads, one condition per block.
  Design 2: four sessions of 60 reads, each session cut into twelve blocks of 5 reads.
Reads inside a block share the same moment of the session, so they can move together for
reasons unrelated to AI. Shuffling single reads ignores that and can make p-values too small.

Here whole blocks are shuffled, and only the AI label moves (clinical history stays fixed):
  Design 1: within reader x history level, the AI and no-AI blocks may swap.
  Design 2: within reader x session x history level, the 3 AI and 3 no-AI blocks are re-drawn.
The test statistic is the same as in e1_silent_spillover.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from e1_silent_spillover import classify, residualize, effects

SEED = 20261205
NPERM = 4000
OUT = C.ROOT / "results"


def blocks(rd):
    """Block id = run of identical condition in reading order within reader x session."""
    rd = rd.copy()
    rd["_i"] = np.arange(len(rd))
    rd = rd.sort_values(["experiment_id", "experiment_session", "round"])
    new = (rd["treatment"] != rd["treatment"].shift()) | \
          (rd["experiment_id"] != rd["experiment_id"].shift()) | \
          (rd["experiment_session"] != rd["experiment_session"].shift())
    rd["block"] = new.cumsum() - 1
    return rd.sort_values("_i")["block"].values


def block_tables(rd, design):
    b = blocks(rd)
    bt = pd.DataFrame({"block": b, "reader": rd["experiment_id"].values,
                       "session": rd["experiment_session"].values,
                       "ch": rd["with_ch"].values, "ai": rd["with_ai"].values.astype(int)})
    bt = bt.groupby("block").agg(reader=("reader", "first"), session=("session", "first"),
                                 ch=("ch", "first"), ai=("ai", "first"), n=("ai", "size"))
    assert (rd.groupby(b)["with_ai"].nunique() == 1).all()
    if design == 1:
        stratum = bt["reader"].astype(str) + "|" + bt["ch"].astype(str)
    else:
        stratum = bt["reader"].astype(str) + "|" + bt["session"].astype(str) + "|" + bt["ch"].astype(str)
    bt["stratum"] = pd.factorize(stratum)[0]
    return b, bt


def shuffle_blocks(ai_block, stratum, rng):
    key = rng.random(len(ai_block))
    order = np.lexsort((key, stratum))
    base = np.lexsort((np.arange(len(ai_block)), stratum))
    out = np.empty_like(ai_block)
    out[base] = ai_block[order]
    return out


def run(design, data, cls, outcome):
    reads = data["reads"]
    m = (reads["design"] == design).values
    rd = reads[m].reset_index(drop=True)
    Y = data["Y"][m].reset_index(drop=True)
    if outcome == "abserr_us":
        us = C.wide_case(data["case"], "us", data["paths"])
        Y = (Y - us.loc[rd["patient_id"]].reset_index(drop=True)).abs()
    sil = [k for k in data["paths"] if k in cls]
    R = residualize(Y[sil], rd)
    b, bt = block_tables(rd, design)
    a = rd["with_ai"].values.astype(int)
    obs = effects(R, a)
    ai_block = bt["ai"].values
    stratum = bt["stratum"].values
    rng = np.random.default_rng(SEED + design)
    perm = np.empty((NPERM, len(sil)))
    for i in range(NPERM):
        perm[i] = effects(R, shuffle_blocks(ai_block, stratum, rng)[b])
    sd = perm.std(0)
    z = obs / sd
    res = {"design": design, "outcome": outcome, "n_reads": int(len(rd)),
           "n_blocks": int(len(bt)), "block_sizes": sorted(bt["n"].unique().tolist()),
           "n_strata": int(bt["stratum"].nunique())}
    groups = {"all": sil, **{c: [k for k in sil if cls[k] == c] for c in "ADU"}}
    for name, ks in groups.items():
        idx = [sil.index(k) for k in ks]
        T = (z[idx] ** 2).sum()
        Tp = ((perm[:, idx] / sd[idx]) ** 2).sum(1)
        mean_obs = obs[idx].mean()
        mean_perm = perm[:, idx].mean(1)
        res[name] = {"k": len(ks), "omnibus_chi2": round(float(T), 1),
                     "p_omnibus": round(float((1 + (Tp >= T).sum()) / (NPERM + 1)), 4),
                     "mean_effect": round(float(mean_obs), 5),
                     "p_mean_two_sided": round(float((1 + (np.abs(mean_perm) >= abs(mean_obs)).sum()) / (NPERM + 1)), 4)}
    return res


def main():
    data = C.load()
    parents = C.infer_parents(data)
    ai = C.ai_labels(data["case"])
    cls = classify(data["paths"], ai, parents)
    allres = []
    for outcome in ["prob", "abserr_us"]:
        for design in [1, 2]:
            res = run(design, data, cls, outcome)
            allres.append(res)
            print(json.dumps(res))
    (OUT / "e1_block_permutation.json").write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
