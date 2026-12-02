"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

E3: magnitude, mechanism and negative control for the silent-finding spillover (exploratory).

(a) Noise-corrected spillover magnitude per class: sqrt(max(0, mean(effect^2 - perm_sd^2))),
    using E1 per-finding effects (absolute error vs US panel mean). Plain mean |effect| is biased
    upward by sampling noise, so we report the corrected RMS as the benchmark for delta*.
(b) Value dependence ("satisfaction of search" check): is the display effect on hierarchy-unrelated
    (class U) findings larger in cases where the AI flags something (max AI probability over its
    15 labels > 0.5)? Randomization test of the interaction (difference of effects between the two
    case groups), permuting the display label within the E1 strata.
(c) Negative control: fake 'display' labels assigned at random within strata among NO-AI reads only
    (Design 1). The E1 omnibus test must then reject at about its nominal rate.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import e1_silent_spillover as E1

OUT = C.ROOT / "results"
SEED = 99


def corrected_rms(per):
    return {c: float(np.sqrt(max(0.0, (g.effect ** 2 - g.perm_sd ** 2).mean())))
            for c, g in per.groupby("class")} | {
        "all": float(np.sqrt(max(0.0, (per.effect ** 2 - per.perm_sd ** 2).mean())))}


def sos_test(data, cls, design, nperm=2000):
    reads = data["reads"]
    m = (reads["design"] == design).values
    rd = reads[m].reset_index(drop=True)
    U = [k for k in data["paths"] if cls.get(k) == "U"]
    R = E1.residualize(data["Y"][m].reset_index(drop=True)[U], rd).mean(1)
    alg = C.wide_case(data["case"], "alg", data["paths"])
    ai = C.ai_labels(data["case"])
    flag = (alg[ai].max(1) > 0.5).loc[rd["patient_id"]].values
    a = rd["with_ai"].values.astype(int)
    g = pd.factorize(E1.strata(rd, design))[0]

    def stat(a):
        e1 = R[flag & (a == 1)].mean() - R[flag & (a == 0)].mean()
        e0 = R[~flag & (a == 1)].mean() - R[~flag & (a == 0)].mean()
        return e1, e0, e1 - e0
    e1, e0, d = stat(a)
    rng = np.random.default_rng(SEED + design)
    P = np.array([stat(E1.permute_within(a, g, rng))[2] for _ in range(nperm)])
    return {"design": design, "share_reads_flagged": float(flag.mean()),
            "effect_U_flagged": float(e1), "effect_U_not_flagged": float(e0),
            "interaction": float(d), "p_interaction": float((1 + (np.abs(P) >= abs(d)).sum()) / (nperm + 1))}


def negative_control(data, cls, reps=100, nperm=200):
    reads = data["reads"]
    m = ((reads["design"] == 1) & (~reads["with_ai"])).values
    rd = reads[m].reset_index(drop=True)
    sil = [k for k in data["paths"] if k in cls]
    R = E1.residualize(data["Y"][m].reset_index(drop=True)[sil], rd)
    g = pd.factorize(E1.strata(rd, 1))[0]
    rng = np.random.default_rng(SEED)
    ps = []
    for r in range(reps):
        a = (rng.random(len(rd)) < 0.5).astype(int)
        z = E1.effects(R, a)
        perm = np.array([E1.effects(R, E1.permute_within(a, g, rng)) for _ in range(nperm)])
        sd = perm.std(0)
        T = ((z / sd) ** 2).sum()
        Tp = ((perm / sd) ** 2).sum(1)
        ps.append((1 + (Tp >= T).sum()) / (nperm + 1))
    ps = np.array(ps)
    return {"reps": reps, "nperm": nperm, "reject_rate_0.05": float((ps <= 0.05).mean()),
            "median_p": float(np.median(ps))}


def main():
    data = C.load()
    parents = C.infer_parents(data)
    cls = E1.classify(data["paths"], C.ai_labels(data["case"]), parents)
    res = {"corrected_rms_abserr_us": {}, "sos": [], "negative_control": None}
    for d in [1, 2]:
        per = pd.read_csv(OUT / f"e1_silent_effects_D{d}_abserr_us.csv")
        res["corrected_rms_abserr_us"][f"D{d}"] = corrected_rms(per)
        per = pd.read_csv(OUT / f"e1_silent_effects_D{d}_prob.csv")
        res["corrected_rms_abserr_us"][f"D{d}_prob"] = corrected_rms(per)
        res["sos"].append(sos_test(data, cls, d))
    res["negative_control"] = negative_control(data, cls)
    print(json.dumps(res, indent=1))
    (OUT / "e3_mechanism.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
