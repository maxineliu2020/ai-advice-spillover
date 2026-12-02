"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

Stage 4 (analysis choices fixed before running).

E8  truth-proxy sensitivity of E5 (suggestion vs content; error propagation).
E9  spillover-aware re-evaluation of the published per-finding rule (E2) with a case-specific plug-in spillover.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import e1_silent_spillover as E1
import e2_breakdown as E2
import e5_channels as E5

OUT = C.ROOT / "results"
SEED = 6161
NBOOT = 1000


def effects_vs(data, design, ks, ref):
    """Case x finding display effect on residualized outcome; ref None = probability, else |prob - ref|."""
    reads = data["reads"]
    m = (reads["design"] == design).values
    rd = reads[m].reset_index(drop=True)
    Y = data["Y"][m].reset_index(drop=True)[ks]
    if ref is not None:
        Y = (Y - ref[ks].loc[rd["patient_id"]].reset_index(drop=True)).abs()
    R = pd.DataFrame(E1.residualize(Y, rd), columns=ks)
    a = rd["with_ai"].values.astype(int)
    R["pid"] = rd["patient_id"].values
    return (R[a == 1].groupby("pid")[ks].mean() - R[a == 0].groupby("pid")[ks].mean()).dropna()


def e8(data, A, anc, alg, rng):
    W = lambda col: C.wide_case(data["case"], col, data["paths"])
    proxies = {"vn": [W("vn")], "allmean": [W("allmean")], "us_bin": [W("us_bin")], "us+vn": [W("us"), W("vn")]}
    out = []
    for name, T in proxies.items():
        ref = sum(T) / len(T)
        for d in [1, 2]:
            ep = effects_vs(data, d, A, None)
            ee = effects_vs(data, d, A, ref)
            idx = ep.index.intersection(ee.index)
            algr = pd.DataFrame({k: alg.loc[idx, anc[k]].max(1) for k in A})
            Z = []
            for t in T:
                Z += [pd.DataFrame({k: t.loc[idx, anc[k]].max(1) for k in A}), t.loc[idx, A]]
            refr = pd.DataFrame({k: ref.loc[idx, anc[k]].max(1) for k in A})
            aierr = (algr - refr).abs()
            for test, Y, X in [("E5a_value_given_truth", ep.loc[idx, A], algr),
                               ("E5b_error_propagation", ee.loc[idx, A], aierr)]:
                b, t, p = E5.freedman_lane(E5.dm(X), [E5.dm(z) for z in Z], E5.dm(Y), rng)
                out.append({"truth": name, "design": d, "test": test, "coef": b, "t_robust": t, "p_perm": p})
    return out


def e9(data, sil, A, rng):
    pi_all = E2.case_features(data["case"])
    W = lambda col: C.wide_case(data["case"], col, data["paths"])
    rows = []
    for d in [1, 2]:
        for ref in ["chex", "us_bin", "us"]:
            m1, m0, n = E2.arm_means(data, d, ref)
            sref = W("us" if ref == "chex" else ref)  # silent findings have no CheXbert label
            es = effects_vs(data, d, sil, sref)
            for variant, ks in [("all_silent", sil), ("classA", A)]:
                s = es[ks].mean(1)
                ids = m1.index.intersection(s.index)
                pi = pi_all.loc[ids]

                def val(pi, m1, m0, n, s):
                    base = E2.values(pi, m1, m0, n)
                    w = n / n.sum()
                    k = pi.shape[1]
                    mixed = ((pi.sum(1) > 0) & (pi.sum(1) < k)).astype(float)
                    hidden_share = (1 - pi).sum(1) / k  # per-row normalized
                    adj = float((w * mixed * hidden_share * s).sum())
                    return {**base, "spill_adj": adj, "V_splice_adj": base["V_splice"] + adj,
                            "gain_adj": base["gain_vs_always"] - adj}

                est = val(pi, m1.loc[ids], m0.loc[ids], n.loc[ids], s.loc[ids])
                B = []
                for _ in range(NBOOT):
                    b = rng.choice(ids, len(ids), replace=True)
                    r = lambda x: x.loc[b].reset_index(drop=True)
                    B.append(val(r(pi), r(m1), r(m0), r(n), r(s)))
                B = pd.DataFrame(B)
                rec = {"design": d, "reference": ref, "spill_from": variant,
                       **{k: est[k] for k in ["gain_vs_always", "spill_adj", "gain_adj", "delta_star"]}}
                for k in ["gain_vs_always", "spill_adj", "gain_adj"]:
                    rec[k + "_ci"] = [float(B[k].quantile(.025)), float(B[k].quantile(.975))]
                rec["P_gain_adj_le_0"] = float((B["gain_adj"] <= 0).mean())
                rows.append(rec)
    return rows


def main():
    data = C.load()
    parents = C.infer_parents(data)
    ai = C.ai_labels(data["case"])
    cls = E1.classify(data["paths"], ai, parents)
    sil = [k for k in data["paths"] if k in cls]
    A = [k for k in sil if cls[k] == "A"]
    anc = {k: [a for a in C.ancestors(k, parents) if a in ai] for k in A}
    alg = C.wide_case(data["case"], "alg", data["paths"])
    rng = np.random.default_rng(SEED)
    r8 = e8(data, A, anc, alg, rng)
    r9 = e9(data, sil, A, rng)
    pd.DataFrame(r8).to_csv(OUT / "e8_truth_sensitivity.csv", index=False)
    pd.DataFrame(r9).to_csv(OUT / "e9_spillover_aware_policy.csv", index=False)
    (OUT / "e8_e9_summary.json").write_text(json.dumps({"e8": r8, "e9": r9}, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(r8).to_string(index=False))
    print(pd.DataFrame(r9).drop(columns=["delta_star"]).to_string(index=False))


if __name__ == "__main__":
    main()
