"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

Stage 3 (analysis choices fixed before running).

E5  suggestion vs content: for class-A silent findings, does the display effect follow the AI's value for the
    related AI finding after controlling for the truth of that finding and of the silent finding itself?
    And does an AI error on the related finding raise the silent finding's error when AI is shown?
E6  interface gating: display effect on the visibility of class-A child rows.
E7  hierarchy-free robustness: E1 tests on U* = silent findings weakly correlated with every AI-scored finding.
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
SEED = 5151
NPERM = 2000
NC_REPS = 50


def case_effects(data, design, ks, outcome="prob", fake=None):
    """Case x finding display effect: mean residualized outcome in AI reads minus no-AI reads."""
    reads = data["reads"]
    m = (reads["design"] == design).values
    if fake is not None:
        m = m & (~reads["with_ai"]).values
    rd = reads[m].reset_index(drop=True)
    if outcome == "vis":
        Y = data["V"][m].reset_index(drop=True)[ks]
    else:
        Y = data["Y"][m].reset_index(drop=True)[ks]
        if outcome == "abserr_us":
            us = C.wide_case(data["case"], "us", data["paths"])[ks]
            Y = (Y - us.loc[rd["patient_id"]].reset_index(drop=True)).abs()
    R = pd.DataFrame(E1.residualize(Y, rd), columns=ks)
    a = rd["with_ai"].values.astype(int) if fake is None else fake(rd)
    R["pid"] = rd["patient_id"].values
    e = R[a == 1].groupby("pid")[ks].mean() - R[a == 0].groupby("pid")[ks].mean()
    return e.dropna()


def fit_t(X, Z, Y):
    """Pooled OLS of Y on [X, Z] (case x finding stacks, already demeaned). Return coef and case-clustered t of X."""
    n, m = Y.shape
    D = np.stack([X] + Z, axis=-1).reshape(n * m, -1)
    y = Y.reshape(-1)
    XtX_inv = np.linalg.pinv(D.T @ D)
    b = XtX_inv @ D.T @ y
    u = (y - D @ b).reshape(n, m)
    S = np.einsum("cmk,cm->ck", D.reshape(n, m, -1), u)  # case scores
    V = XtX_inv @ (S.T @ S) @ XtX_inv
    return float(b[0]), float(b[0] / np.sqrt(V[0, 0]))


def freedman_lane(X, Z, Y, rng, nperm=NPERM):
    n, m = Y.shape
    b, t = fit_t(X, Z, Y)
    if Z:
        Dz = np.stack(Z, -1).reshape(n * m, -1)
        g = np.linalg.lstsq(Dz, Y.reshape(-1), rcond=None)[0]
        fitted = (Dz @ g).reshape(n, m)
    else:
        fitted = np.zeros_like(Y)
    r = Y - fitted
    T = np.array([fit_t(X, Z, fitted + r[rng.permutation(n)])[1] for _ in range(nperm)])
    return b, t, float((1 + (np.abs(T) >= abs(t)).sum()) / (nperm + 1))


def dm(df):
    return (df - df.mean()).values  # demean per finding (column)


def e5_tests(e_prob, e_err, A, alg, us, anc, rng, label, nperm=NPERM):
    idx = e_prob.index.intersection(e_err.index)
    algr = pd.DataFrame({k: alg.loc[idx, anc[k]].max(1) for k in A})
    usr = pd.DataFrame({k: us.loc[idx, anc[k]].max(1) for k in A})
    usk = us.loc[idx, A]
    aierr = (algr - usr).abs()
    out = []
    specs = [("E5a_value_given_truth", e_prob.loc[idx, A], algr, [usr, usk]),
             ("E5a_value_no_controls", e_prob.loc[idx, A], algr, []),
             ("E5b_error_propagation", e_err.loc[idx, A], aierr, [usr, usk])]
    for name, Y, X, Z in specs:
        b, t, p = freedman_lane(dm(X), [dm(z) for z in Z], dm(Y), rng, nperm)
        out.append({"run": label, "test": name, "coef": b, "t_robust": t, "p_perm": p, "n_cases": len(idx), "k": len(A)})
    return out, algr, usr, aierr, idx


def main():
    data = C.load()
    parents = C.infer_parents(data)
    ai = C.ai_labels(data["case"])
    cls = E1.classify(data["paths"], ai, parents)
    sil = [k for k in data["paths"] if k in cls]
    A = [k for k in sil if cls[k] == "A"]
    anc = {k: [a for a in C.ancestors(k, parents) if a in ai] for k in A}
    alg = C.wide_case(data["case"], "alg", data["paths"])
    us = C.wide_case(data["case"], "us", data["paths"])
    rng = np.random.default_rng(SEED)
    res, bins, gate = [], [], []
    for d in [1, 2]:
        ep = case_effects(data, d, A, "prob")
        ee = case_effects(data, d, A, "abserr_us")
        r, algr, usr, aierr, idx = e5_tests(ep, ee, A, alg, us, anc, rng, f"D{d}")
        res += r
        # descriptive bins for figures: AI value (given truth) and AI error
        flat = pd.DataFrame({"alg_rel": algr.values.ravel(), "us_rel": usr.values.ravel(),
                             "ai_err": aierr.values.ravel(),
                             "e_prob": (ep.loc[idx, A] - ep.loc[idx, A].mean()).values.ravel(),
                             "e_err": (ee.loc[idx, A] - ee.loc[idx, A].mean()).values.ravel()})
        flat["design"] = d
        bins.append(flat)
        # E6 gating: visibility effect for class A
        ev = case_effects(data, d, A, "vis")
        idv = ev.index.intersection(idx)
        b, t, p = freedman_lane(dm(algr.loc[idv]), [dm(usr.loc[idv]), dm(us.loc[idv, A])], dm(ev.loc[idv, A]), rng)
        gate.append({"design": d, "mean_vis_effect_A": float(ev[A].values.mean()),
                     "vis_slope_on_alg_rel_given_truth": b, "t_robust": t, "p_perm": p,
                     "corr_case_effects_vis_vs_prob": float(np.corrcoef(dm(ev.loc[idv, A]).ravel(),
                                                                        dm(ep.loc[idv, A]).ravel())[0, 1])})
    # E6 randomization test on visibility (E1 machinery, outcome swapped)
    dataV = dict(data)
    dataV["Y"] = data["V"]
    clsA = {k: "A" for k in A}
    for d in [1, 2]:
        rv, perV = E1.run(d, dataV, clsA, "prob")
        gate.append({"design": d, "E1_on_visibility_A": rv["all"]})
        perV.to_csv(OUT / f"e6_visibility_effects_D{d}.csv", index=False)
    # E7 hierarchy-free U*
    e7 = []
    reads = data["reads"]
    for d in [1, 2]:
        m = (reads["design"] == d).values
        Yd = data["Y"][m]
        corr = Yd[sil + ai].corr().loc[sil, ai].abs().max(1)
        ustar = [k for k in sil if corr[k] < 0.10]
        cl = {k: ("U" if k in ustar else "X") for k in sil}
        r1, _ = E1.run(d, data, cl, "prob")
        r2, _ = E1.run(d, data, cl, "abserr_us")
        e7.append({"design": d, "n_Ustar": len(ustar), "overlap_with_U": int(sum(cls[k] == "U" for k in ustar)),
                   "classes_in_Ustar": pd.Series([cls[k] for k in ustar]).value_counts().to_dict(),
                   "prob": r1["U"], "abserr_us": r2["U"], "Ustar": ustar})
    # negative control: fake display among no-AI D1 reads
    nc_rng = np.random.default_rng(SEED + 1)
    nc = []
    for r in range(NC_REPS):
        fk = np.random.default_rng(10_000 + r)
        fake = lambda rd, fk=fk: (fk.random(len(rd)) < 0.5).astype(int)
        ep = case_effects(data, 1, A, "prob", fake)
        ee = case_effects(data, 1, A, "abserr_us", fake)
        rr, *_ = e5_tests(ep, ee, A, alg, us, anc, nc_rng, f"NC{r}", nperm=500)
        nc += rr
    nc = pd.DataFrame(nc)
    ncs = nc.groupby("test").p_perm.apply(lambda p: float((p <= 0.05).mean())).reset_index(name="reject_rate_0.05")
    pd.DataFrame(res).to_csv(OUT / "e5_channels.csv", index=False)
    pd.concat(bins).to_csv(OUT / "e5_points.csv", index=False)
    (OUT / "e5_summary.json").write_text(json.dumps({"e5": res, "e5_negative_control": ncs.to_dict("records"),
                                                     "e6_gating": gate, "e7_ustar": e7}, indent=1, default=float))
    print(pd.DataFrame(res).to_string(index=False))
    print(ncs.to_string(index=False))
    print(json.dumps(gate, indent=1, default=float))
    print(json.dumps([{k: v for k, v in x.items() if k != "Ustar"} for x in e7], indent=1, default=float))


if __name__ == "__main__":
    main()
