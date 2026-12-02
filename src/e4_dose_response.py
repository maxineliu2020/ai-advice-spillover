"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

E4 (exploratory): does the spillover onto AI-silent findings grow with what the AI panel 'says'?

Display is randomized per read; the dose is a property of the case's AI output, so we estimate
effect MODIFICATION by dose (no causal claim about the dose itself). Analysis choices fixed
before running:
  unit       case c; e_ck = mean residualized report in AI reads - in no-AI reads (finding k, design)
  doses      primary  n_pos = number of the 15 AI labels with alg_pred > 0.5
             secondary max_alg = max AI probability on the panel
             group    for class-A findings: max alg_pred among the finding's AI ancestors (related)
                      vs max alg_pred among AI labels not ancestral to it (unrelated)
  outcomes   P1 signed mean of e_ck over class-U findings; P2 mean over all silent k of (e_ck^2 - sampling variance);
             G  finding-demeaned signed e_ck for class-A findings
  statistic  OLS slope on dose, studentized by a case-clustered robust SE; p from 2000
             permutations of the dose across cases (one case permutation shared across findings)
  neg. ctrl  fake display labels among no-AI reads (Design 1), same tests, 50 reps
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
SEED = 4242
NPERM = 2000


def slope(x, y):
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def robust_t(X, Y):
    """Slope of Y on X (cases x m matrices, pooled) and case-clustered robust t-statistic."""
    X = X - X.mean()
    Y = Y - Y.mean()
    sxx = (X * X).sum()
    b = (X * Y).sum() / sxx
    score = (X * (Y - b * X)).sum(1)  # one score per case (cluster)
    return b, b / (np.sqrt((score ** 2).sum()) / sxx)


def stud_perm(X, Y, rng, nperm=NPERM):
    """Studentized permutation test: permute case rows of the dose matrix, compare |t|."""
    X, Y = np.atleast_2d(X.T).T.astype(float), np.atleast_2d(Y.T).T.astype(float)
    b, t = robust_t(X, Y)
    T = np.array([robust_t(X[rng.permutation(len(X))], Y)[1] for _ in range(nperm)])
    return float(b), float(t), float((1 + (np.abs(T) >= abs(t)).sum()) / (nperm + 1))


def perm_p(x, y, rng, nperm=NPERM, groups=None):
    obs = slope(x, y)
    P = np.empty(nperm)
    for b in range(nperm):
        if groups is None:
            xp = rng.permutation(x)
        else:  # permute within groups
            xp = x.copy()
            for g in np.unique(groups):
                i = np.where(groups == g)[0]
                xp[i] = x[rng.permutation(i)]
        P[b] = slope(xp, y)
    return obs, float((1 + (np.abs(P) >= abs(obs)).sum()) / (nperm + 1))


def case_effects(data, design, sil, fake=None):
    reads = data["reads"]
    m = (reads["design"] == design).values
    if fake is not None:
        m = m & (~reads["with_ai"]).values
    rd = reads[m].reset_index(drop=True)
    R = pd.DataFrame(E1.residualize(data["Y"][m].reset_index(drop=True)[sil], rd), columns=sil)
    a = rd["with_ai"].values if fake is None else fake(rd)
    R["pid"] = rd["patient_id"].values
    g1, g0 = R[a == 1].groupby("pid")[sil], R[a == 0].groupby("pid")[sil]
    e = g1.mean() - g0.mean()
    v = g1.var() / g1.count() + g0.var() / g0.count()  # sampling variance of e_ck
    ok = e.notna().all(1) & v.notna().all(1)
    return e[ok], v[ok]


def doses(data, ai, parents):
    alg = C.wide_case(data["case"], "alg", data["paths"])[ai]
    return pd.DataFrame({"n_pos": (alg > 0.5).sum(1), "max_alg": alg.max(1)}), alg


def analyse(e, v, dz, alg, cls, ai, parents, rng, label):
    U = [k for k in e.columns if cls[k] == "U"]
    A = [k for k in e.columns if cls[k] == "A"]
    dz = dz.loc[e.index]
    out = []
    y1 = e[U].mean(1).values
    y2 = (e ** 2 - v).mean(1).values  # noise-corrected magnitude
    for dname in ["n_pos", "max_alg"]:
        x = dz[dname].values.astype(float)
        for oname, y in [("P1_signed_U", y1), ("P2_magnitude_all", y2)]:
            s, t, p = stud_perm(x, y, rng)
            out.append({"run": label, "dose": dname, "outcome": oname, "slope": s, "t_robust": t, "p_perm": p,
                        "n_cases": len(x)})
    # group dose for class-A findings: related (AI ancestors) vs unrelated AI labels.
    # Case x finding matrices; null permutes CASES once (shared across findings) to keep
    # within-case dependence between findings.
    Y = e[A] - e[A].mean()
    rel = pd.DataFrame({k: alg.loc[e.index, [a for a in C.ancestors(k, parents) if a in ai]].max(1) for k in A})
    unrel = pd.DataFrame({k: alg.loc[e.index, [a for a in ai if a not in C.ancestors(k, parents)]].max(1) for k in A})
    G = {"rel": rel, "unrel": unrel}
    yv = Y.values.ravel()
    for dname, X in G.items():
        s_, t_, p_ = stud_perm(X.values, Y.values, rng)
        out.append({"run": label, "dose": f"group_{dname}", "outcome": "G_signed_A", "slope": s_,
                    "t_robust": t_, "p_perm": p_, "n_cases": int(e.shape[0])})
    return out, G


def main():
    data = C.load()
    parents = C.infer_parents(data)
    ai = C.ai_labels(data["case"])
    cls = E1.classify(data["paths"], ai, parents)
    sil = [k for k in data["paths"] if k in cls]
    dz, alg = doses(data, ai, parents)
    rng = np.random.default_rng(SEED)
    res = []
    for d in [1, 2]:
        e, v = case_effects(data, d, sil)
        r, G = analyse(e, v, dz, alg, cls, ai, parents, rng, f"D{d}")
        res += r
        # descriptive: U-class signed effect and magnitude by n_pos tercile-like bins
        b = pd.cut(dz.loc[e.index, "n_pos"], [-1, 1, 3, 15], labels=["0-1", "2-3", "4+"])
        U = [k for k in sil if cls[k] == "U"]
        desc = pd.DataFrame({"bin": b, "U_signed": e[U].mean(1), "mag_all": (e ** 2 - v).mean(1)})
        desc.groupby("bin", observed=True).agg(n_cases=("U_signed", "size"), U_signed=("U_signed", "mean"),
                                               mag_all=("mag_all", "mean")).to_csv(OUT / f"e4_bins_D{d}.csv")
    # negative control: fake display among no-AI reads, Design 1
    nc_rng = np.random.default_rng(SEED + 1)
    nc = []
    for r in range(50):
        fake = lambda rd: (nc_rng.random(len(rd)) < 0.5).astype(int)
        e, v = case_effects(data, 1, sil, fake=fake)
        rr, _ = analyse(e, v, dz, alg, cls, ai, parents, nc_rng, f"NC{r}")
        nc += rr
    nc = pd.DataFrame(nc)
    ncs = nc.groupby(["dose", "outcome"]).p_perm.apply(lambda p: float((p <= 0.05).mean())).reset_index(
        name="reject_rate_0.05")
    pd.DataFrame(res).to_csv(OUT / "e4_dose_response.csv", index=False)
    ncs.to_csv(OUT / "e4_negative_control.csv", index=False)
    (OUT / "e4_summary.json").write_text(json.dumps({"tests": res, "negative_control": ncs.to_dict("records")}, indent=1))
    print(pd.DataFrame(res).to_string(index=False))
    print(ncs.to_string(index=False))


if __name__ == "__main__":
    main()
