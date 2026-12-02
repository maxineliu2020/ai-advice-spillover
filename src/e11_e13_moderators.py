"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

Stage 6 (analysis choices fixed before running).

E11 mechanism: does AI display change reading effort (time, clicks), and does that track the spillover?
E12 randomized moderators: clinical history (per read), accuracy incentive (between readers, D1).
E13 learning: early vs late rounds.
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
SEED = 8181
NPERM = 2000
NBOOT = 2000
NC_REPS = 200


def read_vars():
    cols = ["design", "experiment_id", "patient_id", "treatment", "active_time", "num_clicks", "incentive_round"]
    d = pd.read_csv(C.DATA, sep="\t", usecols=cols + ["group_ground_truth"], low_memory=False)
    d = d[(~d["group_ground_truth"]) & (d["treatment"] != "warmup") & d["design"].isin([1, 2])]
    return d.groupby(["design", "experiment_id", "patient_id", "treatment"])[cols[4:]].first().reset_index()


def setup(data, design, sil, cls, alg, anc):
    reads = data["reads"]
    m = (reads["design"] == design).values
    rd = reads[m].reset_index(drop=True)
    R = pd.DataFrame(E1.residualize(data["Y"][m].reset_index(drop=True)[sil], rd), columns=sil)
    Vv = data["V"][m].reset_index(drop=True)
    U = [k for k in sil if cls[k] == "U"]
    A = [k for k in sil if cls[k] == "A"]
    algr = pd.DataFrame({k: alg[anc[k]].max(1) for k in A})
    X = algr.loc[rd["patient_id"]].reset_index(drop=True)
    X = X - X.mean()
    return rd, R, Vv, U, A, X


def stats(rd, R, U, A, X, mask=None):
    m = np.ones(len(rd), bool) if mask is None else mask
    a = rd["with_ai"].values.astype(bool)
    ueff = R.loc[m & a, U].values.mean() - R.loc[m & ~a, U].values.mean()
    z = R[A].values * X.values
    vx = (X.values[m] ** 2).mean()
    agrad = (z[m & a].mean() - z[m & ~a].mean()) / vx
    return ueff, agrad


def boot_diff(rd, R, U, A, X, m1, m0, rng):
    """Reader-cluster bootstrap of the moderator contrast (level1 - level0) for U_eff and A_grad."""
    e = rd["experiment_id"].values
    readers = np.unique(e)
    idx = {r: np.where(e == r)[0] for r in readers}
    obs = np.subtract(stats(rd, R, U, A, X, m1), stats(rd, R, U, A, X, m0))
    B = []
    for _ in range(NBOOT):
        s = np.concatenate([idx[r] for r in rng.choice(readers, len(readers))])
        rdb, Rb, Xb = rd.iloc[s].reset_index(drop=True), R.iloc[s].reset_index(drop=True), X.iloc[s].reset_index(drop=True)
        B.append(np.subtract(stats(rdb, Rb, U, A, Xb, m1[s]), stats(rdb, Rb, U, A, Xb, m0[s])))
    B = np.array(B)
    out = {}
    for j, n in enumerate(["U_eff", "A_grad"]):
        out[n] = {"level1": float(stats(rd, R, U, A, X, m1)[j]), "level0": float(stats(rd, R, U, A, X, m0)[j]),
                  "diff": float(obs[j]), "ci95": [float(np.quantile(B[:, j], .025)), float(np.quantile(B[:, j], .975))],
                  "p_boot": float(min(1, 2 * min((B[:, j] <= 0).mean(), (B[:, j] >= 0).mean())))}
    return out


def e11(data, design, rd, R, Vv, U, A, rv, rng):
    rd2 = rd.merge(rv, on=["design", "experiment_id", "patient_id", "treatment"], how="left")
    out = {}
    g = pd.factorize(E1.strata(rd, design))[0]
    a = rd["with_ai"].values.astype(int)
    for v, f in [("log_active_time", lambda x: np.log(x)), ("num_clicks", lambda x: x)]:
        col = "active_time" if v.startswith("log") else "num_clicks"
        y = pd.DataFrame({v: f(rd2[col].values.astype(float))})
        y = y.fillna(y.mean())
        Rv = E1.residualize(y, rd)[:, 0]
        obs = Rv[a == 1].mean() - Rv[a == 0].mean()
        P = np.array([(lambda p: Rv[p == 1].mean() - Rv[p == 0].mean())(E1.permute_within(a, g, rng)) for _ in range(NPERM)])
        out[v] = {"effect": float(obs), "p_perm": float((1 + (np.abs(P) >= abs(obs)).sum()) / (NPERM + 1)),
                  "mean_raw": float(rd2[col].mean())}
    # case-level association of clicks effect with spillover
    clk = pd.Series(E1.residualize(pd.DataFrame({"c": rd2["num_clicks"].astype(float).fillna(rd2["num_clicks"].mean())}), rd)[:, 0])
    VA = pd.DataFrame(E1.residualize(Vv[A], rd), columns=A).mean(1)
    RU = R[U].mean(1)

    def case_r(av):
        pid = rd["patient_id"].values
        df = pd.DataFrame({"pid": pid, "a": av, "clk": clk, "va": VA, "ru": RU})
        e = df[df.a == 1].groupby("pid")[["clk", "va", "ru"]].mean() - df[df.a == 0].groupby("pid")[["clk", "va", "ru"]].mean()
        e = e.dropna()
        return np.corrcoef(e.clk, e.va)[0, 1], np.corrcoef(e.clk, e.ru)[0, 1]

    r_va, r_ru = case_r(a)
    out["corr_case_clicks_effect_vs_A_visibility_effect"] = float(r_va)
    out["corr_case_clicks_effect_vs_U_effect"] = float(r_ru)
    return out, case_r


def main():
    data = C.load()
    parents = C.infer_parents(data)
    ai = C.ai_labels(data["case"])
    cls = E1.classify(data["paths"], ai, parents)
    sil = [k for k in data["paths"] if k in cls]
    anc = {k: [a for a in C.ancestors(k, parents) if a in ai] for k in sil if cls[k] == "A"}
    alg = C.wide_case(data["case"], "alg", data["paths"])
    rv = read_vars()
    rng = np.random.default_rng(SEED)
    res = {}
    for d in [1, 2]:
        rd, R, Vv, U, A, X = setup(data, d, sil, cls, alg, anc)
        r = {}
        r["E11_mechanism"], case_r = e11(data, d, rd, R, Vv, U, A, rv, rng)
        if d == 1:  # negative control for the case-level correlations: fake display among no-AI reads
            nc = []
            noai = ~rd["with_ai"].values.astype(bool)
            for i in range(NC_REPS):
                fa = np.full(len(rd), -1)
                fa[noai] = (rng.random(noai.sum()) < .5).astype(int)
                nc.append(case_r(fa))
            nc = np.array(nc)
            r["E11_mechanism"]["NC_95range_r_vis"] = [float(np.quantile(nc[:, 0], .025)), float(np.quantile(nc[:, 0], .975))]
            r["E11_mechanism"]["NC_95range_r_U"] = [float(np.quantile(nc[:, 1], .025)), float(np.quantile(nc[:, 1], .975))]
        ch = rd["with_ch"].values.astype(bool)
        r["E12a_history"] = boot_diff(rd, R, U, A, X, ch, ~ch, rng)
        if d == 1:
            inc = rd.merge(rv, on=["design", "experiment_id", "patient_id", "treatment"], how="left")["incentive_round"].values
            r["E12b_incentive_1000_vs_1"] = boot_diff(rd, R, U, A, X, inc == 1000, inc == 1, rng)
        med = rd.groupby("experiment_id")["round"].transform("median").values
        late = rd["round"].values >= med
        r["E13_late_vs_early"] = boot_diff(rd, R, U, A, X, late, ~late, rng)
        res[f"D{d}"] = r
    (OUT / "e11_e13_summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
