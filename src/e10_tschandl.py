"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

E10 (Stage 5, analysis choices fixed before running): partial replication on Tschandl et al. 2020 public data.

In the 'Malignancy Probability (AI)' arm the AI scores only benign vs malignant; which diagnosis WITHIN a malignancy
group is AI-silent. Does the AI's contradiction of the reader's group move within-group (silent) diagnosis choices,
beyond what the same (unshown) AI score predicts in the CBIR comparator arm?
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "tschandl"
OUT = ROOT / "results"
SHA = {"interaction.tab": "3d133a9272807888780aec36f8429800e7978cfa64d8fbc4d52de51e21fc26f1",
       "test_groundtruth.tab": "40ec93c1a1264586cd1a3b636b2fbc2c46c7c4c17eb5c05115939c045ffa7896"}
URL = {"interaction.tab": "https://dataverse.harvard.edu/api/access/datafile/3864681?format=original",
       "test_groundtruth.tab": "https://dataverse.harvard.edu/api/access/datafile/6924466?format=original"}
CLS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MAL = {"akiec", "bcc", "mel"}
ARM_T, ARM_C = "Malignancy Probability (AI)", "CBIR (AI)"
SEED, NPERM = 7171, 2000


def ensure():
    import urllib.request
    D.mkdir(parents=True, exist_ok=True)
    for f, h in SHA.items():
        p = D / f
        if not p.exists():
            req = urllib.request.Request(URL[f], headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(req) as r, open(p, "wb") as o:
                o.write(r.read())
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h, f"hash mismatch {f}"


def load():
    ensure()
    d = pd.read_csv(D / "interaction.tab", decimal=",")
    gt = pd.read_csv(D / "test_groundtruth.tab")[["image_id", "dx"]]
    pre = d[[f"user_dx_without_interaction_{c}" for c in CLS]].values.argmax(1)
    post = d[[f"user_dx_with_interaction_{c}" for c in CLS]].values.argmax(1)
    x = pd.DataFrame({"image": d["image_id"], "arm": d["interaction_modality"],
                      "pmal": d["prob_m_mal"].astype(float),
                      "pre": np.array(CLS)[pre], "post": np.array(CLS)[post]}).merge(gt, left_on="image", right_on="image_id")
    x["pre_mal"] = x["pre"].isin(MAL)
    x["post_mal"] = x["post"].isin(MAL)
    x["S"] = ((x["pre"] != x["post"]) & (x["pre_mal"] == x["post_mal"])).astype(float)
    x["Dose"] = np.where(x["pre_mal"], 1 - x["pmal"], x["pmal"])
    x["ai_wrong"] = ((x["pmal"] > 0.5) != x["dx"].isin(MAL)).astype(float)
    x["acc_change"] = (x["post"] == x["dx"]).astype(float) - (x["pre"] == x["dx"]).astype(float)
    return x[x["arm"].isin([ARM_T, ARM_C])].reset_index(drop=True)


def diff_slope(x, y, t, g):
    """Interaction coef of y ~ x + t + x:t (t = treatment arm), image-clustered robust t."""
    X = np.column_stack([np.ones_like(x), x, t, x * t])
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    S = pd.DataFrame(X * u[:, None]).groupby(g).sum().values
    V = XtX @ S.T @ S @ XtX
    return b, b[3] / np.sqrt(V[3, 3])


def perm_within(t, g, rng):
    key = rng.random(len(t))
    order = np.lexsort((key, g))
    base = np.lexsort((np.arange(len(t)), g))
    out = np.empty_like(t)
    out[base] = t[order]
    return out


def test(x, ycol, xcol, rng, subset=None):
    z = x if subset is None else x[subset].reset_index(drop=True)
    t = (z["arm"] == ARM_T).values.astype(float)
    g = pd.factorize(z["image"])[0]
    xv, yv = z[xcol].values.astype(float), z[ycol].values.astype(float)
    b, tt = diff_slope(xv, yv, t, g)
    T = np.array([diff_slope(xv, yv, perm_within(t, g, rng), g)[1] for _ in range(NPERM)])
    return {"outcome": ycol, "modifier": xcol, "n": int(len(z)), "n_images": int(len(np.unique(g))),
            "slope_comparator": float(b[1]), "slope_malignancy_arm": float(b[1] + b[3]),
            "diff_in_slopes": float(b[3]), "t_robust": float(tt),
            "p_perm": float((1 + (np.abs(T) >= abs(tt)).sum()) / (NPERM + 1))}


def main():
    x = load()
    rng = np.random.default_rng(SEED)
    res = {"n_by_arm": x["arm"].value_counts().to_dict(),
           "images_in_both_arms": int((x.groupby("image")["arm"].nunique() == 2).sum()),
           "silent_switch_rate_by_arm": x.groupby("arm")["S"].mean().to_dict()}
    res["primary"] = test(x, "S", "Dose", rng)
    same = (x["pre_mal"] == x["post_mal"]).values
    res["secondary_error"] = test(x, "acc_change", "ai_wrong", rng, subset=same)
    (OUT / "e10_tschandl.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
