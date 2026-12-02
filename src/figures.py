"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

Figures for the report (descriptive; all inference is in the e*_ scripts)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

R = C.ROOT / "results"
F = C.ROOT / "figures"

# House style: white background, dark green primary, soft red-orange for the second group,
# sky blue only as an accent; one serif font throughout.
GREEN, REDORANGE, SKY, GREY = "#1F5C4A", "#D9774F", "#5B9FCB", "#8A8F96"
COL = {"A": GREEN, "D": SKY, "U": REDORANGE}
MARK = {"A": "o", "D": "^", "U": "s"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Cambria", "Georgia", "DejaVu Serif"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444",
    "axes.titleweight": "bold", "legend.frameon": False, "savefig.facecolor": "white",
})


def fig1():
    a = pd.read_csv(R / "e1_silent_effects_D1_prob.csv")
    b = pd.read_csv(R / "e1_silent_effects_D2_prob.csv")
    m = a.merge(b, on=["pathology", "class"], suffixes=("_D1", "_D2"))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for c, g in m.groupby("class"):
        ax.scatter(g.effect_D1, g.effect_D2, s=22, c=COL[c], marker=MARK[c], label=f"class {c} ({len(g)})", alpha=.85)
    lim = np.abs(m[["effect_D1", "effect_D2"]].values).max() * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k:", lw=.8)
    ax.axhline(0, c="grey", lw=.5); ax.axvline(0, c="grey", lw=.5)
    r = np.corrcoef(m.effect_D1, m.effect_D2)[0, 1]
    ax.set_xlabel("Display effect, Design 1"); ax.set_ylabel("Display effect, Design 2")
    ax.set_title(f"Fig 1. Effect of AI panel on AI-silent findings\n(89 findings; D1-D2 correlation r = {r:.2f})", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig1_silent_effects_D1_vs_D2.png", dpi=200)
    return r


def binned(ax, df, x, y, edges, label, color):
    df = df.assign(bin=pd.cut(df[x], edges, include_lowest=True))
    g = df.groupby("bin", observed=True)[y].agg(["mean", "sem", "size"])
    mids = [iv.mid for iv in g.index]
    ax.errorbar(mids, g["mean"], yerr=1.96 * g["sem"], marker=("o" if color == GREEN else "s"), capsize=3, label=label, color=color)


def fig23():
    p = pd.read_csv(R / "e5_points.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for d, c in [(1, GREEN), (2, REDORANGE)]:
        q = p[p.design == d]
        binned(ax[0], q, "alg_rel", "e_prob", [0, .1, .3, .5, .7, .9, 1], f"Design {d}", c)
        binned(ax[1], q, "ai_err", "e_err", [0, .1, .2, .4, .6, 1], f"Design {d}", c)
    ax[0].set_xlabel("AI probability shown for the related (parent) finding")
    ax[0].set_ylabel("Display effect on silent child finding\n(reported prob., finding-demeaned)")
    ax[0].set_title("Fig 2. Spillover follows the AI's value\n(bins descriptive; 95% bars not case-clustered)", fontsize=9)
    ax[1].set_xlabel("AI error on related finding: |AI prob. - expert panel|")
    ax[1].set_ylabel("Display effect on silent finding's\nabsolute error (finding-demeaned)")
    ax[1].set_title("Fig 3. AI errors propagate to unscored findings", fontsize=9)
    for a in ax:
        a.axhline(0, c="grey", lw=.5); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig2_fig3_value_and_error.png", dpi=200)


def fig4():
    """E8: E5a / E5b coefficients under five truth proxies (95% CI from case-clustered SE)."""
    import json
    e5 = json.loads((R / "e5_summary.json").read_text())["e5"]
    e8 = json.loads((R / "e8_e9_summary.json").read_text())["e8"]
    rows = [{"truth": "us", "design": int(t["run"][1]), "test": t["test"], "coef": t["coef"], "t": t["t_robust"]}
            for t in e5 if t["test"] != "E5a_value_no_controls"]
    rows += [{"truth": t["truth"], "design": t["design"], "test": t["test"], "coef": t["coef"], "t": t["t_robust"]} for t in e8]
    df = pd.DataFrame(rows)
    names = {"us": "US panel", "vn": "Vietnam panel", "allmean": "All-reader mean", "us_bin": "US binary", "us+vn": "US + Vietnam"}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for j, (test, title) in enumerate([("E5a_value_given_truth", "AI value effect (given truth)"),
                                       ("E5b_error_propagation", "AI error propagation")]):
        for d, c, off in [(1, GREEN, -.12), (2, REDORANGE, .12)]:
            q = df[(df.test == test) & (df.design == d)].set_index("truth").loc[list(names)]
            y = np.arange(len(q)) + off
            ax[j].errorbar(q.coef, y, xerr=1.96 * q.coef / q.t, fmt=("o" if c in (GREEN, GREY) else "s"), c=c, capsize=3, label=f"Design {d}")
        ax[j].axvline(0, c="grey", lw=.5)
        ax[j].set_title(title, fontsize=9); ax[j].set_xlabel("Coefficient (95% CI)")
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names.values())
    ax[0].legend(fontsize=8); fig.suptitle("Fig 4. Robustness to the truth standard", fontsize=10)
    fig.tight_layout(); fig.savefig(F / "fig4_truth_robustness.png", dpi=200)


def fig5():
    """E9: gain of the published rule over always-AI, before and after the spillover adjustment."""
    import json
    e9 = pd.DataFrame(json.loads((R / "e8_e9_summary.json").read_text())["e9"])
    e9 = e9[e9.spill_from == "all_silent"]
    lab = {"chex": "CheXbert", "us_bin": "US binary", "us": "US panel"}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    k = 0
    ticks = []
    for d in [1, 2]:
        for ref in ["chex", "us_bin", "us"]:
            r = e9[(e9.design == d) & (e9.reference == ref)].iloc[0]
            for v, c, off in [("gain_vs_always", GREY, -.12), ("gain_adj", GREEN, .12)]:
                lo, hi = r[v + "_ci"]
                ax.errorbar(r[v], k + off, xerr=[[r[v] - lo], [hi - r[v]]], fmt=("o" if c in (GREEN, GREY) else "s"), c=c, capsize=3,
                            label=({"gain_vs_always": "Spliced (no spillover)", "gain_adj": "Spillover-adjusted"}[v] if k == 0 else None))
            ticks.append(f"D{d} {lab[ref]}")
            k += 1
    ax.axvline(0, c="grey", lw=.5)
    ax.set_yticks(range(k)); ax.set_yticklabels(ticks)
    ax.set_xlabel("Gain of per-finding rule over always-AI (loss units, 95% CI)")
    ax.set_title("Fig 5. Published rule: verdict depends on reference, not spillover", fontsize=9)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(F / "fig5_policy_reevaluation.png", dpi=200)


def fig6():
    """E12-E13: moderator contrasts with reader-cluster bootstrap CIs."""
    import json
    m = json.loads((R / "e11_e13_summary.json").read_text())
    lab = {"E12a_history": "Clinical history (with - without)", "E12b_incentive_1000_vs_1": "Accuracy incentive (high - low)",
           "E13_late_vs_early": "Learning (late - early rounds)"}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for j, (st, title) in enumerate([("U_eff", "Unrelated findings (U): mean effect"),
                                     ("A_grad", "Related findings (A): AI-value gradient")]):
        for d, c, off in [("D1", GREEN, -.12), ("D2", REDORANGE, .12)]:
            for i, key in enumerate(lab):
                if key in m[d]:
                    y = m[d][key][st]
                    ax[j].errorbar(y["diff"], i + off, xerr=[[y["diff"] - y["ci95"][0]], [y["ci95"][1] - y["diff"]]],
                                   fmt=("o" if c in (GREEN, GREY) else "s"), c=c, capsize=3, label=(f"Design {d[1]}" if i == 0 else None))
        ax[j].axvline(0, c="grey", lw=.5); ax[j].set_title(title, fontsize=9)
        ax[j].set_xlabel("Difference in spillover (95% CI)")
    ax[0].set_yticks(range(len(lab))); ax[0].set_yticklabels(lab.values(), fontsize=8)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", fontsize=8)
    fig.suptitle("Fig 6. Does anything change the spillover?", fontsize=10)
    fig.tight_layout(); fig.savefig(F / "fig6_moderators.png", dpi=200)


def all_figures():
    F.mkdir(exist_ok=True)
    r = fig1()
    fig23(); fig4(); fig5(); fig6()
    return r


if __name__ == "__main__":
    print("fig1 r =", all_figures())
    print("figures written")
