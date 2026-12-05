"""
CISC 670 Artificial Intelligence, Fall 2026
Nova Southeastern University, College of Computing, AI, and Cybersecurity
Author:     Yuanyuan Liu
Instructor: Prof. Wei Li
Project:    Spillover of AI-panel display onto unscored findings (Collab-CXR)

Builds results/index.html: one self-contained results page, an overview for general readers followed by the
technical results. Figures are embedded and every number is read from the result files
written by the experiment scripts. Open the file in any browser.
"""
import base64
import html
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

R = C.ROOT / "results"
F = C.ROOT / "figures"

FIGS = [
    ("fig1_silent_effects_D1_vs_D2.png",
     "Figure 1. Display effect of the AI panel on each of the 89 AI-silent findings, Design 1 (x) against Design 2 (y). "
     "The two reader groups read the same cases; points near the dotted diagonal mean the two groups agree."),
    ("fig2_fig3_value_and_error.png",
     "Figures 2 and 3. Left: for silent findings below an AI-scored parent, the display effect by the AI probability "
     "shown for the parent. Right: the display effect on the silent finding's absolute error by the AI's error on the "
     "parent. Binned means with naive 95% bars (not case-clustered); formal tests are in Table 6."),
    ("fig4_truth_robustness.png",
     "Figure 4. The two class-A coefficients under five truth standards (95% intervals from case-clustered standard errors)."),
    ("fig5_policy_reevaluation.png",
     "Figure 5. Gain of the published per-finding display rule over always showing AI, without (grey) and with "
     "(green) the plug-in spillover adjustment; case-bootstrap 95% intervals."),
    ("fig6_moderators.png",
     "Figure 6. Change in spillover by clinical history (randomized per read), accuracy incentive (randomized between "
     "readers, Design 1 only) and early vs late rounds; reader-cluster bootstrap 95% intervals."),
]


def load(name):
    return json.loads((R / name).read_text())


def fmt_p(p):
    return "&lt; 0.001" if p < 0.001 else f"{p:.3f}"


def md_tables_to_html(md):
    """Minimal converter for results/results_tables.md (headings, pipe tables, bullet lines, paragraphs)."""
    out, rows = [], []

    def flush():
        if rows:
            head, body = rows[0], rows[2:]
            out.append("<div class='tbl'><table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) +
                       "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) +
                       "</tbody></table></div>")
            rows.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            rows.append([html.escape(c.strip()) for c in line.strip("|").split("|")])
            continue
        flush()
        if line.startswith("## "):
            out.append(f"<h3>{html.escape(line[3:])}</h3>")
        elif line.startswith("# "):
            continue
        elif line.startswith("- "):
            out.append(f"<p class='li'>{html.escape(line[2:])}</p>")
        elif line.strip():
            out.append(f"<p class='note'>{html.escape(line)}</p>")
    flush()
    return "\n".join(out)


def numbers():
    e1 = {(r["design"], r["outcome"]): r for r in load("e1_summary.json")}
    e5 = {(t["run"], t["test"]): t for t in load("e5_summary.json")["e5"]}
    e89 = load("e8_e9_summary.json")
    e1b = {(r["design"], r["outcome"]): r for r in load("e1_block_permutation.json")}
    return {"e1": e1, "e1b": e1b, "e5": e5, "e8": e89["e8"], "e9": e89["e9"], "e10": load("e10_tschandl.json"),
            "m": load("e11_e13_summary.json")}


def overview(n):
    d1, d2 = n["e1"][(1, "prob")], n["e1"][(2, "prob")]
    va1 = n["e5"][("D1", "E5a_value_given_truth")]["coef"]
    va2 = n["e5"][("D2", "E5a_value_given_truth")]["coef"]
    er1 = n["e5"][("D1", "E5b_error_propagation")]["coef"]
    er2 = n["e5"][("D2", "E5b_error_propagation")]["coef"]
    u1 = n["e1"][(1, "prob")]["U"]["mean_effect"]
    return f"""
<section class="overview">
<h2 id="overview">Overview</h2>
<div class="qa"><h4>What is this?</h4>
<p>In a published experiment (the public data include {d1['n_readers'] + d2['n_readers']} radiologists in two groups), doctors read chest X-rays and rated how likely
each of 104 possible findings was. For some reads, chosen at random, they also saw an AI tool's estimates. The AI gives
estimates for only 15 of the 104 findings and says nothing about the other {d1['n_silent']}. This project re-analyses
the public data from that experiment.</p></div>
<div class="qa"><h4>What question did we ask?</h4>
<p>When doctors see the AI's estimates, do their answers also change for the findings the AI <em>did not</em> rate?</p></div>
<div class="qa"><h4>Why does it matter?</h4>
<p>Some proposed systems decide, finding by finding, whether to show the AI's advice. Their evaluations assume that the
advice on one finding affects only that finding. If the advice also moves other answers, those evaluations rest on an
assumption that does not hold.</p></div>
<div class="qa"><h4>How did we check?</h4>
<p>Because the AI was switched on or off at random, we could compare the same doctors' answers with and without the AI,
looking only at the findings the AI did not rate. We also ran the same tests on deliberately fake on/off labels to
make sure the method does not produce false alarms, and repeated the main tests with five different definitions of
the correct answer.</p></div>
<div class="qa"><h4>What did we find?</h4>
<ul>
<li>Yes, the answers changed, by small amounts. This was seen in both groups of doctors.</li>
<li>The clearest pattern is for findings that sit under an item the AI does score (for example, a specific type of
edema under "edema"). When the AI's number for the parent item was higher, doctors rated the child finding higher.
Going from 0% to 100% on the AI's number moved the child rating by about {100 * va2:.1f}&ndash;{100 * va1:.1f} points on a
0&ndash;100 scale, even after accounting for what expert panels said was actually present.</li>
<li>When the AI's number for the parent item was wrong, the child finding's answers became somewhat less accurate
(about {100 * er2:.1f}&ndash;{100 * er1:.1f} points of extra error per 100 points of AI error).</li>
<li>For findings unrelated to anything the AI scores, answers were on average slightly lower and slightly closer to the
expert panels (about {100 * abs(u1):.1f} points).</li>
</ul></div>
<div class="qa"><h4>What does it mean, and what does it not mean?</h4>
<p>It means that showing an AI's advice on some findings can shift answers on other findings, and can carry the
AI's mistakes over to them. It does <em>not</em> show that this changes the overall performance of the published
display rule we examined: in our check, that net effect was very small. The results come from one dataset, a second
dataset we tried was not informative enough to confirm or rule them out, and the analysis was not planned before the
data were collected. They should be read as a careful first observation that needs confirmation in a new study.</p></div>
</section>"""


def technical_cards(n):
    e5, e8, e9, m = n["e5"], n["e8"], n["e9"], n["m"]
    d1, d2 = n["e1"][(1, "prob")], n["e1"][(2, "prob")]
    b1, b2 = n["e1b"][(1, "prob")], n["e1b"][(2, "prob")]
    s8 = sum(t["p_perm"] < 0.05 and t["coef"] > 0 for t in e8)
    spill = [t["spill_adj"] for t in e9]
    return [
        ("Display effect on AI-silent findings",
         f"Sharp null of no effect on all {d1['n_silent']} AI-silent findings rejected by within-stratum randomization "
         f"tests: omnibus p {fmt_p(d1['all']['p_omnibus'])} (Design 1, {d1['n_readers']} readers) and "
         f"p {fmt_p(d2['all']['p_omnibus'])} (Design 2, {d2['n_readers']} readers). Because conditions were assigned "
         f"in blocks of consecutive reads, the test was repeated shuffling whole blocks: omnibus p "
         f"{fmt_p(b1['all']['p_omnibus'])} (D1) and {fmt_p(b2['all']['p_omnibus'])} (D2), with smaller chi2 values "
         f"({b1['all']['omnibus_chi2']:.1f} and {b2['all']['omnibus_chi2']:.1f}; Table 12)."),
        ("Association with the AI value on the related finding",
         f"For class-A findings, the effect increases with the AI probability for the parent, conditional on panel "
         f"truth of both findings: +{e5[('D1', 'E5a_value_given_truth')]['coef']:.3f} (D1), "
         f"+{e5[('D2', 'E5a_value_given_truth')]['coef']:.3f} (D2); Freedman&ndash;Lane permutation p "
         f"{fmt_p(e5[('D1', 'E5a_value_given_truth')]['p_perm'])}. This is effect modification, not a causal effect of the AI value."),
        ("Error propagation",
         f"Effect on the silent finding's absolute error increases with the AI's absolute error on the parent: "
         f"+{e5[('D1', 'E5b_error_propagation')]['coef']:.3f} (D1), +{e5[('D2', 'E5b_error_propagation')]['coef']:.3f} (D2), "
         f"p {fmt_p(e5[('D1', 'E5b_error_propagation')]['p_perm'])}. Fake-display negative control rejection rates 0.02&ndash;0.04."),
        ("Sensitivity to the truth standard",
         f"{s8} of {len(e8)} re-estimates remain positive with p &lt; 0.05 under the Vietnam panel, all-reader mean, US "
         f"binary label and both panels jointly. All truth proxies are reader panels, not pathology-confirmed labels."),
        ("Mechanism and moderators",
         f"AI display increases reading time by {100 * m['D1']['E11_mechanism']['log_active_time']['effect']:.1f}% (D1) and "
         f"{100 * m['D2']['E11_mechanism']['log_active_time']['effect']:.1f}% (D2). A randomized accuracy incentive did not "
         f"change the spillover (p {fmt_p(m['D1']['E12b_incentive_1000_vs_1']['A_grad']['p_boot'])}); no change across rounds. "
         f"Clinical history: larger class-A gradient in D2 only (p {fmt_p(m['D2']['E12a_history']['A_grad']['p_boot'])}), exploratory."),
        ("Published per-finding rule",
         f"A case-specific plug-in spillover changes the rule's per-row loss by {min(spill):+.6f} to {max(spill):+.6f}; "
         f"the verdict against always-AI is unchanged and depends on the reference standard (CheXbert vs expert panels)."),
    ]


def contributions(n):
    m = n["m"]
    t1 = 100 * m["D1"]["E11_mechanism"]["log_active_time"]["effect"]
    t2 = 100 * m["D2"]["E11_mechanism"]["log_active_time"]["effect"]
    items = [
        ("AI advice affects more than what it talks about.",
         "The AI gave its estimates for 15 possible findings. Doctors who saw those estimates also changed their "
         "answers on the other 89 findings, which the AI said nothing about. The same thing happened in both groups of "
         "doctors in the study. As far as we could find, this had not been measured before."),
        ("Doctors' answers moved with the AI's numbers.",
         "When the AI gave a high score to a broad finding such as edema, doctors also rated the more specific findings "
         "under it, such as particular types of edema, as more likely. This was still true after we took into account "
         "what expert radiologists said was really in each image. So the AI's number very likely played a part, not "
         "just what was on the X-ray. The one thing we cannot completely rule out is that something else about those "
         "images also played a role, because the study did not set the AI's numbers at random."),
        ("AI mistakes can carry over to findings the AI never rated.",
         "When the AI's score for a broad finding was wrong, doctors became less accurate on the specific findings "
         "under it. In other words, the AI's mistake seems to have carried over to findings it never commented on, "
         "and checking only the AI's own answers would not catch this."),
        ("Part of the reason is the screen layout, and it is not carelessness.",
         "In this software, the specific findings appear only after a doctor marks the broad one. A high AI score "
         "makes doctors open that section, so they see and mark more of the items under it. Doctors were not rushing: "
         f"they spent about {t1:.0f} to {t2:.0f}% more time per case with the AI, a randomly assigned reward for accuracy did not "
         "reduce the effect, and it did not fade during the session."),
        ("A simple check that other studies can reuse.",
         "Findings the AI does not rate work as a built-in comparison group. Any study that randomly shows or hides an "
         "AI tool's whole set of suggestions can use them to test for this effect with data it already has. The code "
         "for the check is included."),
        ("A lesson for how AI display rules are tested.",
         "Some proposed systems decide finding by finding whether to show the AI's advice, and they are usually tested "
         "as if the findings did not affect each other. This study shows that the assumption can fail. For the one "
         "published rule we re-checked, the overall effect was small, so that rule's main conclusion still stands; "
         "the point is that the assumption should be tested rather than taken for granted."),
        ("Results anyone can check.",
         "Everything is rebuilt from public data with one command. The analysis plan for each step was written down "
         "before running it, and every test was also run on fake data to make sure it does not raise false alarms."),
    ]
    note = ("What this work does not claim: it comes from one experiment, an attempt to confirm it on a second dataset "
            "was inconclusive, it is not a new AI algorithm, and it does not show that patients were harmed. It is a "
            "well-checked first observation that a new study should confirm.")
    return items, note


def limitations(n):
    return [
        "One dataset and one interface. The two reader groups read the same 324 cases, so Design 2 is a second reader "
        "group, not an independent cohort.",
        f"A partial replication on dermatology data (Tschandl et al. 2020) was not significant (p "
        f"{fmt_p(n['e10']['primary']['p_perm'])}). That dataset has no reader ID and single-choice answers, so it is "
        f"weak evidence either way.",
        "Secondary analysis of public data, not pre-registered. The analysis choices for each stage were written down "
        "before running each step, but the hypotheses were formed on these data.",
        "The finding hierarchy (which finding sits under which) was inferred from the data, not taken from an official schema.",
        "Part of the related-finding effect runs through the interface: child rows appear after a parent is reported. "
        "Interface and judgement channels cannot be separated, because visibility is itself affected by the display.",
        "Effect sizes are small on the 0 to 1 probability scale, and the truth controls are reader panels that carry "
        "their own error.",
        "Readers received conditions in blocks of consecutive reads. The main test was repeated by shuffling whole "
        "blocks and still holds (Table 12), but the average reduction in error on silent findings becomes borderline "
        f"(p {fmt_p(n['e1b'][(1, 'abserr_us')]['all']['p_mean_two_sided'])} in D1). The dose-response, visibility and "
        "U* tests still shuffle single reads and should be read as exploratory.",
    ]


CSS = """
:root{--ink:#22272b;--muted:#5d6468;--line:#dfe3e1;--green:#1F5C4A;--green-soft:#eef4f1;--accent:#D9774F}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:var(--ink);font:16px/1.65 Cambria,Georgia,"Times New Roman",serif}
.w{max-width:960px;margin:auto;padding:0 28px}
header{border-bottom:3px solid var(--green);padding:38px 0 22px;text-align:center}
header h1{margin:0 0 6px;font-size:30px;line-height:1.25;color:var(--green);font-weight:bold}
header p.sub{font-size:17px;color:var(--ink);font-style:italic;margin:0 0 14px}
header p{margin:2px 0;color:var(--muted);font-size:14.5px}
nav{border-bottom:1px solid var(--line);position:sticky;top:0;background:#fff;z-index:2}
nav .w{display:flex;justify-content:center;gap:22px;flex-wrap:wrap;padding-top:9px;padding-bottom:9px;font-size:14.5px}
nav a{color:var(--green);text-decoration:none}nav a:hover{text-decoration:underline}
h2{font-size:21px;color:var(--green);margin:42px 0 14px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:16px;margin:26px 0 8px}
.overview{background:var(--green-soft);border-left:4px solid var(--green);padding:4px 26px 18px;margin-top:30px}
.overview h2{border:none;margin-top:22px}
.qa h4{margin:16px 0 4px;font-size:16px;color:var(--green)}.qa p,.qa ul{margin:0 0 6px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
.card{border:1px solid var(--line);border-top:3px solid var(--green);padding:12px 16px}
.card b{display:block;margin-bottom:4px}.card span{font-size:14.5px;color:var(--muted)}
figure{margin:0 0 22px;border:1px solid var(--line);padding:14px}
figure img{max-width:100%;max-height:540px;width:auto;height:auto;display:block;margin:auto}figcaption{font-size:14px;color:var(--muted);margin-top:8px}
.tbl{overflow-x:auto;margin:6px 0 12px}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums lining-nums}
th{border-top:1.5px solid var(--ink);border-bottom:1px solid var(--ink);text-align:left;padding:5px 10px;white-space:nowrap}
td{border-bottom:1px solid var(--line);padding:5px 10px;white-space:nowrap}
tbody tr:last-child td{border-bottom:1.5px solid var(--ink)}
p.li,p.note{font-size:14px;margin:4px 0;color:var(--muted)}
ul{margin:6px 0 0 20px;padding:0}li{margin:5px 0}
ol.contrib{margin:6px 0 0 22px;padding:0}ol.contrib li{margin:9px 0}ol.contrib b{color:var(--green)}
p.caveat{margin:14px 0 0;padding:10px 14px;border-left:3px solid var(--accent);color:var(--muted);font-size:15px}
footer{color:var(--muted);font-size:13px;border-top:1px solid var(--line);margin-top:40px;padding:18px 0 30px}
"""


def build():
    n = numbers()
    figs = []
    for name, cap in FIGS:
        p = F / name
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            figs.append(f"<figure><img alt='{html.escape(cap[:60])}' src='data:image/png;base64,{b64}'>"
                        f"<figcaption>{html.escape(cap)}</figcaption></figure>")
    tables = md_tables_to_html((R / "results_tables.md").read_text(encoding="utf-8"))
    cards = "".join(f"<div class='card'><b>{t}</b><span>{d}</span></div>" for t, d in technical_cards(n))
    li = lambda xs: "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in xs) + "</ul>"
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When AI Advice Spills Over - CISC 670</title><style>{CSS}</style></head><body>
<header><div class="w"><h1>When AI Advice Spills Over</h1>
<p class="sub">How seeing an AI's suggestions shifts radiologists' judgments on findings the AI never assessed</p>
<p>CISC 670 Artificial Intelligence, Fall 2026 &middot; Nova Southeastern University, College of Computing, AI, and Cybersecurity</p>
<p>Yuanyuan Liu &middot; Instructor: Prof. Wei Li</p></div></header>
<nav><div class="w"><a href="#overview">Overview</a><a href="#results">Main results</a>
<a href="#contrib">Contribution</a><a href="#limits">Limitations</a><a href="#figures">Figures</a>
<a href="#tables">Tables</a><a href="#data">Data</a></div></nav>
<main class="w">
{overview(n)}
<h2 id="results">Main results</h2><div class="cards">{cards}</div>
<h2 id="contrib">Contribution</h2>
<ol class="contrib">{''.join(f"<li><b>{html.escape(t)}</b> {html.escape(d)}</li>" for t, d in contributions(n)[0])}</ol>
<p class="caveat">{html.escape(contributions(n)[1])}</p>
<h2 id="limits">Limitations</h2>{li(limitations(n))}
<h2 id="figures">Figures</h2>{''.join(figs)}
<h2 id="tables">Result tables</h2>{tables}
<h2 id="data">Data and reproduction</h2><ul>
<li>Collab-CXR public reader-study data (Agarwal, Moehring, Rajpurkar, Salz; OSF, DOI 10.17605/OSF.IO/Z7APQ, CC BY 4.0).</li>
<li>Tschandl et al. 2020, Nature Medicine, human-computer collaboration data (Harvard Dataverse, doi:10.7910/DVN/DBW86T, CC BY-NC 4.0).</li>
<li>Reproduce everything with <code>python src/run_all.py</code> (see README.md).</li>
</ul></main>
<footer><div class="w">Generated {date.today().isoformat()} from the result files in results/.</div></footer></body></html>"""
    out = R / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    build()
    print("results page written")
