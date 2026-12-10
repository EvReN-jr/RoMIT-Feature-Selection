"""Tables of the rewritten paper that compare RoMIT with CASPER-t and the recent selectors.

Usage: python make_paper_tables.py RESULTS_DIR OUT_DIR

* tab_casper_synth.tex  RoMIT against CASPER-t on the second synthetic test set: the score
                        (ranking AUC, F1 of the top-K at RoMIT's size) and the rule (FSR, FDP,
                        F1 of the returned subsets), overall and by family.
* tab_real_ld.tex,      every subset-producing selector on the real datasets with at most 100
  tab_real_hd.tex       features / with more than 180 features, all run in one pipeline
                        (same folds, preprocessing, subsample and classifiers).
* tab_real_tests.tex    RoMIT against each selector over the datasets: median difference,
                        wins/losses, exact Wilcoxon p and the Bayesian signed-rank test with a
                        region of practical equivalence of one accuracy point.
If RoMIT has not been run in the pipeline yet, its column falls back to Table realN1 and the
caption says so.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

PRETTY = {"cyron": "Cryotherapy", "diabet": "Diabetes", "kanser": "Breast Cancer", "parkinson": "Parkinson's",
          "sonar": "Sonar", "banknote": "Banknote", "phoneme": "Phoneme", "htru2": "HTRU2", "magic": "MAGIC",
          "ozone": "Ozone", "hillvalley": "Hill-Valley", "mfeat": "MFeat", "usps": "USPS", "madeline": "Madeline",
          "philippine": "Philippine", "madelon": "Madelon"}
LD = ["cyron", "diabet", "kanser", "parkinson", "sonar", "banknote", "phoneme", "htru2", "magic", "ozone",
      "hillvalley"]
HD = ["mfeat", "usps", "madeline", "philippine", "madelon"]
PAPER = {"cyron": (4.1, 87.6), "diabet": (3.8, 77.4), "kanser": (13.7, 95.9), "parkinson": (9.0, 86.0),
         "sonar": (8.3, 72.6), "banknote": (4.0, 96.8), "phoneme": (5.0, 81.6), "htru2": (5.9, 96.9),
         "magic": (9.6, 82.1), "ozone": (2.6, 84.0), "hillvalley": (0.1, 49.6), "mfeat": (67.5, 97.2),
         "usps": (84.6, 94.3), "madeline": (10.1, 75.5), "philippine": (41.9, 73.7), "madelon": (8.2, 74.8)}
ORDER = ["RoMIT", "CASPER-t", "Powershap", "GrootCV", "Leshy", "Boruta", "MVR knockoff"]
SHOW = {"RoMIT": r"\Meth{}", "CASPER-t": r"\textsc{CASPER-t}", "MVR knockoff": "MVR knockoff"}


def write(name, s):
    open(os.path.join(OUT, name), "w").write(s)


def bayes_signrank(d, rope=1.0, n_samples=50000, seed=0):
    """Bayesian signed-rank test (Benavoli et al. 2017) with prior pseudo-observation 0 of weight 0.5.
    d = accuracy of RoMIT minus the other method, per dataset. Returns P(other better), P(rope), P(RoMIT better)."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([[0.0], np.asarray(d, float)])
    alpha = np.concatenate([[0.5], np.ones(len(d))])
    s = z[:, None] + z[None, :]
    left, mid, right = (s < -2 * rope), (np.abs(s) <= 2 * rope), (s > 2 * rope)
    w = rng.dirichlet(alpha, n_samples)
    pl = np.einsum("ni,ij,nj->n", w, left, w)
    pm = np.einsum("ni,ij,nj->n", w, mid, w)
    pr = np.einsum("ni,ij,nj->n", w, right, w)
    win = np.argmax(np.stack([pl, pm, pr]), axis=0)
    return [float(np.mean(win == k)) for k in range(3)]


# ------------------------------------------------------------ RoMIT vs CASPER-t, synthetic
f = os.path.join(RES, "synthetic", "compare_casper.jsonl")
if os.path.exists(f):
    rows = []
    for r in map(json.loads, open(f)):
        d = dict(family=r["family"], auc_r=r["auc_romit"], auc_c=r["auc_casper"])
        for k in ("casper", "romit", "casper_topK", "romit_topK"):
            for m in ("f1", "fdp", "fsr", "n_sel"):
                d[f"{k}_{m}"] = r[k][m]
        d["p"] = r["p"]
        rows.append(d)
    d = pd.DataFrame(rows)
    sig, noi = d[d.family != "Noise"], d[d.family == "Noise"]
    fams = ["Linear", "XOR", "Redundant", "Sonar-like", "Many-weak", "Three-class", "Correlated blocks",
            "Heteroscale", "Block signal", "Many-class"]
    lines = []
    for fam in fams:
        x = sig[sig.family == fam]
        lines.append(f"{fam} & {x.auc_c.mean():.2f} & {x.auc_r.mean():.2f} & {x.casper_topK_f1.mean():.2f} & "
                     f"{x.romit_topK_f1.mean():.2f} & {x.casper_f1.mean():.2f} & {x.romit_f1.mean():.2f} & "
                     f"{x.casper_n_sel.mean() / x.p.mean():.2f} & {x.romit_n_sel.mean() / x.p.mean():.2f}\\\\")
    lines.append(r"\midrule")
    lines.append(f"All signal tasks & {sig.auc_c.mean():.3f} & {sig.auc_r.mean():.3f} & {sig.casper_topK_f1.mean():.3f} & "
                 f"{sig.romit_topK_f1.mean():.3f} & {sig.casper_f1.mean():.3f} & {sig.romit_f1.mean():.3f} & "
                 f"{(sig.casper_n_sel / sig.p).mean():.2f} & {(sig.romit_n_sel / sig.p).mean():.2f}\\\\")
    write("tab_casper_synth.tex", rf"""\begin{{table}}[t]
\centering
\caption{{\Meth{{}} against its predecessor \textsc{{CASPER-t}} on the {len(d)} tasks of the second synthetic test set (seeds 200 to 204), both with their published defaults. AUC: ranking by $\hat\mu_f$ or by the mean drop of $\gamma$, against the relevant features. Top-$K$ F1: the $K$ highest-ranked features, $K$ being the size of the \Meth{{}} subset, which compares the scores at equal size. Subset F1 and share kept: the subsets returned by each selection rule. On the {len(noi)} noise-only tasks \textsc{{CASPER-t}} kept {100 * noi.casper_fsr.mean():.1f}\% of the features and \Meth{{}} {100 * noi.romit_fsr.mean():.1f}\%; \textsc{{CASPER-t}} selected features in every noise-only task, \Meth{{}} in {100 * (noi.romit_n_sel > 0).mean():.0f}\% of them. The false discovery proportion on signal tasks was {sig.casper_fdp.mean():.3f} for \textsc{{CASPER-t}} and {sig.romit_fdp.mean():.3f} for \Meth{{}}.}}\label{{tab:caspersynth}}
\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
 & \multicolumn{{2}}{{c}}{{AUC}} & \multicolumn{{2}}{{c}}{{Top-$K$ F1}} & \multicolumn{{2}}{{c}}{{Subset F1}} & \multicolumn{{2}}{{c}}{{Share kept}}\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}
Family & C & R & C & R & C & R & C & R\\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip\footnotesize C: \textsc{{CASPER-t}}, R: \Meth{{}}.
\end{{table}}
""")
    w = wilcoxon(sig.auc_r, sig.auc_c)
    write("casper_synth_stats.txt", f"AUC RoMIT {sig.auc_r.mean():.3f} CASPER {sig.auc_c.mean():.3f}; RoMIT higher in "
          f"{(sig.auc_r > sig.auc_c).sum()} of {len(sig)} signal tasks, lower in {(sig.auc_r < sig.auc_c).sum()}; "
          f"Wilcoxon p={w.pvalue:.2e}\nFSR noise RoMIT {noi.romit_fsr.mean():.4f} CASPER {noi.casper_fsr.mean():.3f}\n")

# ------------------------------------------------------------ real data, one pipeline
files = glob.glob(os.path.join(RES, "real", "real_competitors*.jsonl"))
r = pd.DataFrame([x for f in files for x in map(json.loads, open(f))]).drop_duplicates(["dataset", "fold", "method"])
r = r[r.method != "MVR knockoff+"]
cnt = r.groupby(["dataset", "method"]).fold.nunique().unstack()
acc = r.pivot_table(index="dataset", columns="method", values="acc")
k = r.pivot_table(index="dataset", columns="method", values="k")
romit_in_pipeline = "RoMIT" in cnt.columns and (cnt.loc[LD + HD, "RoMIT"].fillna(0) == 10).all()
if not romit_in_pipeline:
    acc["RoMIT"] = pd.Series({d: v[1] for d, v in PAPER.items()})
    k["RoMIT"] = pd.Series({d: v[0] for d, v in PAPER.items()})
complete = {m: [d for d in LD + HD if m in cnt.columns and cnt.loc[d, m] == 10] for m in ORDER if m != "RoMIT"}
complete["RoMIT"] = LD + HD


def table(ds, fname, label, title):
    meths = [m for m in ORDER if all(d in complete.get(m, []) for d in ds)]
    head = " & ".join(SHOW.get(m, m) for m in meths)
    lines = []
    for d in ds:
        best = max(acc.loc[d, m] for m in meths)
        cells = []
        for m in meths:
            a = acc.loc[d, m]
            txt = f"{k.loc[d, m]:.1f} / {a:.1f}"
            cells.append(rf"\textbf{{{txt}}}" if abs(a - best) < 0.05 else txt)
        lines.append(f"{PRETTY[d]} & {acc.loc[d, 'ALL']:.1f} & " + " & ".join(cells) + r"\\")
    lines.append(r"\midrule")
    lines.append(f"Mean & {acc.loc[ds, 'ALL'].mean():.1f} & " +
                 " & ".join(f"{k.loc[ds, m].mean():.1f} / {acc.loc[ds, m].mean():.1f}" for m in meths) + r"\\")
    src = ("All selectors, \\Meth{} included, ran in this pipeline."
           if romit_in_pipeline else
           "The \\Meth{} column is taken from Table~\\ref{tab:realN1}, which used the same folds.")
    write(fname, rf"""\begin{{table*}}[t]
\centering
\caption{{{title} Mean subset size / mean accuracy (\%) of the seven classifiers over the ten outer folds; ALL uses every feature. The most accurate selector of each row is in bold. {src}}}\label{{{label}}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lr{"r" * len(meths)}}}
\toprule
Dataset & ALL & {head}\\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")
    return meths


m_ld = table(LD, "tab_real_ld.tex", "tab:realld",
             "Subset-producing selectors on the eleven binary datasets with at most 100 features.")
m_hd = table(HD, "tab_real_hd.tex", "tab:realhd",
             "Subset-producing selectors on the five binary datasets with more than 180 features.")

lines, txt = [], []
for m in [x for x in ORDER if x != "RoMIT"]:
    ds = [d for d in LD + HD if d in complete.get(m, [])]
    if len(ds) < 5:
        continue
    diff = np.array([acc.loc[d, "RoMIT"] - acc.loc[d, m] for d in ds])
    nz = diff[np.abs(diff) > 1e-9]
    pv = wilcoxon(nz).pvalue if len(nz) >= 6 else np.nan
    pl, pm, pr = bayes_signrank(diff)
    size = np.mean([k.loc[d, m] for d in ds]), np.mean([k.loc[d, "RoMIT"] for d in ds])
    lines.append(f"{SHOW.get(m, m)} & {len(ds)} & {np.median(diff):+.2f} & {np.sum(diff > 0)}/{np.sum(diff < 0)} & "
                 f"{pv:.3f} & {pr:.2f} & {pm:.2f} & {pl:.2f} & {size[1]:.1f} / {size[0]:.1f}\\\\")
    txt.append(f"{m}: n={len(ds)} median {np.median(diff):+.2f} wins/losses {np.sum(diff > 0)}/{np.sum(diff < 0)} "
               f"p={pv:.3f} P(RoMIT better)={pr:.2f} P(rope)={pm:.2f} P(other better)={pl:.2f} "
               f"size RoMIT {size[1]:.1f} other {size[0]:.1f} mean acc RoMIT {np.mean([acc.loc[d, 'RoMIT'] for d in ds]):.2f} "
               f"other {np.mean([acc.loc[d, m] for d in ds]):.2f}")
write("tab_real_tests.tex", rf"""\begin{{table}}[t]
\centering
\caption{{\Meth{{}} against each selector over the real datasets on which both ran in all ten folds. Difference: accuracy of \Meth{{}} minus that of the other selector, in points. Bayesian signed-rank test with a region of practical equivalence of one point: posterior probabilities that \Meth{{}} is better, that the two are equivalent, and that the other selector is better.}}\label{{tab:realtests}}
\small
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
Selector & Datasets & Median diff. & Wins/losses & Wilcoxon $p$ & $P(\text{{\Meth{{}}}})$ & $P(\text{{ROPE}})$ & $P(\text{{other}})$ & Size \Meth{{}} / other\\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")
write("real_tests.txt", f"RoMIT in pipeline: {romit_in_pipeline}\n" + "\n".join(txt) + "\n")
print(open(os.path.join(OUT, "real_tests.txt")).read())
