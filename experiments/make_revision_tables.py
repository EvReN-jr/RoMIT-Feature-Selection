"""LaTeX tables for the revision experiments (Section 'Additional experiments').

Usage: SEEDS=200,201,202 python make_revision_tables.py RESULTS_DIR OUT_DIR
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analyze_synthetic import grp, romit_rows  # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEEDS = [int(v) for v in os.environ.get("SEEDS", "200,201,202,203,204").split(",")]
import analyze_synthetic as A  # noqa: E402
A.D, A.SEEDS = os.path.join(RES, "synthetic"), SEEDS

# RoMIT on real data, Table realN1 of the paper (10 folds): K and mean accuracy
PAPER = {"cyron": (4.1, 87.6, 87.6), "diabet": (3.8, 77.4, 75.9), "kanser": (13.7, 95.9, 96.2),
         "parkinson": (9.0, 86.0, 85.3), "sonar": (8.3, 72.6, 79.6), "banknote": (4.0, 96.8, 96.8),
         "phoneme": (5.0, 81.6, 81.6), "htru2": (5.9, 96.9, 96.9), "magic": (9.6, 82.1, 82.1),
         "ozone": (2.6, 84.0, 88.4), "hillvalley": (0.1, 49.6, 56.0), "mfeat": (67.5, 97.2, 97.4),
         "usps": (84.6, 94.3, 93.9), "madeline": (10.1, 75.5, 65.6), "philippine": (41.9, 73.7, 72.5),
         "madelon": (8.2, 74.8, 63.4)}
PRETTY = {"cyron": "Cryotherapy", "diabet": "Diabetes", "kanser": "Breast Cancer", "parkinson": "Parkinson's",
          "sonar": "Sonar", "banknote": "Banknote", "phoneme": "Phoneme", "htru2": "HTRU2", "magic": "MAGIC",
          "ozone": "Ozone", "hillvalley": "Hill-Valley", "mfeat": "MFeat", "usps": "USPS", "madeline": "Madeline",
          "philippine": "Philippine", "madelon": "Madelon"}


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def write(name, s):
    open(os.path.join(OUT, name), "w").write(s)
    print(s)


# ---------------------------------------------------------------- sensitivity
d = romit_rows("default")
base = d[(d.h == 10) & (d.q == 0.10) & (d.correction == "bh")]
rows = []
for (h, q, c), g in d.groupby(["h", "q", "correction"]):
    if c == "by" and h != 10:
        continue
    s = A.summary(g)
    lab = f"$h={h}$, $q={q:.2f}$" + (" (BY)" if c == "by" else "")
    rows.append((lab, s))
for cfg, lab in (("S_small", r"$S=\{0.02,0.05,0.10\}$"), ("S_large", r"$S=\{0.10,0.20,0.30\}$"),
                 ):
    x = romit_rows(cfg)
    if len(x):
        keys = set(zip(x.seed, x["name"]))
        b = base[[k in keys for k in zip(base.seed, base["name"])]]
        rows.append((lab + f" [{len(keys)} tasks]", A.summary(x[x.correction == "bh"])))
        rows.append((r"\quad default on the same tasks", A.summary(b)))
body = "\n".join(f"{lab} & {f3(s.FSR)} & {f3(s.FWER)} & {f3(s.FDP)} & {f3(s.FDP_indep)} & {f3(s.F1)}\\\\"
                 for lab, s in rows)
write("rev_sensitivity.tex", rf"""\begin{{table}}[t]
\centering
\caption{{Sensitivity of \Meth{{}} to the stopping parameter $h$, the level $q$ and the scale set $S$ on the second synthetic test set (re-implementation, seeds {SEEDS[0]} to {SEEDS[-1]}). FWER is the share of noise-only tasks with any selection. FDP$_\perp$ counts only selected features independent of everything else as false. Default: $h=10$, $q=0.10$, $S=\{{0.02,0.05,0.10,0.20,0.30\}}$.}}\label{{tab:revsens}}
\small
\begin{{tabular}}{{lrrrrr}}
\toprule
Setting & FSR & FWER & FDP & FDP$_\perp$ & F1\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

# ---------------------------------------------------------------- grouped permutation
g = romit_rows("grouped")
if len(g):
    g = g[g.correction == "bh"]
    keys = set(zip(g.seed, g["name"]))
    b = base[[k in keys for k in zip(base.seed, base["name"])]]
    fams = [f for f in ["Correlated blocks", "Block signal", "Many-class", "Redundant", "Linear"] if f in set(g.family)]
    lines = []
    for f in fams:
        bb, gg = b[b.family == f], g[g.family == f]
        lines.append(f"{f} & {bb.f1.mean():.2f} & {bb.fdp.mean():.2f} & {bb.n_sel.mean():.1f} & "
                     f"{gg.f1.mean():.2f} & {gg.fdp.mean():.2f} & {gg.n_sel.mean():.1f}\\\\")
    nb, ng = b[b.family == "Noise"], g[g.family == "Noise"]
    lines.append(f"Noise (FSR) & \\multicolumn{{3}}{{c}}{{{nb.fsr.mean():.3f}}} & \\multicolumn{{3}}{{c}}{{{ng.fsr.mean():.3f}}}\\\\")
    write("rev_grouped.tex", rf"""\begin{{table}}[t]
\centering
\caption{{Marginal test and grouped permutation on the same synthetic tasks (seeds {SEEDS[0]} to {SEEDS[-1]}). In the grouped variant a feature whose most correlated neighbour ($|\rho_S|\ge 0.5$ on the codes) has a larger mean drop is shuffled only within the classes of that neighbour's codes. $\bar K$ is the mean number of selected features.}}\label{{tab:revgrouped}}
\small
\begin{{tabular}}{{lrrrrrr}}
\toprule
 & \multicolumn{{3}}{{c}}{{Marginal (\Meth{{}})}} & \multicolumn{{3}}{{c}}{{Grouped}}\\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Family & F1 & FDP & $\bar K$ & F1 & FDP & $\bar K$\\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

# ---------------------------------------------------------------- synthetic competitors
files = glob.glob(os.path.join(RES, "synthetic", "competitors*.jsonl"))
c = pd.DataFrame([r for f in files for r in map(json.loads, open(f)) if r["seed"] in SEEDS])
c = c.drop_duplicates(["seed", "name", "method"])
keys = set(zip(c.seed, c["name"]))
b = base[[k in keys for k in zip(base.seed, base["name"])]].copy()
b["method"] = r"\Meth{}"
allm = pd.concat([b[["seed", "family", "name", "method", "n_sel", "fsr", "fdp", "f1", "fdp_indep", "time"]],
                  c[["seed", "family", "name", "method", "n_sel", "fsr", "fdp", "f1", "fdp_indep", "time"]]])
order = [r"\Meth{}", "CASPER-t", "Powershap", "GrootCV", "Leshy", "MVR knockoff", "MVR knockoff+", "Boruta"]
fam_cols = ["Linear", "XOR", "Redundant", "Sonar-like", "Many-weak", "Three-class", "Correlated blocks",
            "Heteroscale", "Block signal", "Many-class"]
short = ["Lin.", "XOR", "Red.", "Son.", "M-w.", "3-cl.", "CB", "Het.", "Block", "6-cl."]
lines = []
for m in order:
    x = allm[allm.method == m]
    if not len(x):
        continue
    s = A.summary(x)
    sig = x[x.family != "Noise"]
    fam = " & ".join(f"{sig[sig.family == f].f1.mean():.2f}" if (sig.family == f).any() else "--" for f in fam_cols)
    lines.append(f"{m} & {f3(s.FSR)} & {f3(s.FWER)} & {f3(s.FDP)} & {f3(s.F1)} & {fam}\\\\")
write("rev_synth_comp.tex", rf"""\begin{{table*}}[t]
\centering
\caption{{Recent subset-producing selectors on the second synthetic test set ({len(keys)} tasks, seeds {SEEDS[0]} to {SEEDS[-1]}). FSR, FWER and FDP as in Table~\ref{{tab:revsens}}; F1 overall and by family.}}\label{{tab:revsynth}}
\scriptsize
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{lrrrr{"r" * len(fam_cols)}}}
\toprule
Method & FSR & FWER & FDP & F1 & {" & ".join(short)}\\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")

# ---------------------------------------------------------------- real data
from scipy.stats import wilcoxon  # noqa: E402


def real_table(r, ds_set, fname, label, title, max_fold=9):
    r = r[r.dataset.isin(ds_set) & (r.fold <= max_fold)]
    cnt = r.groupby(["dataset", "method"]).fold.nunique().unstack()
    need = [m for m in ["ALL", "Powershap", "GrootCV", "Leshy", "MVR knockoff"] if m in cnt.columns]
    top = cnt[need].max().max()
    full = cnt.index[(cnt[need] == top).all(axis=1)]
    r = r[r.dataset.isin(full)]
    if not len(r):
        return
    folds = sorted(r.fold.unique())
    acc = r.pivot_table(index="dataset", columns="method", values="acc")
    k = r.pivot_table(index="dataset", columns="method", values="k")
    meths = [m for m in ["Powershap", "GrootCV", "Leshy", "MVR knockoff", "Boruta"]
             if m in acc.columns and acc.loc[full, m].notna().all()]
    ds = [d for d in PAPER if d in acc.index]
    lines = []
    for d in ds:
        pk, pacc, pall = PAPER[d]
        cells = " & ".join(f"{k.loc[d, m]:.1f} / {acc.loc[d, m]:.1f}" for m in meths)
        lines.append(f"{PRETTY[d]} & {acc.loc[d, 'ALL']:.1f} & {pk:.1f} / {pacc:.1f} & {cells}\\\\")
    mean_cells = " & ".join(f"{k.loc[ds, m].mean():.1f} / {acc.loc[ds, m].mean():.1f}" for m in meths)
    pm = np.mean([PAPER[d][0] for d in ds]), np.mean([PAPER[d][1] for d in ds])
    lines.append(r"\midrule")
    lines.append(f"Mean & {acc.loc[ds, 'ALL'].mean():.1f} & {pm[0]:.1f} / {pm[1]:.1f} & {mean_cells}\\\\")
    tests = []
    for m in meths:
        diff = np.array([PAPER[d][1] for d in ds]) - acc.loc[ds, m].values
        nz = diff[np.abs(diff) > 1e-9]
        pv = wilcoxon(nz).pvalue if len(nz) > 5 else np.nan
        tests.append(f"{m}: median difference {np.median(diff):+.2f} points (RoMIT minus method), "
                     f"RoMIT higher/lower {np.sum(diff > 0)}/{np.sum(diff < 0)}, p={pv:.3f}")
    write(fname, rf"""\begin{{table*}}[t]
\centering
\caption{{{title} Mean subset size / mean accuracy (\%) of the seven classifiers, with the preprocessing, subsample and classifiers of Section~\ref{{sec:realdesign}}, on outer folds {folds[0] + 1} to {folds[-1] + 1} of the ten. ALL uses every feature on the same folds. The \Meth{{}} column repeats Table~\ref{{tab:realN1}} (ten folds). Analysis outside the protocol.}}\label{{{label}}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrr{"r" * len(meths)}}}
\toprule
Dataset & ALL & \Meth{{}} & {" & ".join(meths)}\\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")
    write(fname.replace(".tex", "_tests.txt"), "\n".join(tests) +
          f"\nALL here {acc.loc[ds, 'ALL'].mean():.2f} vs paper ALL {np.mean([PAPER[d][2] for d in ds]):.2f}\n")


files = glob.glob(os.path.join(RES, "real", "real_competitors*.jsonl"))
if files:
    r = pd.DataFrame([x for f in files for x in map(json.loads, open(f))]).drop_duplicates(["dataset", "fold", "method"])
    LOW = ["cyron", "diabet", "kanser", "parkinson", "sonar", "banknote", "phoneme", "htru2", "magic", "ozone", "hillvalley"]
    HIGH = ["mfeat", "usps", "madeline", "philippine", "madelon"]
    real_table(r, LOW, "rev_real_comp.tex", "tab:revreal", "Recent selectors on the eleven binary datasets with at most 100 features.",
               max_fold=int(os.environ.get("LD_MAX_FOLD", "9")))
    real_table(r, HIGH, "rev_real_hd.tex", "tab:revrealhd", "Recent selectors on the five binary datasets with more than 180 features.",
               max_fold=int(os.environ.get("HD_MAX_FOLD", "2")))
