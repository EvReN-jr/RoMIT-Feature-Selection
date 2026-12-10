"""Summaries of the small experiments of rev9/ONKAYIT_kucuk.md (E1-E4) and a LaTeX table for the paper.
Usage: python analyze_small.py RESULTS_ORIG_DIR OUT_TEX"""
import collections, glob, json, os, sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R, OUT = sys.argv[1], sys.argv[2]
S = os.path.join(R, "small")


def bayes_sr(d, rope=1.0, n=20000, seed=0):
    """Bayesian signed-rank test (Benavoli et al. 2017), Dirichlet process with one pseudo-observation at 0."""
    rng = np.random.default_rng(seed)
    d = np.concatenate([[0.0], np.asarray(d, float)])
    w = rng.dirichlet(np.ones(len(d)), size=n)
    s = d[:, None] + d[None, :]
    left = (s < -2 * rope).astype(float)
    right = (s > 2 * rope).astype(float)
    pl = np.einsum("ki,ij,kj->k", w, left, w)
    pr = np.einsum("ki,ij,kj->k", w, right, w)
    pm = 1 - pl - pr
    win = np.argmax(np.stack([pl, pm, pr], 1), 1)
    return [(win == i).mean() for i in (2, 1, 0)]          # P(RoMIT better), P(rope), P(other better)


def syn_summary(rows):
    noise = [r for r in rows if r["family"] == "Noise"]
    sig = [r for r in rows if r["family"] != "Noise"]
    xor = [r["f1"] for r in sig if r["family"] == "XOR"]
    return dict(n=len(rows), FSR=np.mean([r["fsr"] for r in noise]), FWER=np.mean([r["n_sel"] > 0 for r in noise]),
                FDP=np.mean([r["fdp"] for r in sig]), F1=np.mean([r["f1"] for r in sig]), XOR=np.mean(xor))


lines = []
# E1
import ast
fc = {}
for f in sorted(glob.glob(os.path.join(S, "logs", "f*_*.log")) + glob.glob(os.path.join(S, "logs", "filter_check.log"))):
    for line in open(f, encoding="utf-8", errors="ignore"):
        if line.startswith("{'dataset'"):
            r = ast.literal_eval(line.strip())
            fc[(r["dataset"], r["fold"])] = r
fc = list(fc.values())
tot = sum(r["perms"] for r in fc)
print(f"E1: {len(fc)} folds, {tot} permutations, over 0.98: {sum(r['n_over_098'] for r in fc)}, "
      f"largest |rho| {max(r['max_abs_rho'] for r in fc):.3f}")
for ds in sorted({r["dataset"] for r in fc}):
    print("   ", ds, f"{max(r['max_abs_rho'] for r in fc if r['dataset'] == ds):.3f}")

# E2
bal = [json.loads(l) for f in glob.glob(os.path.join(S, "balanced", "*.jsonl")) for l in open(f)]
dev = max(abs(r["acc"] - r["acc_recorded"]) for r in bal)
print(f"E2: {len(bal)} evaluations, max |acc - recorded| = {dev:.4f}")
A = collections.defaultdict(dict)
for r in bal:
    A[(r["dataset"], r["method"])][r["fold"]] = r
means = {k: (np.mean([v["acc"] for v in d.values()]), np.mean([v["bal"] for v in d.values()]), len(d)) for k, d in A.items()}
dsets = sorted({k[0] for k in means})
e2rows = []
for m in ["CASPER-t", "Powershap", "GrootCV", "Leshy", "Boruta", "MVR knockoff", "ALL"]:
    for metric, idx in (("acc", 0), ("bal", 1)):
        common = [d for d in dsets if (d, m) in means and ("RoMIT" in [k[1] for k in means if k[0] == d])
                  and means[(d, m)][2] == means[(d, "RoMIT")][2] == 10]
        diff = np.array([means[(d, "RoMIT")][idx] - means[(d, m)][idx] for d in common])
        p = wilcoxon(diff[diff != 0]).pvalue if np.count_nonzero(diff) > 1 else np.nan
        b = bayes_sr(diff)
        e2rows.append((m, metric, len(common), np.median(diff), (diff > 0).sum(), (diff < 0).sum(), p, *b))
        print(f"   {m:13s} {metric}: n={len(common)} median {np.median(diff):+.2f} W/L {(diff > 0).sum()}/{(diff < 0).sum()} "
              f"p={p:.3f} P(R)={b[0]:.2f} P(rope)={b[1]:.2f} P(o)={b[2]:.2f}")
for d in ("ozone", "htru2", "sonar"):
    if (d, "RoMIT") in means:
        print(f"   {d}: RoMIT acc {means[(d, 'RoMIT')][0]:.1f} bal {means[(d, 'RoMIT')][1]:.1f} | ALL acc {means[(d, 'ALL')][0]:.1f} "
              f"bal {means[(d, 'ALL')][1]:.1f}")

# E3
def romit_default():
    out = []
    for r in map(json.loads, open(os.path.join(R, "synthetic", "romit_default.jsonl"))):
        s = [x for x in r["results"] if x["h"] == 10 and abs(x["q"] - .1) < 1e-9 and x["correction"] == "bh"][0]
        out.append(dict(family=r["family"], **{k: s[k] for k in ("fsr", "fdp", "f1", "n_sel")}))
    return out


e3 = {"Jenks, GVF 0.80, $k\\le7$ (default)": syn_summary(romit_default())}
for v, lab in (("gvf070", "Jenks, GVF 0.70"), ("gvf090", "Jenks, GVF 0.90"), ("k5", "Jenks, GVF 0.80, $k\\le5$")):
    e3[lab] = syn_summary([json.loads(l) for f in glob.glob(os.path.join(S, "jenks", f"{v}_s*.jsonl")) for l in open(f)])
# E4
comp = [json.loads(l) for f in glob.glob(os.path.join(R, "synthetic", "competitors*_s*.jsonl")) for l in open(f)]
e4 = {"Boruta, depth 5, 50 iterations": syn_summary([r for r in comp if r["method"] == "Boruta"])}
sm = [json.loads(l) for f in glob.glob(os.path.join(S, "synthetic", "*.jsonl")) for l in open(f)]
e4["Boruta, depth 5, 100 iterations"] = syn_summary([r for r in sm if r["method"] == "Boruta-100"])
e4["Boruta, no depth limit, 100 iterations"] = syn_summary([r for r in sm if r["method"] == "Boruta-100-full"])
for k, v in {**e3, **e4}.items():
    print(f"E3/E4 {k:42s} n={v['n']} FSR {v['FSR']:.3f} FWER {v['FWER']:.3f} FDP {v['FDP']:.3f} F1 {v['F1']:.3f} XOR {v['XOR']:.2f}")
real = [json.loads(l) for f in glob.glob(os.path.join(S, "real", "*.jsonl")) for l in open(f)]
base = {}
for f in glob.glob(os.path.join(R, "..", "results", "real", "*.jsonl")):
    for r in map(json.loads, open(f)):
        base.setdefault((r["dataset"], r["method"]), {})[r["fold"]] = r["acc"]
e4real = {}
for m in ("Boruta", "Boruta-100", "Boruta-100-full"):
    src = base if m == "Boruta" else {}
    if m != "Boruta":
        for r in real:
            if r["method"] == m:
                src.setdefault((r["dataset"], m), {})[r["fold"]] = r["acc"]
    ks = [r["k"] for r in real if r["method"] == m] if m != "Boruta" else []
    common = [d for (d, mm) in src if mm == m and len(src[(d, m)]) == 10 and len(base.get((d, "RoMIT"), {})) == 10]
    diff = np.array([np.mean(list(base[(d, "RoMIT")].values())) - np.mean(list(src[(d, m)].values())) for d in common])
    p = wilcoxon(diff[diff != 0]).pvalue if np.count_nonzero(diff) > 1 else np.nan
    b = bayes_sr(diff)
    e4real[m] = (len(common), np.median(diff), (diff > 0).sum(), (diff < 0).sum(), p, *b, np.mean(ks) if ks else np.nan)
    print(f"E4 real {m:16s} n={len(common)} median {np.median(diff):+.2f} W/L {(diff > 0).sum()}/{(diff < 0).sum()} p={p:.3f} "
          f"P(R)={b[0]:.2f} P(rope)={b[1]:.2f} P(o)={b[2]:.2f} meanK {e4real[m][-1]:.1f}")

# LaTeX table: E3 and E4 synthetic
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Additional checks on the 135 tasks of the second synthetic test set, outside the protocol. Upper part: "
     r"\Meth{} with three other Jenks codings. Lower part: Boruta with 100 iterations and without the depth limit. "
     r"Columns as in Table~\ref{tab:revsynth}.}\label{tab:robust}", r"\small",
     r"\begin{tabular}{lrrrrr}", r"\toprule", r"Setting & FSR & FWER & FDP & F1 & XOR F1\\", r"\midrule"]
for k, v in e3.items():
    L.append(f"\\Meth{{}}, {k} & {v['FSR']:.3f} & {v['FWER']:.3f} & {v['FDP']:.3f} & {v['F1']:.3f} & {v['XOR']:.2f}\\\\")
L.append(r"\midrule")
for k, v in e4.items():
    L.append(f"{k} & {v['FSR']:.3f} & {v['FWER']:.3f} & {v['FDP']:.3f} & {v['F1']:.3f} & {v['XOR']:.2f}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote", OUT)
