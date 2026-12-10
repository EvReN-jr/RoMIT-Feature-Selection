"""Makale B tabloları (LaTeX) — sonuç dosyalarından üretilir, elle sayı yazılmaz.
Çıktı: paperB/manuscript/tables/*.tex. Olmayan sonuç dosyası atlanır."""
import os, glob, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
TAB = os.path.join(HERE, "..", "manuscript", "tables"); os.makedirs(TAB, exist_ok=True)
CAP = {"": "First round (fixed radii).", "_N1": "Second round (fixed-size classes)."}
NAMES = {"muF+R7": r"\MP{}", "muF+R0(null2)": "R0", "Boruta": "Boruta", "knockoff": "Knockoff",
         "knockoff+": "Knockoff+", "stabsel": "Stability sel.", "RF": "RF", "ReliefF": "ReliefF", "mRMR": "mRMR"}
FAM = {"linear": "Linear", "xor": "XOR", "redundant": "Redundant", "sonarlike": "Sonar-like", "manyweak": "Many-weak",
       "multiclass": "Three-class", "corrblocks": "Corr.\\ blocks", "heteroscale": "Heteroscale"}


NUMW = {12: "Twelve", 16: "Sixteen"}


def f3(v):
    return "--" if pd.isna(v) else f"{v:.3f}"


def test_set():
    fs = glob.glob(os.path.join(RES, "b4_synth_test", "*.csv"))
    if not fs:
        return
    D = pd.concat(pd.read_csv(f) for f in fs)
    mc = os.path.join(RES, "b4_synth_test_relief_mc.csv")
    if os.path.exists(mc):
        D = pd.concat([D, pd.read_csv(mc)])
    D = D[D.method.isin(NAMES)]
    sig, noi = D[D.family != "noise"], D[D.family == "noise"]
    sel = ["muF+R7", "muF+R0(null2)", "Boruta", "knockoff", "knockoff+", "stabsel"]
    rows = []
    for m in sel:
        s, n = sig[sig.method == m], noi[noi.method == m]
        rows.append([NAMES[m], f3(n.FSR.mean()), f3(n.FSR.max()), f3(s.FDP.mean()), f3(s.FDP.max()),
                     f3(s.groupby("seed").FDP.mean().max()), f3(s.F1.mean()), f"{s.seconds.median():.1f}"])
    body = "\n".join(" & ".join(r) + r"\\" for r in rows)
    auc = " ".join(f"{NAMES[m]} {sig[sig.method == m].AUC.mean():.3f}," for m in ["muF+R7", "RF", "ReliefF", "mRMR"]).rstrip(",")
    open(os.path.join(TAB, "test_summary.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{Synthetic test set, %d tasks, seeds 100 to 104. FSR on noise-only tasks, FDP and F1 on signal tasks. "
        "``Max'' is the largest value over tasks and ``Seed max'' the largest seed mean. Time is the median seconds per signal task. Mean ranking AUC: %s.}\\label{tab:test}\n"
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\nMethod & FSR & Max & FDP & Max & Seed max & F1 & Time\\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        % (D[["family", "p", "n", "seed"]].drop_duplicates().shape[0], auc, body))
    fams = [f for f in FAM if f in set(sig.family)]
    lines = []
    for m in ["muF+R7", "muF+R0(null2)", "Boruta", "knockoff", "stabsel"]:
        s = sig[sig.method == m]
        lines.append(NAMES[m] + " & " + " & ".join(f"{s[s.family == f].F1.mean():.2f}/{s[s.family == f].FDP.mean():.2f}" for f in fams) + r"\\")
    open(os.path.join(TAB, "test_family.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{Synthetic test set by family, F1/FDP.}\\label{tab:testfam}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{l" + "c" * len(fams) + "}\n\\toprule\nMethod & " + " & ".join(FAM[f] for f in fams) + "\\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    by = os.path.join(RES, "b4_by_sensitivity.csv")
    if os.path.exists(by):
        B = pd.read_csv(by); s = B[B.fam != "noise"]; n = B[B.fam == "noise"]
        r = []
        for rule in ("BH", "BY"):
            ss, nn = s[s.rule == rule], n[n.rule == rule]
            r.append(f"{rule} & {f3(nn.FSR.mean())} & {f3(ss.FDP.mean())} & {f3(ss.FDP.max())} & {f3(ss.groupby('seed').FDP.mean().max())} & {f3(ss.F1.mean())}\\\\")
        open(os.path.join(TAB, "test_by.tex"), "w").write(
            "\\begin{table}[t]\n\\centering\n\\caption{Benjamini--Hochberg and Benjamini--Yekutieli applied to the same \\MP{} p-values on the synthetic test set.}\\label{tab:by}\n"
            "\\begin{tabular}{lrrrrr}\n\\toprule\nStep & FSR & FDP & Max FDP & Seed max & F1\\\\\n\\midrule\n" + "\n".join(r) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def real_binary(suf=""):
    f = os.path.join(RES, f"b3a_table{suf}.csv")
    if not os.path.exists(f):
        return
    T = pd.read_csv(f); st = json.load(open(os.path.join(RES, f"b3a_stats{suf}.json")))
    L = []
    for _, r in T.iterrows():
        best = max(r[c] for c in ["R7", "RF", "ReliefF", "mRMR"])
        cell = lambda c: (f"\\textbf{{{r[c]:.1f}}}" if round(r[c], 1) == round(best, 1) else f"{r[c]:.1f}")
        L.append(f"{r.Veri} & {int(r.p)} & {r.K:.1f} & {int(r['boş'])} & {r.ALL:.1f} & {cell('R7')} & {r.null2:.1f} & {r['Random@K']:.1f} & {cell('RF')} & {cell('ReliefF')} & {cell('mRMR')}\\\\")
    m = T[["ALL", "R7", "null2", "Random@K", "RF", "ReliefF", "mRMR"]].mean()
    L.append("\\midrule\nMean & & & & " + " & ".join(f"{m[c]:.1f}" for c in ["ALL", "R7", "null2", "Random@K", "RF", "ReliefF", "mRMR"]) + "\\\\")
    hdr = ("\\begin{table}[t]\n\\centering\n\\caption{%s %s binary datasets, mean accuracy (\\%%) of seven classifiers over ten outer folds. "
           "$p$ is the number of features after the fold-confined correlation filter (first fold), $K$ the mean number selected by \\MP{}, "
           "``Empty'' the number of folds without selection. RF, ReliefF and mRMR use the top $K$ features of their rankings. Bold marks the best of the four selectors at size $K$, with ties at the displayed precision.}\\label{tab:real%s}\n"
           % (CAP[suf], NUMW.get(len(T), str(len(T))), suf.replace("_", "")))
    open(os.path.join(TAB, f"real_binary{suf}.tex"), "w").write(
        hdr + "\\small\n\\begin{tabular}{lrrrrrrrrrr}\n\\toprule\nDataset & $p$ & $K$ & Empty & ALL & \\MP{} & R0 & Random & RF & ReliefF & mRMR\\\\\n\\midrule\n"
        + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def multiclass(suf=""):
    f = os.path.join(RES, f"b3b_table{suf}.csv")
    if not os.path.exists(f):
        return
    T = pd.read_csv(f); L = []
    for _, r in T.iterrows():
        best = max(r[c] for c in ["R7", "RF", "ReliefF", "mRMR"])
        cell = lambda c: (f"\\textbf{{{r[c]:.1f}}}" if round(r[c], 1) == round(best, 1) else f"{r[c]:.1f}")
        L.append(f"{r.Veri} & {int(r.p)} & {r.K:.1f} & {int(r['boş'])} & {r.ALL:.1f} & {cell('R7')} & {r['Random@K']:.1f} & {cell('RF')} & {cell('ReliefF')} & {cell('mRMR')}\\\\")
    open(os.path.join(TAB, f"multiclass{suf}.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{%s Six multiclass datasets, mean accuracy (\\%%) of seven classifiers over ten outer folds. Columns as in Table~\\ref{tab:real%s}. "
        "An empty selection is scored by the majority class.}\\label{tab:mc%s}\n\\small\n\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
        "Dataset & $p$ & $K$ & Empty & ALL & \\MP{} & Random & RF & ReliefF & mRMR\\\\\n\\midrule\n" % (CAP[suf], suf.replace("_", ""), suf.replace("_", ""))
        + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def mixed(suf=""):
    f = os.path.join(RES, f"b3c_mixed_table{suf}.csv"); g = os.path.join(RES, f"b3c_noise_table{suf}.csv")
    if not (os.path.exists(f) and os.path.exists(g)):
        return
    T = pd.read_csv(f); N = pd.read_csv(g)
    L = [f"{r.Veri} & {int(r.p)} & {r.K:.1f} & {r.ALL:.1f} & {r['muF+R7']:.1f} & {r['Random@muF+R7']:.1f} & {r.MI:.1f} & {r.RF:.1f} & {r.mRMR:.1f}\\\\" for _, r in T.iterrows()]
    M = []
    for m, lab in (("muF+R7", "\\MP{}"), ("ANOVA", "ANOVA"), ("RF", "RF"), ("mRMR", "mRMR")):
        x = N[N.Method == m].set_index("flip")
        M.append(lab + " & " + " & ".join(f"{x.loc[fl, 'ACCU']:.1f}" for fl in (0.0, 0.1, 0.2)) + " & " + " & ".join(f"{x.loc[fl, 'K']:.2f}" for fl in (0.0, 0.1, 0.2))
                 + f" & {x.loc[0.1, 'Jaccard']:.2f} & {x.loc[0.2, 'Jaccard']:.2f}\\\\")
    open(os.path.join(TAB, f"mixed{suf}.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{%s Top, four mixed-type datasets, mean accuracy (\\%%) over ten outer folds, with MI, RF and mRMR at the size chosen by \\MP{}. "
        "Bottom, label noise on six numerical datasets, mean over datasets. Accuracy and $K$ at 0, 10 and 20\\%% flipped training labels, and Jaccard similarity with the clean selection. "
        "ANOVA, RF and mRMR keep the clean size of \\MP{}.}\\label{tab:mixed%s}\n\\small\n"
        "\\begin{tabular}{lrrrrrrrr}\n\\toprule\nDataset & $p$ & $K$ & ALL & \\MP{} & Random & MI & RF & mRMR\\\\\n\\midrule\n" % (CAP[suf], suf.replace("_", ""))
        + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{6pt}\n\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
        "& \\multicolumn{3}{c}{Accuracy} & \\multicolumn{3}{c}{$K$} & \\multicolumn{2}{c}{Jaccard}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\n"
        "Method & 0 & 10 & 20 & 0 & 10 & 20 & 10 & 20\\\\\n\\midrule\n" + "\n".join(M) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def round2_dev():
    f = os.path.join(RES, "b5_dev")
    if not os.path.isdir(f):
        return
    D = pd.concat(pd.read_csv(x) for x in glob.glob(os.path.join(f, "*.csv")))
    import subprocess, sys
    T = None
    sig, noi = D[D.family != "noise"], D[D.family == "noise"]
    fams = ["linear", "xor", "redundant", "sonarlike", "manyweak", "multiclass", "blocksig", "manyclass"]
    lab = {"N0": "N0, fixed radius", "N1": "N1, fixed size", "N2": "N2, adaptive radius"}
    rows = []
    for r in ("N0", "N1", "N2"):
        s, n = sig[sig.rule == r], noi[noi.rule == r]
        fdp_seed = max(s[s.null_seed == k].FDP.mean() for k in range(5)); fsr_seed = max(n[n.null_seed == k].FSR.mean() for k in range(5))
        worst = n.groupby(["p", "n", "seed"]).FSR.mean().max()
        rows.append(f"{lab[r]} & {fsr_seed:.4f} & {worst:.3f} & {fdp_seed:.3f} & {s.F1.mean():.3f} & {D[D.rule == r].seconds.median():.1f}\\\\")
    FN = {"linear": "Lin.", "xor": "XOR", "redundant": "Red.", "sonarlike": "Son.", "manyweak": "M-w.", "multiclass": "3-cl.", "blocksig": "Block", "manyclass": "6-cl."}
    fl = [r + " & " + " & ".join(f"{sig[(sig.rule == r) & (sig.family == fa)].F1.mean():.2f}" for fa in fams) + "\\\\" for r in ("N0", "N1", "N2")]
    open(os.path.join(TAB, "round2_dev.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{Second round, development set, 115 tasks with five permutation seeds each. ``Max FSR'' and ``Max FDP'' are the largest seed means, "
        "``Worst noise FSR'' the largest five-seed mean over noise datasets. Lower part, signal F1 by family.}\\label{tab:r2dev}\n\\small\n"
        "\\begin{tabular}{lrrrrr}\n\\toprule\nNeighbourhood & Max FSR & Worst noise FSR & Max FDP & F1 & Time\\\\\n\\midrule\n" + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{6pt}\n\\begin{tabular}{l" + "r" * len(fams) + "}\n\\toprule\n & " + " & ".join(FN[x] for x in fams) + "\\\\\n\\midrule\n"
        + "\n".join(fl) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def round2_test():
    fs = glob.glob(os.path.join(RES, "b5_synth_test", "*.csv"))
    if not fs:
        return
    D = pd.concat(pd.read_csv(f) for f in fs)
    nm = {"R7-N1": "\\MP{}", "R7-N0": "First round", "muF+R0(null2)": "R0", "Boruta": "Boruta", "knockoff": "Knockoff", "knockoff+": "Knockoff+", "stabsel": "Stability sel."}
    sig, noi = D[D.family != "noise"], D[D.family == "noise"]
    rows = []
    for m in nm:
        s, n = sig[sig.method == m], noi[noi.method == m]
        rows.append([nm[m], f3(n.FSR.mean()), f3(n.FSR.max()), f3(s.FDP.mean()), f3(s[s.family != "corrblocks"].FDP.mean()), f3(s.groupby("seed").FDP.mean().max()), f3(s.F1.mean()), f"{s.seconds.median():.1f}"])
    auc = " ".join(f"{a} {sig[sig.method == m].AUC.mean():.3f}," for m, a in (("R7-N1", "\\MP{}"), ("RF", "RF"), ("ReliefF", "ReliefF"), ("mRMR", "mRMR"))).rstrip(",")
    open(os.path.join(TAB, "round2_test.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{Second round, synthetic test set, %d tasks, seeds 200 to 204. ``FDP w/o CB'' excludes the correlated-block family. Other columns as in Table~\\ref{tab:test}. Mean ranking AUC: %s.}\\label{tab:r2test}\n"
        "\\small\n\\begin{tabular}{lrrrrrrr}\n\\toprule\nMethod & FSR & Max & FDP & FDP w/o CB & Seed max & F1 & Time\\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        % (D[["family", "p", "n", "seed"]].drop_duplicates().shape[0], auc, "\n".join(" & ".join(r) + "\\\\" for r in rows)))
    fams = ["linear", "xor", "redundant", "sonarlike", "manyweak", "multiclass", "corrblocks", "heteroscale", "blocksig", "manyclass"]
    FN = {"linear": "Lin.", "xor": "XOR", "redundant": "Red.", "sonarlike": "Son.", "manyweak": "M-w.", "multiclass": "3-cl.", "corrblocks": "CB", "heteroscale": "Het.", "blocksig": "Block", "manyclass": "6-cl."}
    L = []
    for m in ("R7-N1", "R7-N0", "Boruta", "knockoff"):
        s = sig[sig.method == m]
        L.append(nm[m] + " & " + " & ".join(f"{s[s.family == fa].F1.mean():.2f}" for fa in fams) + "\\\\")
        L.append(" & " + " & ".join(f"\\scriptsize{{{s[s.family == fa].FDP.mean():.2f}}}" for fa in fams) + "\\\\")
    open(os.path.join(TAB, "round2_testfam.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{Second round, synthetic test set by family. Upper line F1, lower line FDP.}\\label{tab:r2testfam}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{l" + "r" * len(fams) + "}\n\\toprule\nMethod & " + " & ".join(FN[x] for x in fams) + "\\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def round_compare():
    """İki turun aynı (tamamlanan) veri setlerinde yan yana karşılaştırması; betimsel, ön kayıtlı değil."""
    f1, f2 = os.path.join(RES, "b3a_table.csv"), os.path.join(RES, "b3a_table_N1.csv")
    if not (os.path.exists(f1) and os.path.exists(f2)):
        return
    from scipy.stats import wilcoxon
    a, b = pd.read_csv(f1), pd.read_csv(f2)
    m = a[["Veri", "K", "R7", "ALL"]].merge(b[["Veri", "K", "R7"]], on="Veri", suffixes=("1", "2"))
    L = [f"{r.Veri} & {r.K1:.1f} & {r.K2:.1f} & {r.R71:.1f} & {r.R72:.1f} & {r.R72 - r.R71:+.1f} & {r.ALL:.1f}\\\\" for _, r in m.iterrows()]
    d = m.R72 - m.R71; pw = wilcoxon(d[d != 0]).pvalue
    L.append(f"\\midrule\nMean & {m.K1.mean():.1f} & {m.K2.mean():.1f} & {m.R71.mean():.1f} & {m.R72.mean():.1f} & {d.mean():+.1f} & {m.ALL.mean():.1f}\\\\")
    json.dump(dict(n=len(m), mean_diff=float(d.mean()), median_diff=float(d.median()), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                   ties=int((d == 0).sum()), wilcoxon_p=float(pw), gap_all_r1=float((m.ALL - m.R71).mean()), gap_all_r2=float((m.ALL - m.R72).mean())),
              open(os.path.join(RES, "b3a_round_compare.json"), "w"), indent=1)
    open(os.path.join(TAB, "round_compare.tex"), "w").write(
        "\\begin{table}[t]\n\\centering\n\\caption{The two rounds of \\MP{} on the %d binary datasets completed in both, mean accuracy (\\%%) over ten outer folds. "
        "$K_1$, $K_2$: mean number of selected features with fixed radii and with fixed-size classes. Descriptive comparison, not registered.}\\label{tab:rcomp}\n\\small\n"
        "\\begin{tabular}{lrrrrrr}\n\\toprule\nDataset & $K_1$ & $K_2$ & Round 1 & Round 2 & Change & ALL\\\\\n\\midrule\n" % len(m)
        + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


if __name__ == "__main__":
    test_set()
    for suf in ("", "_N1"):
        real_binary(suf); multiclass(suf); mixed(suf)
    round2_dev(); round2_test(); round_compare()
    print(sorted(os.listdir(TAB)))
