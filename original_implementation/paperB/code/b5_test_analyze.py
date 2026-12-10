"""İkinci tur sentetik test seti (tohumlar 200–204) özeti. H1: saf gürültüde FSR ≤ 0,05 ve tohum ortalamalarının
bootstrap üst %95 sınırı ≤ 0,07; H3: sinyal görevlerinde ortalama FDP ≤ 0,10. Seçilen komşuluk ve N0 aynı görevlerde.
Çıktı: results/b5_test_summary.md, b5_test_stats.json"""
import os, glob, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
D = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(RES, "b5_synth_test", "*.csv")))
sig, noi = D[D.family != "noise"], D[D.family == "noise"]
rng = np.random.RandomState(0)


def up95(v):
    v = np.asarray(v); return float(np.quantile([rng.choice(v, len(v)).mean() for _ in range(5000)], 0.975))


SEL = [m for m in ["R7-N1", "R7-N2", "R7-N0", "muF+R0(null2)", "Boruta", "knockoff", "knockoff+", "stabsel"] if m in set(D.method)]
rows = []
for m in SEL:
    s, n = sig[sig.method == m], noi[noi.method == m]
    fs = n.groupby("seed").FSR.mean().values
    r = dict(method=m, FSR=n.FSR.mean(), FSR_up95=up95(fs), FSR_worst_task=n.FSR.max(), FDP=s.FDP.mean(), FDP_max=s.FDP.max(),
             FDP_seed_max=s.groupby("seed").FDP.mean().max(), F1=s.F1.mean(), K=s.K.mean(), sec_median=s.seconds.median())
    if m.startswith("R7-"):
        r["H1"] = bool(r["FSR"] <= 0.05 and r["FSR_up95"] <= 0.07); r["H3"] = bool(r["FDP"] <= 0.10)
    rows.append(r)
T = pd.DataFrame(rows)
auc = sig.pivot_table(index="method", columns="family", values="AUC")
f1 = sig[sig.method.isin(SEL)].pivot_table(index="method", columns="family", values="F1")
fdp = sig[sig.method.isin(SEL)].pivot_table(index="method", columns="family", values="FDP")
ntask = D[["family", "p", "n", "seed"]].drop_duplicates().shape[0]
json.dump(dict(tasks=ntask, rows=T.to_dict("records")), open(os.path.join(RES, "b5_test_stats.json"), "w"), indent=1, default=float)
with open(os.path.join(RES, "b5_test_summary.md"), "w") as f:
    f.write(f"# İkinci tur sentetik test seti ({ntask} görev, tohumlar 200–204)\n\n" + T.round(4).to_markdown(index=False) + "\n\n")
    for name, t in (("Seçim F1", f1), ("FDP", fdp), ("Sıralama AUC", auc)):
        f.write(f"## {name}\n\n" + t.round(3).to_markdown() + "\n\n")
print(f"görev {ntask}"); print(T.round(4).to_string()); print(f1.round(3).to_string())
