"""B1c ölçütü (ön kayıt, 10 Kasım): 1) her null tohumunda H1 ve H3; 2) her saf gürültü verisinde 5-tohum ort. FSR ≤ 0.10;
3) en yüksek 5-tohum ort. sinyal F1; 4) F1 farkı ≤0.01 → tohumlar arası Jaccard, sonra süre."""
import os, glob, itertools, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
C = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(RES, "b1c_dev", "*.csv")))
# R0: tohum 0 = B1, tohum 1–4 = B1b (N30_B10_rs*)
A = pd.read_csv(os.path.join(RES, "b1_dev_all.csv")); A = A[A.rule == "R0"].assign(null_seed=0)
Bb = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(RES, "b1b_dev", "*.csv")))
Bb = Bb[Bb.conf.str.startswith("N30_B10_rs")].assign(rule="R0", null_seed=lambda d: d.conf.str[-1].astype(int))
D = pd.concat([C, A, Bb], ignore_index=True)
rng = np.random.RandomState(0)


def up95(g):
    ps = g.groupby("seed").FSR.mean().values
    return float(np.quantile([rng.choice(ps, len(ps)).mean() for _ in range(2000)], 0.95))


def jac(sets):
    v = []
    for a, b in itertools.combinations(sets, 2):
        u = a | b; v.append(len(a & b) / len(u) if u else 1.0)
    return np.mean(v)


rows = []
for r, g in D.groupby("rule"):
    per_seed = []
    for k, gk in g.groupby("null_seed"):
        gn, gs = gk[gk.family == "noise"], gk[gk.family != "noise"]
        per_seed.append(dict(FSR=gn.FSR.mean(), up=up95(gn), FDP=gs.FDP.mean(), F1=gs.F1.mean()))
    ps = pd.DataFrame(per_seed)
    ok1 = bool(((ps.FSR <= 0.05) & (ps.up <= 0.07) & (ps.FDP <= 0.10)).all())
    gn = g[g.family == "noise"]
    worst_noise = gn.groupby(["p", "n", "seed"]).FSR.mean().max()
    ok2 = bool(worst_noise <= 0.10)
    J = np.mean([jac([set(json.loads(s)) for s in gg.sel]) for _, gg in g.groupby(["family", "p", "n", "seed"])])
    rows.append(dict(rule=r, seeds=len(ps), FSR_max_seed=ps.FSR.max(), up95_max=ps.up.max(), FDP_max_seed=ps.FDP.max(),
                     worst_noise_dataset_FSR=worst_noise, F1_mean=ps.F1.mean(), F1_min=ps.F1.min(), F1_max=ps.F1.max(),
                     Jaccard_seeds=J, sec_median=g.seconds.median(), crit1=ok1, crit2=ok2))
S = pd.DataFrame(rows).set_index("rule")
cand = S[S.crit1 & S.crit2].sort_values("F1_mean", ascending=False)
choice = None
if len(cand):
    near = cand[cand.F1_mean >= cand.F1_mean.iloc[0] - 0.01]
    choice = near.sort_values(["Jaccard_seeds", "sec_median"], ascending=[False, True]).index[0]
fam = D[D.family != "noise"].pivot_table(index="rule", columns="family", values="F1")
noise_cells = D[D.family == "noise"].pivot_table(index="rule", columns=["p", "n"], values="FSR", aggfunc="max")
with open(os.path.join(RES, "b1c_summary.md"), "w") as f:
    f.write("# B1c özeti\n\n" + S.round(4).to_markdown() + f"\n\n**Seçilen:** {choice}\n\n")
    f.write("## Sinyal F1 (aile)\n\n" + fam.round(3).to_markdown() + "\n\n")
    f.write("## Saf gürültü: hücre başına en kötü FSR (tohum × veri)\n\n" + noise_cells.round(3).to_markdown() + "\n")
print(S.round(4).to_string()); print(fam.round(3).to_string()); print(noise_cells.round(3).to_string()); print("SECIM:", choice)
