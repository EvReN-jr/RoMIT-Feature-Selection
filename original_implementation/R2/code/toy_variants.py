"""Oyuncak örnekte varyantların ara değerleri (07_varyantlar.md için)."""
import json, itertools, numpy as np
from toy_example import CODES as X, Y as y, NAMES
from casper_core import (pairwise, tolerance, closure, gamma_op, gamma_mem, filtration_scales, select_eps_mem,
                         gamma_pfi_mc, gamma_pfi_filtration, CasperVariant)
D = pairwise(X); out = {}
eps = 2.0
A = tolerance(D, eps); same = y[:, None] == y[None, :]
out["T"] = [np.where(A[i])[0].tolist() for i in range(8)]
out["mu_x"] = [float((A[i] & same[i]).sum() / A[i].sum()) for i in range(8)]
out["gamma_mem_eps2"] = gamma_mem(D, y, eps)
out["curve"] = [(e, gamma_op(D, y, e), gamma_mem(D, y, e), float(tolerance(D, e).sum(1).mean())) for e in range(0, 6)]
out["eps_mu"] = select_eps_mem(D, y, grid=list(range(1, 6)))
out["scales"] = filtration_scales(D)
def exact(g, eps_list):
    res = []
    base = [g(D, y, e) for e in eps_list]
    for i in range(3):
        v = []
        for perm in itertools.permutations(range(8)):
            Xp = X.copy(); Xp[:, i] = X[list(perm), i]; Dp = pairwise(Xp)
            v.append(np.mean([b - g(Dp, y, e) for b, e in zip(base, eps_list)]))
        res.append(float(np.mean(v)))
    return res
out["exact_mu_op_eps2"] = exact(gamma_op, [2.0])
out["exact_mu_mem_eps_mu"] = exact(gamma_mem, [out["eps_mu"][0]])
out["exact_mu_mem_filtration"] = exact(gamma_mem, out["scales"])
for k in ("CASPER-t", "CASPER-mu", "CASPER-muF"):
    v = CasperVariant(k).fit(X, y); out[k] = dict(mu=np.round(v.mu_, 4).tolist(), sel=[NAMES[i] for i in v.support_idx_])
v = CasperVariant("CASPER-muF", rule="null", n_null=50).fit(X, y)
out["CASPER-muF+null"] = dict(threshold=round(v.threshold_, 4), p=np.round(v.pvalues_, 3).tolist(), sel=[NAMES[i] for i in v.support_idx_])
json.dump(out, open("../results/toy/toy_variants.json", "w"), indent=1)
print(json.dumps(out, indent=1))
