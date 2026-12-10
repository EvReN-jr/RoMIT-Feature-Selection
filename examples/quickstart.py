"""Quick start: RoMIT on a small synthetic problem with an interaction and pure-noise features."""
import numpy as np

from romit import RoMIT

rng = np.random.default_rng(0)
n, p = 600, 20
X = rng.normal(size=(n, p))
y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)        # XOR of features 0 and 1, no marginal effect
y = np.where(rng.random(n) < 0.1, 1 - y, y)            # 10% label noise

sel = RoMIT(random_state=0).fit(X, y)
print("selected features:", [int(i) for i in sel.selected_])       # expected: [0, 1]
print("p-values of the first five:", np.round(sel.pvalues_[:5], 4))
print("permutations drawn per feature:", [int(i) for i in sel.n_perm_])
