# -*- coding: utf-8 -*-
"""
CASPER-t revizyon çekirdeği (after_main_revision).

Orijinal pipeline (casper_t_pipeline/gamma_pfi_matchk_fix/main_study/TDA_feature_selection_pipeline.py)
DEĞİŞTİRİLMEZ. Bu modül:
  * orijinal γ hesabını (γ_op) birebir yeniden uygular ve testlerle orijinale eşitliğini doğrular,
  * makalenin Def. 2.14/2.15'teki near-γ (pre ∪ semi alt yaklaşım) pozitif bölgesini ekler,
  * δ-top (T(x), Hu 2008 NRS) γ'sını ablasyon için ekler,
  * Monte-Carlo SEM (orijinal) ve satır-bootstrap SE (yeni) skorlamasını sağlar,
  * ablasyon seçenekleri: metrik (L1/L2/Linf), ε kuralı, eleme kuralı, silme-önemi.

Notasyon: D (n×n) çift mesafe matrisi, A = (D <= eps) tolerans ilişkisi (yansımalı, simetrik),
T(x) = {y : A[x,y]}, minimal kaplama komşuluğu N(x) = ∩{T(y) : x ∈ T(y)} = {z : T(x) ⊆ T(z)}.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

# ---------------------------------------------------------------------------
# 1. Mesafeler ve tolerans yapıları
# ---------------------------------------------------------------------------

def pairwise(X, metric="l1", nominal=None):
    """Çift mesafe matrisi. metric ∈ {'l1','l2','linf'}.
    nominal (bool maske, yalnız l1): HEOM-tipi karışık mesafe — sayısal (Jenks kodu) sütunlarda |a−b|,
    nominal sütunlarda 1[a≠b] (bir bin adımı ağırlığında Hamming). Karışık tip uzantısı (Hakem 3.5/3.8)."""
    if nominal is not None and np.any(nominal):
        assert metric == "l1"
        return sum(_col_dist(X[:, i], metric, nominal[i]) for i in range(X.shape[1]))
    name = {"l1": "cityblock", "l2": "euclidean", "linf": "chebyshev"}[metric]
    return cdist(X, X, name)


def tolerance(D, eps):
    A = D <= eps + 1e-12
    np.fill_diagonal(A, True)
    return A


def closure(A):
    """
    nr[i,j] = True  ⇔  j ∈ N(i)  ⇔  T(i) ⊆ T(j).
    Orijinal `_neighborhood_closure` ile aynı: ¬nr = A @ ¬A > 0 (boolean matris çarpımı).
    Maliyet O(n^3) (BLAS ile pratikte O(n^ω)); makaledeki "O(n^2)" ifadesi bu adımı kapsamıyor (T8).
    """
    Af = A.astype(np.float32)
    not_nr = (Af @ (~A).astype(np.float32)) > 0.5
    return ~not_nr


def closure_naive(A):
    """Tanımdan döngüyle N(x) = ∩_{y : x∈T(y)} T(y). Yalnızca testler için."""
    n = A.shape[0]
    N = np.zeros_like(A)
    for x in range(n):
        acc = np.ones(n, dtype=bool)
        for y in range(n):
            if A[y, x]:
                acc &= A[y]
        N[x] = acc
    return N


# ---------------------------------------------------------------------------
# 2. Bağımlılık dereceleri
# ---------------------------------------------------------------------------

def gamma_op(D, y, eps):
    """Operasyonel γ (orijinal kod): |{x : N(x) ⊆ [x]_D}| / |U|."""
    N = closure(tolerance(D, eps))
    same = y[:, None] == y[None, :]
    return float(np.all(~N | same, axis=1).mean())


def gamma_tol(D, y, eps):
    """δ-top / tolerans sınıfı γ (Hu et al. 2008 NRS): |{x : T(x) ⊆ [x]_D}| / |U|."""
    A = tolerance(D, eps)
    same = y[:, None] == y[None, :]
    return float(np.all(~A | same, axis=1).mean())


def near_approximations(N, inA):
    """
    Makale Def. 2.14 (ebrar1) — tek komşuluk N(x) için:
      lower(A) = {x : N(x) ⊆ A},  upper(A) = {x : N(x) ∩ A ≠ ∅}
      lower^p  = {x ∈ A : N(x) ⊆ upper(A)}
      upper^p  = A ∪ {x ∉ A : N(x) ∩ lower(A) ≠ ∅}
      lower^s  = {x ∈ A : N(x) ∩ lower(A) ≠ ∅}
      upper^s  = A ∪ {x ∈ upper(A) : N(x) ⊆ upper(A)}
      lower^γ = lower^p ∪ lower^s,  upper^γ = upper^p ∩ upper^s
    N: (n×n) bool, N[x,z] ⇔ z ∈ N(x). inA: (n,) bool.
    """
    low = np.all(~N | inA[None, :], axis=1)
    up = np.any(N & inA[None, :], axis=1)
    hits_low = np.any(N & low[None, :], axis=1)
    inside_up = np.all(~N | up[None, :], axis=1)
    low_p = inA & inside_up
    up_p = inA | (~inA & hits_low)
    low_s = inA & hits_low
    up_s = inA | (up & inside_up)
    return dict(low=low, up=up, low_p=low_p, up_p=up_p, low_s=low_s, up_s=up_s,
                low_g=low_p | low_s, up_g=up_p & up_s)


def gamma_near(D, y, eps):
    """near-γ bağımlılığı: |∪_k lower^γ(D_k)| / |U| (karar sınıfları ayrık ⇒ toplam)."""
    N = closure(tolerance(D, eps))
    pos = 0
    for c in np.unique(y):
        pos += near_approximations(N, y == c)["low_g"].sum()
    return float(pos / len(y))


def delta_near(D, y, eps):
    """Makale Def. 2.15 near accuracy δ^γ, karar sınıfları üzerinden ortalama (teşhis amaçlı)."""
    N = closure(tolerance(D, eps))
    vals = []
    for c in np.unique(y):
        r = near_approximations(N, y == c)
        vals.append(r["low_g"].sum() / max(1, r["up_g"].sum()))
    return float(np.mean(vals))


def gamma_mem(D, y, eps):
    """Derecelendirilmiş bağımlılık: ortalama kaba üyelik  (1/n) Σ_x |T(x)∩[x]_D| / |T(x)|  (Def. kaba üyelik, sağ komşuluk)."""
    A = tolerance(D, eps)
    same = y[:, None] == y[None, :]
    return float(((A & same).sum(1) / A.sum(1)).mean())


def gamma_memN(D, y, eps):
    """Aynı ölçüt, minimal komşuluk N(x) ile."""
    N = closure(tolerance(D, eps))
    same = y[:, None] == y[None, :]
    return float(((N & same).sum(1) / N.sum(1)).mean())


GAMMAS = {"op": gamma_op, "near": gamma_near, "tol": gamma_tol, "memT": gamma_mem, "memN": gamma_memN}


# ---------------------------------------------------------------------------
# 3. ε seçimi
# ---------------------------------------------------------------------------

def eps_grid(D, n_points=25):
    """Orijinal `_get_eps_range`: çift mesafelerin 5.–95. yüzdelikleri; tamsayı veride yuvarlanır."""
    upper = D[np.triu_indices(D.shape[0], 1)]
    q = np.percentile(upper, np.linspace(5, 95, n_points))
    if np.allclose(upper, np.round(upper)):
        c = np.unique(np.round(q).astype(int))
        return [int(e) for e in c if e > 0]
    c = np.unique(np.round(q, 6))
    return [float(e) for e in c if e > 0]


def select_eps(D, y, gamma_fn, rule="argmax_lt", cap=0.999, grid=None):
    """
    rule='argmax_lt' (makale Denk. eq:eps_star_rule): argmax γ(ε), γ(ε) < cap; hepsi ≥cap ise argmax.
         Eşitlikte ilk (en küçük) ε — pandas idxmax davranışı.
    rule='coarsest' (ablasyon): γ(ε) ≥ 0.95·max_{γ<cap} γ olan EN BÜYÜK ε (en kaba tutarlı tanecik).
    """
    grid = eps_grid(D) if grid is None else grid
    g = np.array([gamma_fn(D, y, e) for e in grid])
    valid = g < cap
    if not valid.any():
        valid = np.ones_like(valid)
    idx = np.where(valid)[0]
    if rule == "argmax_lt":
        best = idx[np.argmax(g[idx])]
    elif rule == "coarsest":
        target = 0.95 * g[idx].max()
        best = idx[g[idx] >= target].max()
    else:
        raise ValueError(rule)
    return float(grid[best]), float(g[best]), np.array(grid), g


# ---------------------------------------------------------------------------
# 4. Gamma-PFI skorları
# ---------------------------------------------------------------------------

def _col_dist(x, metric, is_nominal=False):
    if is_nominal:
        return (x[:, None] != x[None, :]).astype(float)
    d = np.abs(x[:, None] - x[None, :])
    return d * d if metric == "l2" else d


def _perm_dist(Dpart, X, i, perm, metric, nominal=None):
    """Tek sütun permütasyonundan sonra mesafe matrisi (L1/L2 artımlı, Linf yeniden).
    Bellek düzeltmesi (R1): sütun mesafeleri saklanmaz, anında hesaplanır ⇒ bellek O(n²), p'den bağımsız."""
    nom = nominal is not None and nominal[i]
    if metric == "l1":
        return Dpart["base"] - _col_dist(X[:, i], "l1", nom) + _col_dist(perm, "l1", nom)
    if metric == "l2":
        sq = Dpart["base"] - _col_dist(X[:, i], "l2") + _col_dist(perm, "l2")
        return np.sqrt(np.maximum(sq, 0))
    Xp = X.copy()
    Xp[:, i] = perm
    return pairwise(Xp, "linf")


def _dist_parts(X, metric, nominal=None):
    if metric == "l1":
        return {"base": pairwise(X, "l1", nominal)}
    if metric == "l2":
        return {"base": sum(_col_dist(X[:, i], "l2") for i in range(X.shape[1]))}
    return {"base": None}


def gamma_pfi_mc(X, y, eps, gamma="op", n_rep=30, rng=None, metric="l1", gamma_base=None, nominal=None):
    """
    Orijinal V1Selector döngüsü (aynı RNG sırası): her öznitelik için n_rep permütasyon,
    Δγ = γ_base − γ_perm. std ddof=0 (orijinal kodla aynı; makale K−1 diyor → T10).
    Döner: mu (p,), sd (p,), sem (p,), deltas (p, n_rep)
    """
    rng = np.random.RandomState(42) if rng is None else rng
    gfn = GAMMAS[gamma]
    D = pairwise(X, metric, nominal)
    gb = gfn(D, y, eps) if gamma_base is None else gamma_base
    parts = _dist_parts(X, metric, nominal)
    p = X.shape[1]
    deltas = np.zeros((p, n_rep))
    for i in range(p):
        for r in range(n_rep):
            perm = rng.permutation(X[:, i])
            deltas[i, r] = gb - gfn(_perm_dist(parts, X, i, perm, metric, nominal), y, eps)
    mu = deltas.mean(1)
    sd = deltas.std(1)
    return mu, sd, sd / np.sqrt(n_rep), deltas, gb


def gamma_pfi_boot(X, y, eps, gamma="op", n_boot=30, rng=None, metric="l1", nominal=None):
    """
    Satır-bootstrap SE (yeni; Hakem 1.2): her replikasyonda satırlar sınıf-tabakalı olarak
    yerine koyarak yeniden örneklenir, γ_base^b ve tek bir permütasyonla Δγ_f^b hesaplanır.
    SE_f = sd_b(Δγ_f^b): Δγ tahmincisinin ÖRNEKLEM (+MC) belirsizliği; n_boot artınca 0'a gitmez.
    Döner: se (p,), boot_deltas (p, n_boot)
    """
    rng = np.random.RandomState(4242) if rng is None else rng
    gfn = GAMMAS[gamma]
    n, p = X.shape
    classes = np.unique(y)
    out = np.zeros((p, n_boot))
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(np.where(y == c)[0], size=(y == c).sum(), replace=True)
                              for c in classes])
        Xb, yb = X[idx], y[idx]
        parts = _dist_parts(Xb, metric, nominal)
        Db = pairwise(Xb, metric, nominal)
        gb = gfn(Db, yb, eps)
        for i in range(p):
            perm = rng.permutation(Xb[:, i])
            out[i, b] = gb - gfn(_perm_dist(parts, Xb, i, perm, metric, nominal), yb, eps)
    return out.std(1, ddof=1), out


def deletion_importance(X, y, eps, gamma="op", metric="l1"):
    """Klasik rough-set anlamlılığı: γ_B − γ_{B∖f} (ablasyon: silme vs permütasyon)."""
    gfn = GAMMAS[gamma]
    gb = gfn(pairwise(X, metric), y, eps)
    return np.array([gb - gfn(pairwise(np.delete(X, i, axis=1), metric), y, eps)
                     for i in range(X.shape[1])])


# ---------------------------------------------------------------------------
# 5. Eleme kuralları
# ---------------------------------------------------------------------------

def tstat_rule(mu, se, kappa=1.5, zero_guard=False):
    """
    CASPER-t: t_f = (mu_f − Q1(mu)) / se_f,  seç: t_f > κ.
    zero_guard=False → makaledeki/matchk_fix koşusundaki davranış ((mu−Q1)/(se+1e-9)).
    zero_guard=True  → kök pipeline'daki yeni koruma: se≈0 ise yalnızca mu>0 seçilir.
    Boş küme ⇒ en büyük mu (güvenlik ağı).
    """
    mu = np.asarray(mu, float)
    se = np.asarray(se, float)
    q1 = float(np.percentile(mu, 25))
    if zero_guard:
        z = se <= 1e-9
        t = np.where(z, np.where(mu > 0, np.inf, -np.inf), (mu - q1) / np.where(z, 1.0, se))
    else:
        t = (mu - q1) / (se + 1e-9)
    sel = np.where(t > kappa)[0]
    if sel.size == 0:
        sel = np.array([int(np.argmax(mu))])
    return sel, t, q1


def q1_point_rule(score):
    """Orijinal Stage-7 (V1_final): hepsi >0 ise Q1 üstü, değilse >0 olanlar."""
    s = np.asarray(score, float)
    if np.all(s > 0):
        sel = np.where(s > np.percentile(s, 25))[0]
    else:
        sel = np.where(s > 0)[0]
    return sel if sel.size else np.array([int(np.argmax(s))])


def positive_rule(score):
    s = np.asarray(score, float)
    sel = np.where(s > 0)[0]
    return sel if sel.size else np.array([int(np.argmax(s))])


def topk(score, k):
    return np.argsort(-np.asarray(score, float), kind="stable")[:k]


# ---------------------------------------------------------------------------
# 6. Uçtan uca seçici (ayrıklaştırılmış eğitim katı üzerinde)
# ---------------------------------------------------------------------------

def stratified_subsample(y, max_n, random_state=42):
    """Orijinal `_stratified_subsample` ile aynı (RandomState sırası dahil)."""
    n = len(y)
    if n <= max_n:
        return np.arange(n)
    rng = np.random.RandomState(random_state)
    frac = max_n / n
    parts = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        take = min(len(ci), max(1, int(round(len(ci) * frac))))
        parts.append(rng.choice(ci, size=take, replace=False))
    return np.sort(np.concatenate(parts))


class CasperSelector:
    """
    gamma ∈ {'op','near','tol'}, se ∈ {'mc','boot'}, metric ∈ {'l1','l2','linf'},
    importance ∈ {'perm','delete'}, rule ∈ {'tstat','q1','positive'},
    eps_rule ∈ {'argmax_lt','coarsest','zero'}  ('zero' = ε=0, denklik ilişkisi ablasyonu).
    Varsayılanlar = makaledeki CASPER-t (op, mc, l1, perm, tstat, argmax_lt, κ=1.5, N=30, m=3000).
    """

    def __init__(self, gamma="op", se="mc", metric="l1", importance="perm", rule="tstat",
                 eps_rule="argmax_lt", kappa=1.5, n_rep=30, n_boot=30, max_n=3000,
                 zero_guard=False, random_state=42, nominal=None):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        sub = stratified_subsample(y.astype(float), self.max_n, self.random_state)
        Xs, ys = X[sub], y[sub]
        self.n_topological_ = len(sub)
        gfn = GAMMAS[self.gamma]
        nom = None if self.nominal is None else np.asarray(self.nominal, bool)
        D = pairwise(Xs, self.metric, nom)
        if self.eps_rule == "zero":
            self.eps_star_, self.gamma_base_ = 0.0, gfn(D, ys, 0.0)
        else:
            self.eps_star_, self.gamma_base_, self.eps_grid_, self.gamma_curve_ = select_eps(
                D, ys, gfn, rule=self.eps_rule)
        rng = np.random.RandomState(self.random_state)
        if self.importance == "perm":
            mu, sd, sem, deltas, _ = gamma_pfi_mc(Xs, ys, self.eps_star_, self.gamma, self.n_rep,
                                                   rng, self.metric, gamma_base=self.gamma_base_, nominal=nom)
            self.deltas_ = deltas
        else:
            mu = deletion_importance(Xs, ys, self.eps_star_, self.gamma, self.metric)
            sd = sem = np.zeros_like(mu)
        self.mu_, self.sd_, self.sem_ = mu, sd, sem
        if self.se == "boot" and self.importance == "perm":
            self.se_, self.boot_deltas_ = gamma_pfi_boot(
                Xs, ys, self.eps_star_, self.gamma, self.n_boot,
                np.random.RandomState(self.random_state + 1), self.metric, nom)
        else:
            self.se_ = sem
        if self.rule == "tstat" and self.importance == "perm":
            sel, self.t_, self.q1_ = tstat_rule(mu, self.se_, self.kappa, self.zero_guard)
        elif self.rule == "positive":
            sel = positive_rule(mu)
        else:
            sel = q1_point_rule(mu)
        self.support_idx_ = np.sort(sel)
        self.ranking_ = np.argsort(-mu, kind="stable")
        return self


# ---------------------------------------------------------------------------
# 7. R1 varyantları: derecelendirilmiş bağımlılık ve filtrasyon üzerinden integrasyon
# ---------------------------------------------------------------------------

def select_eps_mem(D, y, gamma_fn=None, min_size=3.0, grid=None):
    """CASPER-μ ε kuralı: ortalama |T(x)| ≥ min_size olan (tanecikler gerçekten birleşmiş) ölçekler arasında
    derecelendirilmiş bağımlılığı en büyük yapan ε. (En ince ölçekte μ≡1 trivial platosunu dışlar.)"""
    gamma_fn = gamma_mem if gamma_fn is None else gamma_fn
    if grid is None:
        dmax = D.max()
        grid = list(range(1, int(dmax))) if np.allclose(D, np.round(D)) else list(np.unique(np.percentile(D, np.linspace(1, 50, 25))))
        if not grid:   # dejenere: tüm mesafeler ≤1 (ör. p=1, iki bin) → tek ölçek
            grid = [max(float(dmax), 1.0)]
    sizes = np.array([tolerance(D, e).sum(1).mean() for e in grid])
    ok = np.where(sizes >= min_size)[0]
    if ok.size == 0:
        ok = np.arange(len(grid))
    g = np.array([gamma_fn(D, y, grid[i]) for i in ok])
    i = ok[int(np.argmax(g))]
    return float(grid[i]), float(g[int(np.argmax(g))])


def filtration_scales(D, quantiles=(0.02, 0.05, 0.10, 0.20, 0.30)):
    """Filtrasyon ölçekleri: ε_q = çift mesafelerin q-yüzdeliği ⇒ ortalama komşuluk ≈ q·n.
    Veri ölçeğinden bağımsız, öznitelik sayısıyla uyumlu (p büyüyünce mesafeler büyür, ε da büyür)."""
    upper = D[np.triu_indices(D.shape[0], 1)]
    return sorted(set(float(v) for v in np.quantile(upper, quantiles)))


def gamma_pfi_filtration(X, y, scales, gamma="memT", n_rep=30, rng=None, metric="l1", nominal=None):
    """Filtrasyon-integre Gamma-PFI: her permütasyon π_r için Δ̄_f(π_r) = (1/|S|) Σ_{ε∈S} [γ_ε(X) − γ_ε(X^{f←π_r})].
    AYNI permütasyon tüm ölçeklerde kullanılır ⇒ μ̂ ve MC-SE tek ölçekli sürümle aynı biçimde tanımlı."""
    rng = np.random.RandomState(42) if rng is None else rng
    gfn = GAMMAS[gamma]
    D = pairwise(X, metric, nominal)
    base = np.array([gfn(D, y, e) for e in scales])
    parts = _dist_parts(X, metric, nominal)
    p = X.shape[1]
    deltas = np.zeros((p, n_rep))
    for i in range(p):
        for r in range(n_rep):
            perm = rng.permutation(X[:, i])
            Dp = _perm_dist(parts, X, i, perm, metric, nominal)
            deltas[i, r] = np.mean(base - np.array([gfn(Dp, y, e) for e in scales]))
    mu, sd = deltas.mean(1), deltas.std(1)
    return mu, sd, sd / np.sqrt(n_rep), deltas, base


class CasperVariant:
    """R1 varyantları (aynı eleme kuralı: t_f = (μ̂−Q1)/SE^MC > κ):
       'CASPER-t'   : orijinal (N(x), ikili γ, ε*=argmax γ<0.999)                → CasperSelector()
       'CASPER-mu'  : T(x) + ortalama kaba üyelik, tek ε (select_eps_mem)
       'CASPER-muF' : T(x) + ortalama kaba üyelik, filtrasyon üzerinden integre (ε seçimi yok)
       'CASPER-F'   : orijinal γ_op'un filtrasyon integrasyonu (granül değişmeden yalnız ölçek etkisi)
    """

    def __init__(self, kind="CASPER-muF", kappa=1.5, n_rep=30, max_n=3000, random_state=42, nominal=None,
                 rule="tstat", n_null=20, n_rep_null=10, null_features=30, alpha=0.05, fdr=None):
        self.kind, self.kappa, self.n_rep, self.max_n, self.random_state, self.nominal = kind, kappa, n_rep, max_n, random_state, nominal
        self.rule, self.n_null, self.n_rep_null, self.null_features, self.alpha = rule, n_null, n_rep_null, null_features, alpha
        self.fdr = fdr  # None: sabit (1−α) null çeyreği; sayı: Benjamini–Hochberg FDR düzeyi q (permütasyon p-değerleri üzerinde)

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        if self.kind == "CASPER-t":
            cs = CasperSelector(kappa=self.kappa, n_rep=self.n_rep, max_n=self.max_n, random_state=self.random_state,
                                nominal=self.nominal).fit(X, y)
            self.__dict__.update(mu_=cs.mu_, se_=cs.se_, support_idx_=cs.support_idx_, ranking_=cs.ranking_,
                                 eps_=[cs.eps_star_], gamma_base_=cs.gamma_base_)
            return self
        sub = stratified_subsample(y.astype(float), self.max_n, self.random_state)
        Xs, ys = X[sub], y[sub]
        nom = None if self.nominal is None else np.asarray(self.nominal, bool)
        D = pairwise(Xs, "l1", nom)
        rng = np.random.RandomState(self.random_state)
        if self.kind == "CASPER-mu":
            e, gb = select_eps_mem(D, ys)
            mu, sd, se, _, _ = gamma_pfi_mc(Xs, ys, e, "memT", self.n_rep, rng, gamma_base=gb, nominal=nom)
            self.eps_, self.gamma_base_ = [e], gb
        else:
            scales = filtration_scales(D)
            g = "memT" if self.kind == "CASPER-muF" else "op"
            mu, sd, se, _, base = gamma_pfi_filtration(Xs, ys, scales, g, self.n_rep, rng, nominal=nom)
            self.eps_, self.gamma_base_ = scales, float(np.mean(base))
        if self.rule == "null":
            sel = self._null_rule(Xs, ys, mu, nom)
        elif self.rule == "null2":
            sel = self._null_rule_full(Xs, ys, mu, nom, D)
        else:
            sel, self.t_, self.q1_ = tstat_rule(mu, se, self.kappa)
        self.mu_, self.se_ = mu, se
        self.support_idx_ = np.sort(sel)
        self.ranking_ = np.argsort(-mu, kind="stable")
        return self

    def _null_rule_full(self, Xs, ys, mu, nom, D):
        """null2 (düzeltilmiş + ucuz): etiketler karıştırılır ama MESAFE MATRİSİ ve ÖLÇEKLER gerçek koşuyla AYNI kalır
        (alt-küme null'ının Önerme 8 kaynaklı ölçek uyuşmazlığı giderilir). Her b için en fazla null_features öznitelikte,
        n_rep_null permütasyonla Δ hesaplanır; mesafe parçaları bir kez kurulur ve paylaşılır."""
        rng = np.random.RandomState(self.random_state + 7)
        p = Xs.shape[1]
        parts = _dist_parts(Xs, "l1", nom)
        if self.kind == "CASPER-mu":
            scales = list(self.eps_)
        else:
            scales = list(self.eps_)
        g = GAMMAS["memT" if self.kind in ("CASPER-mu", "CASPER-muF") else "op"]
        null = []
        for b in range(self.n_null):
            yb = rng.permutation(ys)
            base = np.array([g(D, yb, e) for e in scales])
            for i in rng.choice(p, min(p, self.null_features), replace=False):
                for r in range(self.n_rep_null):
                    Dp = _perm_dist(parts, Xs, i, rng.permutation(Xs[:, i]), "l1", nom)
                    null.append(np.mean(base - np.array([g(Dp, yb, e) for e in scales])))
        null = np.array(null)
        self.null_ = null
        self.threshold_ = float(np.quantile(null, 1 - self.alpha))
        self.pvalues_ = np.array([(1 + (null >= v).sum()) / (1 + len(null)) for v in mu])
        if self.fdr is not None:
            pv = self.pvalues_; m = len(pv); o = np.argsort(pv)
            ok = np.where(pv[o] <= self.fdr * np.arange(1, m + 1) / m)[0]
            sel = np.sort(o[:ok.max() + 1]) if ok.size else np.array([], int)
        else:
            sel = np.where(mu > self.threshold_)[0]
        return sel if sel.size else np.array([int(np.argmax(mu))])

    def _null_rule(self, Xs, ys, mu, nom):
        """Etiket-permütasyon null'ı (PIMP benzeri; γ model gerektirmediği için ucuz).
        b=1..B için y karıştırılır, ölçekler/ε yeniden belirlenir ve rastgele ≤null_features öznitelikte μ̂^b hesaplanır.
        Havuzlanmış null dağılımının (1−α) çeyreği mutlak eşik; ayrıca öznitelik başına p-değeri raporlanır."""
        rng = np.random.RandomState(self.random_state + 7)
        p = Xs.shape[1]
        null = []
        for b in range(self.n_null):
            yb = rng.permutation(ys)
            cols = np.sort(rng.choice(p, min(p, self.null_features), replace=False))
            Xb = Xs[:, cols]
            nb = None if nom is None else nom[cols]
            Db = pairwise(Xb, "l1", nb)
            if self.kind == "CASPER-mu":
                e, gb = select_eps_mem(Db, yb)
                m = gamma_pfi_mc(Xb, yb, e, "memT", self.n_rep_null, rng, gamma_base=gb, nominal=nb)[0]
            else:
                # Gerçek veriyle AYNI ölçekler (ölçekler y'ye bağlı değil, yalnız X'e) — ama X alt kümesinde yeniden hesaplanır
                g = "memT" if self.kind == "CASPER-muF" else "op"
                m = gamma_pfi_filtration(Xb, yb, filtration_scales(Db), g, self.n_rep_null, rng, nominal=nb)[0]
            null.extend(m.tolist())
        null = np.array(null)
        self.null_ = null
        self.threshold_ = float(np.quantile(null, 1 - self.alpha))
        self.pvalues_ = np.array([(1 + (null >= v).sum()) / (1 + len(null)) for v in mu])
        sel = np.where(mu > self.threshold_)[0]
        return sel if sel.size else np.array([int(np.argmax(mu))])
