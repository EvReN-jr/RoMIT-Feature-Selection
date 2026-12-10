"""Makale B — CASPER-μF ile kalibre edilmiş null kuralları (ön kayıt: paperB/00_onkayit.md §2).

Ortak bileşenler: Jenks kodları (çağıran sağlar), L1 mesafe, tolerans topu T(x), ortalama kaba üyelik γ^μ,
filtrasyon ölçekleri (q = .02,.05,.10,.20,.30; tekrar eden ölçek hatası düzeltildi), N=30 permütasyon.
Kurallar:
  R0  null2 (Makale A referansı): tek-perm Δ, havuz, %95
  R1  eşlenmiş-havuz: null çekimi = N_null perm ortalaması (gözlenenle aynı ölçek), havuz, %95
  R2  standartlaştırılmış-havuz: z = μ̂/SE (gözlenen ve null'da aynı), havuz, %95
  R3  öznitelik başına permütasyon testi (B=49) + BH q
  R4  R3 + Besag–Clifford ardışık erken durdurma (h, B_max) + BH q
  R5  gölge öznitelik null'ı (gerçek etiketler), havuz, %95   R6  aynı havuz + BH q
  R7  tam marjinal permütasyon testi (H0_f: f ⟂ (X_-f, y)), Besag–Clifford h=10, r_max=999, BH q
Boş seçim: support_ = [] ve no_signal_ = True (geri dönüş yok).
"""
import os, sys
import numpy as np

R2CODE = os.path.join(os.path.dirname(__file__), "..", "..", "R2", "code")
sys.path.insert(0, os.path.abspath(R2CODE))
from casper_core import pairwise, _dist_parts, _perm_dist, stratified_subsample  # noqa: E402

QUANTILES = (0.02, 0.05, 0.10, 0.20, 0.30)


def filtration_scales(D, quantiles=QUANTILES):
    """ε_q = çift mesafelerin q-yüzdeliği. Tamsayı mesafelerde iki q aynı değere düşerse bir sonraki farklı
    mesafe değeri alınır (Makale A'daki set() ile ölçek düşürme hatası, S5)."""
    upper = D[np.triu_indices(D.shape[0], 1)]
    vals = np.unique(upper)
    out = []
    for q in quantiles:
        v = float(np.quantile(upper, q))
        if out and v <= out[-1]:
            nxt = vals[vals > out[-1]]
            if nxt.size == 0:
                break
            v = float(nxt[0])
        out.append(v)
    return out


def gamma_mu_scales(D, same, scales):
    """γ^μ_ε için ölçek vektörü. same = (y_i == y_j) bool matris."""
    out = np.empty(len(scales))
    for k, e in enumerate(scales):
        A = D <= e + 1e-12
        np.fill_diagonal(A, True)
        out[k] = ((A & same).sum(1) / A.sum(1)).mean()
    return out


class _Engine:
    """Bir eğitim alt örneği için mesafe parçalarını bir kez kurar; Δ̄_f(π) hesaplarını paylaşır."""

    def __init__(self, X, nominal=None):
        self.X = X
        self.nom = nominal
        self.parts = _dist_parts(X, "l1", nominal)
        self.D = self.parts["base"]
        self.scales = filtration_scales(self.D)

    def base(self, same):
        return gamma_mu_scales(self.D, same, self.scales)

    def drop(self, i, perm_vals, same, base):
        Dp = _perm_dist(self.parts, self.X, i, perm_vals, "l1", self.nom)
        return float(np.mean(base - gamma_mu_scales(Dp, same, self.scales)))

    def scores_dense(self, y, feats, n_rep, rng):
        """feats için (μ̂, SE) — her öznitelikte n_rep permütasyon (yoğun referans uygulama)."""
        same = y[:, None] == y[None, :]
        b = self.base(same)
        mu = np.empty(len(feats)); se = np.empty(len(feats))
        for j, i in enumerate(feats):
            d = np.array([self.drop(i, rng.permutation(self.X[:, i]), same, b) for _ in range(n_rep)])
            mu[j] = d.mean(); se[j] = d.std() / np.sqrt(n_rep)
        return mu, se

    def feature_eval(self, i, same, b, shell_max=0.20):
        """Öznitelik i için Δ̄_i(π) değerlendiricisi. Kabuk-artımlı TAM hesap (Önerme 3.6(iv)): i karıştırılınca
        yalnız D_{-i} ∈ (ε−Δ_i, ε] çiftlerinin tolerans durumu değişebilir; bu çiftler bir kez ayıklanır.
        Kabuk büyükse yoğun hesaba düşer. Sonuçlar yoğun sürümle birebir aynıdır (test_mfnull.py)."""
        X, D, m = self.X, self.D, self.X.shape[0]
        tol = 1e-12
        x = X[:, i]
        nomi = self.nom is not None and bool(self.nom[i])
        ci = (x[:, None] != x[None, :]).astype(float) if nomi else np.abs(x[:, None] - x[None, :])
        Dm = D - ci
        dmax = 1.0 if nomi else float(x.max() - x.min())
        sc = []
        for e in self.scales:
            fixed_in = Dm <= e - dmax + tol
            shell = (~fixed_in) & (Dm <= e + tol)
            if shell.sum() > shell_max * m * m:
                return lambda xp: self.drop(i, xp, same, b)
            r, c = np.nonzero(shell)
            sc.append((e, fixed_in.sum(1).astype(float), (fixed_in & same).sum(1).astype(float),
                       r, c, Dm[r, c], same[r, c]))

        def f(xp):
            g = np.empty(len(sc))
            for k, (e, den0, num0, r, c, dm, sm) in enumerate(sc):
                cc = (xp[r] != xp[c]).astype(float) if nomi else np.abs(xp[r] - xp[c])
                ins = dm + cc <= e + tol
                den = den0 + np.bincount(r[ins], minlength=m)
                num = num0 + np.bincount(r[ins & sm], minlength=m)
                g[k] = (num / den).mean()
            return float(np.mean(b - g))
        return f

    def scores(self, y, feats, n_rep, rng, shell_max=0.20, keep=False):
        """feats için (μ̂, SE); keep=True ise permütasyon düşüşleri de döner. RNG sırası yoğun sürümle aynı."""
        same = y[:, None] == y[None, :]
        b = self.base(same)
        mu = np.empty(len(feats)); se = np.empty(len(feats)); drops = []
        for j, i in enumerate(feats):
            f = self.feature_eval(i, same, b, shell_max)
            d = np.array([f(rng.permutation(self.X[:, i])) for _ in range(n_rep)])
            mu[j] = d.mean(); se[j] = d.std() / np.sqrt(n_rep)
            drops.append(d)
        return (mu, se, drops) if keep else (mu, se)

    def seq_test(self, y, feats, first, rng, h=10, rmax=999, shell_max=0.20):
        """Ardışık marjinal permütasyon testi (Besag–Clifford). H0_i: X_i ⟂ (X_{-i}, y).
        Aşım: Δ̄_i(π) ≤ 0, yani γ(X^{i←π}) ≥ γ(X). İlk permütasyonlar `first` (μ̂ ile ortak)."""
        same = y[:, None] == y[None, :]
        b = self.base(same)
        pv = np.empty(len(feats)); nperm = np.empty(len(feats), int)
        for j, i in enumerate(feats):
            d0 = first[j]
            exc = int((d0 <= 0).sum()); r = len(d0)
            if exc < h and r < rmax:
                f = self.feature_eval(i, same, b, shell_max)
                while exc < h and r < rmax:
                    exc += f(rng.permutation(self.X[:, i])) <= 0; r += 1
            pv[j] = exc / r if exc >= h else (1 + exc) / (1 + r)
            nperm[j] = r
        return pv, nperm


# ---------------------------------------------------------------- B5 (ikinci tur): top büyüklüğünü sabitleyen komşuluklar
def gamma_knn(D, same, quantiles=QUANTILES):
    """N1: k_q = ceil(q (n-1)) en yakın komşu + x; k'inci mesafedeki eşitlikler kesirli ağırlıkla (|T(x)| = k+1 tam)."""
    n = D.shape[0]; Do = D.astype(float).copy(); np.fill_diagonal(Do, np.inf)
    Ds = np.sort(Do, axis=1); S = same.copy(); np.fill_diagonal(S, False)
    out = np.empty(len(quantiles))
    for j, q in enumerate(quantiles):
        k = max(1, int(np.ceil(q * (n - 1))))
        r = Ds[:, k - 1][:, None]
        ins = Do < r - 1e-12; at = np.abs(Do - r) <= 1e-12
        cin, cat = ins.sum(1), at.sum(1)
        w = (k - cin) / np.maximum(cat, 1)
        num = 1 + (ins & S).sum(1) + w * (at & S).sum(1)
        out[j] = (num / (k + 1)).mean()
    return out


def gamma_adapt(D, same, quantiles=QUANTILES):
    """N2: ε_q bu verinin çift mesafelerinden; sınırdaki çiftler toplam oran tam q olacak şekilde ortak kesirli ağırlıkla."""
    n = D.shape[0]; iu = np.triu_indices(n, 1); up = D[iu]
    vals, cnt = np.unique(up, return_counts=True); cum = np.cumsum(cnt); M = up.size
    Do = D.astype(float); S = same.copy(); np.fill_diagonal(S, False)
    eye = np.eye(n, dtype=bool); out = np.empty(len(quantiles))
    for j, q in enumerate(quantiles):
        T = q * M; v = int(np.searchsorted(cum, T - 1e-9)); v = min(v, len(vals) - 1)
        below = cum[v - 1] if v > 0 else 0; w = (T - below) / cnt[v]; e = vals[v]
        ins = (Do < e - 1e-12) & ~eye; at = (np.abs(Do - e) <= 1e-12) & ~eye
        den = 1 + ins.sum(1) + w * at.sum(1); num = 1 + (ins & S).sum(1) + w * (at & S).sum(1)
        out[j] = (num / den).mean()
    return out


class _EngineB5(_Engine):
    """N1/N2: istatistik verinin sabit fonksiyonu; komşuluk her permütasyonda yeniden kurulur (yoğun hesap)."""

    def __init__(self, X, nominal=None, neigh="N1"):
        super().__init__(X, nominal)
        self.g = gamma_knn if neigh == "N1" else gamma_adapt

    def base(self, same):
        return self.g(self.D, same)

    def drop(self, i, perm_vals, same, base):
        Dp = _perm_dist(self.parts, self.X, i, perm_vals, "l1", self.nom)
        return float(np.mean(base - self.g(Dp, same)))

    def feature_eval(self, i, same, b, shell_max=0.20):
        return lambda xp: self.drop(i, xp, same, b)


class _EngineN2Fast(_EngineB5):
    """N2 kabuk-artımlı TAM hesap. f karıştırılınca her çift mesafesi en fazla Δ_f değişir; bu yüzden ε_q'nun yeni değeri
    [ε0−Δ, ε0+Δ] içindedir. D_{-f} < ε0−2Δ olan çiftler her zaman içeride, D_{-f} > ε0+Δ olanlar her zaman dışarıdadır.
    Yalnız kabuktaki çiftler yeniden değerlendirilir. Sonuç yoğun gamma_adapt ile birebir aynıdır (test_b5.py)."""

    def __init__(self, X, nominal=None):
        super().__init__(X, nominal, "N2")
        n = X.shape[0]; up = self.D[np.triu_indices(n, 1)]; self.M = up.size
        self.eps0 = []
        vals, cnt = np.unique(up, return_counts=True); cum = np.cumsum(cnt)
        for q in QUANTILES:
            v = min(int(np.searchsorted(cum, q * self.M - 1e-9)), len(vals) - 1); self.eps0.append(vals[v])

    def feature_eval(self, i, same, b, shell_max=0.35):
        X, D, m = self.X, self.D, self.X.shape[0]
        x = X[:, i]; nomi = self.nom is not None and bool(self.nom[i])
        ci = (x[:, None] != x[None, :]).astype(float) if nomi else np.abs(x[:, None] - x[None, :])
        Dm = D - ci; dmax = 1.0 if nomi else float(x.max() - x.min())
        S = same.copy(); np.fill_diagonal(S, False); eye = np.eye(m, dtype=bool)
        iu = np.triu_indices(m, 1); Dmu = Dm[iu]
        sc = []
        for e0 in self.eps0:
            lo, hi = e0 - 2 * dmax - 1e-9, e0 + dmax + 1e-9
            fixed = (Dm < lo) & ~eye; shell = (Dm >= lo) & (Dm <= hi) & ~eye
            if shell.sum() > shell_max * m * m:
                return lambda xp: self.drop(i, xp, same, b)
            r, c = np.nonzero(shell)
            su = (Dmu >= lo) & (Dmu <= hi); ru, cu = iu[0][su], iu[1][su]
            sc.append((fixed.sum(1).astype(float), (fixed & S).sum(1).astype(float), r, c, Dm[r, c], S[r, c],
                       int((Dmu < lo).sum()), ru, cu, Dmu[su]))

        def f(xp):
            g = np.empty(len(sc))
            for k, (q, (f0, fs0, r, c, dm, sm, nfix_u, ru, cu, dmu)) in enumerate(zip(QUANTILES, sc)):
                ccu = (xp[ru] != xp[cu]).astype(float) if nomi else np.abs(xp[ru] - xp[cu])
                du = dmu + ccu; T = q * self.M
                vals, cnt = np.unique(du, return_counts=True); cum = nfix_u + np.cumsum(cnt)
                v = min(int(np.searchsorted(cum, T - 1e-9)), len(vals) - 1)
                below = cum[v - 1] if v > 0 else nfix_u; w = (T - below) / cnt[v]; e = vals[v]
                cc = (xp[r] != xp[c]).astype(float) if nomi else np.abs(xp[r] - xp[c]); d = dm + cc
                ins = d < e - 1e-12; at = np.abs(d - e) <= 1e-12
                den = 1 + f0 + np.bincount(r[ins], minlength=m) + w * np.bincount(r[at], minlength=m)
                num = 1 + fs0 + np.bincount(r[ins & sm], minlength=m) + w * np.bincount(r[at & sm], minlength=m)
                g[k] = (num / den).mean()
            return float(np.mean(b - g))
        return f


class _EngineN1Fast(_EngineB5):
    """N1 TAM hesap, tamsayı mesafe histogramıyla (Jenks kodları ve nominal 0/1 terimler tamsayıdır).
    f karıştırılınca D = D_{-f} + c_f ve 0 ≤ c_f ≤ Δ_f. x'in k'inci komşu mesafesi en fazla a_x + Δ_f'dir
    (a_x: D_{-f} satırındaki k_max'inci değer). Bu yüzden D_{-f} > cap = max_x a_x + Δ_f olan çiftler hiçbir zaman
    içeride ya da sınırda olamaz ve atlanır. Kalan çiftlerde satır başına mesafe histogramı ve birikimli toplam,
    k'inci değeri, içeride/sınırda sayıları ve aynı sınıf sayılarını sıralamasız verir. Sonuç yoğun gamma_knn ile
    birebir aynıdır (test_b5.py). Kodlar tamsayı değilse yoğun hesaba düşer."""

    def __init__(self, X, nominal=None):
        super().__init__(X, nominal, "N1")
        self.n = X.shape[0]
        self.ks = [max(1, int(np.ceil(q * (self.n - 1)))) for q in QUANTILES]
        self.integer = bool(np.all(X == np.rint(X)))

    def _prep(self, Dm, dmax, same):
        n = self.n; Do = Dm.copy(); np.fill_diagonal(Do, np.inf)
        a = np.partition(Do, self.ks[-1] - 1, axis=1)[:, self.ks[-1] - 1]
        cap = int(np.rint(a.max() + dmax))
        keep = Do <= cap; r, c = np.nonzero(keep)
        return r, c, np.rint(Dm[r, c]).astype(np.int64), same[r, c], cap

    def _gamma(self, r, d, sm, cap):
        n, B = self.n, cap + 2
        idx = r * B + np.minimum(d, cap + 1)
        H = np.bincount(idx, minlength=n * B).reshape(n, B); HS = np.bincount(idx[sm], minlength=n * B).reshape(n, B)
        C, CS = np.cumsum(H, 1), np.cumsum(HS, 1); ar = np.arange(n); out = np.empty(len(self.ks))
        for j, k in enumerate(self.ks):
            v = (C < k).sum(1); pv = np.maximum(v - 1, 0)
            cin = np.where(v > 0, C[ar, pv], 0); sin = np.where(v > 0, CS[ar, pv], 0)
            w = (k - cin) / H[ar, v]
            out[j] = ((1 + sin + w * HS[ar, v]) / (k + 1)).mean()
        return out

    def base(self, same):
        if not self.integer:
            return super().base(same)
        r, c, d, sm, cap = self._prep(self.D, 0.0, same)
        return self._gamma(r, d, sm, cap)

    def feature_eval(self, i, same, b, shell_max=0.20):
        if not self.integer:
            return lambda xp: self.drop(i, xp, same, b)
        X, D = self.X, self.D
        x = X[:, i]; nomi = self.nom is not None and bool(self.nom[i])
        ci = (x[:, None] != x[None, :]).astype(float) if nomi else np.abs(x[:, None] - x[None, :])
        dmax = 1.0 if nomi else float(x.max() - x.min())
        r, c, dm, sm, cap = self._prep(D - ci, dmax, same)

        def f(xp):
            xi = np.rint(xp).astype(np.int64)
            cc = (xi[r] != xi[c]).astype(np.int64) if nomi else np.abs(xi[r] - xi[c])
            return float(np.mean(b - self._gamma(r, dm + cc, sm, cap)))
        return f


def _bh(p, q):
    m = len(p); o = np.argsort(p)
    ok = np.where(p[o] <= q * np.arange(1, m + 1) / m)[0]
    return np.sort(o[:ok.max() + 1]) if ok.size else np.array([], int)


class MuFNull:
    def __init__(self, rule="R4", n_rep=30, max_n=3000, random_state=42, nominal=None, alpha=0.05, q=0.10,
                 B=10, null_features=10, n_rep_null=None, B_perm=49, h=5, B_max=99, h7=10, rmax7=999, neigh="N0"):
        self.rule, self.n_rep, self.max_n, self.rs, self.nominal = rule, n_rep, max_n, random_state, nominal
        self.alpha, self.q, self.B, self.null_features = alpha, q, B, null_features
        self.n_rep_null = n_rep_null
        self.B_perm, self.h, self.B_max = B_perm, h, B_max
        self.h7, self.rmax7 = h7, rmax7
        self.neigh = neigh

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        sub = stratified_subsample(y.astype(float), self.max_n, self.rs)
        Xs, ys = X[sub], y[sub]
        nom = None if self.nominal is None else np.asarray(self.nominal, bool)
        E = {"N0": _Engine, "N1": _EngineN1Fast, "N2": _EngineN2Fast}[self.neigh](Xs, nom)
        p = Xs.shape[1]
        rng = np.random.RandomState(self.rs)
        mu, se, drops = E.scores(ys, range(p), self.n_rep, rng, keep=True)
        self.mu_, self.se_, self.scales_ = mu, se, E.scales
        self.ranking_ = np.argsort(-mu, kind="stable")
        nrng = np.random.RandomState(self.rs + 7 + 1000 * getattr(self, 'rs_null_offset', 0))
        r = self.rule
        if r in ("R0f", "R0k"):
            # bütün öznitelikler üzerinden null2 çekimleri; R0k: bin aralığı (Δ_f) grubuna göre eşik
            rng_f = np.array([1.0 if (nom is not None and nom[i]) else float(Xs[:, i].max() - Xs[:, i].min()) for i in range(p)])
            draws, grp = [], []
            for b_ in range(self.B):
                yb = nrng.permutation(ys)
                same = yb[:, None] == yb[None, :]
                base = E.base(same)
                for i in range(p):
                    f = E.feature_eval(i, same, base)
                    for _ in range(5):
                        draws.append(f(nrng.permutation(Xs[:, i]))); grp.append(rng_f[i])
            draws, grp = np.asarray(draws), np.asarray(grp)
            self.null_ = draws
            pooled = float(np.quantile(draws, 1 - self.alpha))
            thr = np.full(p, pooled)
            if r == "R0k":
                for g in np.unique(rng_f):
                    dg = draws[grp == g]
                    if dg.size >= 50:
                        thr[rng_f == g] = np.quantile(dg, 1 - self.alpha)
            self.threshold_ = thr
            sel = np.where(mu > thr)[0]
            self.pvalues_ = np.array([(1 + (draws >= v).sum()) / (1 + len(draws)) for v in mu])
        elif r in ("R0", "R1", "R2"):
            nrep = {"R0": 1, "R1": self.n_rep, "R2": self.n_rep}[r] if self.n_rep_null is None else self.n_rep_null
            if r == "R0" and self.n_rep_null is None:
                nrep = 5
            null = []
            for b in range(self.B):
                yb = nrng.permutation(ys)
                same = yb[:, None] == yb[None, :]
                base = E.base(same)
                for i in nrng.choice(p, min(p, self.null_features), replace=False):
                    d = np.array([E.drop(i, nrng.permutation(Xs[:, i]), same, base) for _ in range(nrep)])
                    if r == "R0":
                        null.extend(d.tolist())
                    elif r == "R1":
                        null.append(d.mean())
                    else:
                        null.append(d.mean() / max(d.std() / np.sqrt(nrep), 1e-12))
            null = np.asarray(null); self.null_ = null
            stat = mu / np.maximum(se, 1e-12) if r == "R2" else mu
            self.threshold_ = float(np.quantile(null, 1 - self.alpha))
            sel = np.where(stat > self.threshold_)[0]
            self.pvalues_ = np.array([(1 + (null >= v).sum()) / (1 + len(null)) for v in stat])
        elif r == "R3":
            exceed = np.zeros(p)
            for b in range(self.B_perm):
                yb = nrng.permutation(ys)
                mb, _ = E.scores(yb, range(p), self.n_rep, nrng)
                exceed += mb >= mu
            self.pvalues_ = (1 + exceed) / (1 + self.B_perm)
            self.n_perm_ = np.full(p, self.B_perm)
            sel = _bh(self.pvalues_, self.q)
        elif r == "R4":
            exceed = np.zeros(p); nperm = np.zeros(p, int); active = np.ones(p, bool)
            for b in range(self.B_max):
                if not active.any():
                    break
                yb = nrng.permutation(ys)
                idx = np.where(active)[0]
                mb, _ = E.scores(yb, idx, self.n_rep, nrng)
                exceed[idx] += mb >= mu[idx]; nperm[idx] += 1
                active[idx[exceed[idx] >= self.h]] = False
            pv = np.where(exceed >= self.h, exceed / np.maximum(nperm, 1), (1 + exceed) / (1 + nperm))
            self.pvalues_, self.n_perm_ = pv, nperm
            sel = _bh(pv, self.q)
        elif r == "R7":
            pv, nperm = E.seq_test(ys, range(p), drops, nrng, h=self.h7, rmax=self.rmax7)
            self.pvalues_, self.n_perm_ = pv, nperm
            sel = _bh(pv, self.q)
        elif r in ("R5", "R6"):
            # gölge öznitelik null'ı: gerçek etiketler, gerçek sinyal yapısı içinde aynı marjinalli saf gürültü sütunu
            from casper_core import _col_dist
            same = ys[:, None] == ys[None, :]
            null = []
            for b in range(self.B):
                for i in nrng.choice(p, min(p, self.null_features), replace=False):
                    sh = nrng.permutation(Xs[:, i])
                    nom_i = None if nom is None else bool(nom[i])
                    D1 = E.D + _col_dist(sh, "l1", nom_i)
                    base = gamma_mu_scales(D1, same, E.scales)
                    d = []
                    for _ in range(self.n_rep):
                        Dp = E.D + _col_dist(nrng.permutation(sh), "l1", nom_i)
                        d.append(np.mean(base - gamma_mu_scales(Dp, same, E.scales)))
                    null.append(np.mean(d))
            null = np.asarray(null); self.null_ = null
            self.threshold_ = float(np.quantile(null, 1 - self.alpha))
            self.pvalues_ = np.array([(1 + (null >= v).sum()) / (1 + len(null)) for v in mu])
            sel = np.where(mu > self.threshold_)[0] if r == "R5" else _bh(self.pvalues_, self.q)
        else:
            raise ValueError(r)
        self.support_idx_ = np.sort(sel).astype(int)
        self.no_signal_ = self.support_idx_.size == 0
        return self
