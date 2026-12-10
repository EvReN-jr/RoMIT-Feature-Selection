"""Sentetik veri: geliştirme aileleri b1_dev.make'ten; test setine özgü iki yeni aile (ön kayıt §5):
  corrblocks : 4 blok × 10 öznitelik, blok içi korelasyon 0.8; her bloktan 1 öznitelik bilgili, kalan p−40 bağımsız gürültü
               (marjinal null'ın sınırı: bilgili özniteliğin blok komşuları y'den koşullu bağımsız ama korelasyonlu → 'yanlış' sayılır)
  heteroscale: 5 bilgili öznitelik farklı ölçek/çarpıklıkta (lognormal, üstel, ikili, 3-düzeyli, normal), p−5 gürültü
Test tohumları: 100–104 (yalnız tasarım dondurulduktan sonra bir kez)."""
import numpy as np
import b1_dev


def make(family, p, seed, n=600):
    if family in ("blocksig", "manyclass"):
        return make_b5(family, p, seed, n)
    if family not in ("corrblocks", "heteroscale"):
        return b1_dev.make(family, p, seed, n)
    rng = np.random.RandomState(seed)
    if family == "corrblocks":
        X = rng.normal(size=(n, p))
        for b in range(4):
            z = rng.normal(size=n)
            for j in range(10):
                X[:, 10 * b + j] = 0.8 * z + 0.6 * rng.normal(size=n)
        inf = [0, 10, 20, 30]
        lin = X[:, inf] @ np.array([1.0, -1.0, 0.8, -0.8])
        y = (lin + rng.normal(0, 0.7, n) > 0).astype(int)
        truth = np.zeros(p); truth[inf] = 1
    else:
        X = rng.normal(size=(n, p))
        X[:, 0] = rng.lognormal(0, 1, n)
        X[:, 1] = rng.exponential(1, n)
        X[:, 2] = rng.randint(0, 2, n)
        X[:, 3] = rng.randint(0, 3, n)
        lin = 0.8 * np.log(X[:, 0]) - 0.8 * (X[:, 1] - 1) + 0.9 * (X[:, 2] - .5) * 2 + 0.6 * (X[:, 3] - 1) + 0.7 * X[:, 4]
        y = (lin + rng.normal(0, 0.8, n) > 0).astype(int)
        truth = np.r_[np.ones(5), np.zeros(p - 5)]
    perm = np.random.RandomState(1000 + seed).permutation(n)
    return X[perm], y[perm], truth


def make_b5(family, p, seed, n):
    """B5 geliştirme aileleri (ön kayıt 12 Kasım, ikinci tur).
    blocksig : 4 blok × 5 öznitelik, X = 0.8 z_b + 0.6 e; y = 1[z_1 − z_2 + N(0, 0.7) > 0]; ilk iki bloğun 10 üyesi bilgili.
    manyclass: 6 sınıf; gizil z ∈ R^3 = merkez_c + 0.8 N(0, I); 3 blok × 3 öznitelik, X = √0.7 z_b + √0.3 e; ilk 9 bilgili."""
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, p))
    if family == "blocksig":
        Z = rng.normal(size=(n, 4))
        for b in range(4):
            for j in range(5):
                X[:, 5 * b + j] = 0.8 * Z[:, b] + 0.6 * rng.normal(size=n)
        y = (Z[:, 0] - Z[:, 1] + rng.normal(0, 0.7, n) > 0).astype(int)
        truth = np.zeros(p); truth[:10] = 1
    else:
        C = rng.normal(0, 1.5, (6, 3)); y = rng.randint(0, 6, n); Z = C[y] + 0.8 * rng.normal(size=(n, 3))
        for b in range(3):
            for j in range(3):
                X[:, 3 * b + j] = np.sqrt(0.7) * Z[:, b] + np.sqrt(0.3) * rng.normal(size=n)
        truth = np.zeros(p); truth[:9] = 1
    perm = np.random.RandomState(1000 + seed).permutation(n)
    return X[perm], y[perm], truth


def b5_dev_tasks(seeds=range(5)):
    T = b1_dev.tasks(seeds)
    for s in seeds:
        T += [("blocksig", p, 600, s) for p in (20, 60)] + [("manyclass", p, 900, s) for p in (20, 60)]
    return T


def b5_test_tasks(seeds=range(200, 205)):
    T = test_tasks(seeds)
    for s in seeds:
        T += [("blocksig", p, 600, s) for p in (20, 60)] + [("manyclass", p, 900, s) for p in (20, 60)]
    return T


def test_tasks(seeds=range(100, 105)):
    T = []
    for s in seeds:
        for f in ("linear", "xor", "redundant"):
            T += [(f, p, 600, s) for p in (10, 50, 200)]
        T += [("sonarlike", 60, 200, s), ("manyweak", 100, 400, s)]
        T += [("multiclass", p, 600, s) for p in (20, 100)]
        T += [("noise", p, n, s) for p in (10, 50, 200) for n in (200, 600)]
        T += [("corrblocks", p, 600, s) for p in (50, 200)]
        T += [("heteroscale", p, 600, s) for p in (20, 100)]
    return T
