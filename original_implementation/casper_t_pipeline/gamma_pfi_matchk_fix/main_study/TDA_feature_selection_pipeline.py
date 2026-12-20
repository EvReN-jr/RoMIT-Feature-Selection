# -*- coding: utf-8 -*-
"""
Unified, Leakage-Free Feature Selection Comparison Pipeline (Nested CV)
========================================================================
V1  : Kaba Küme (Rough Set) tabanlı özellik seçimi - H_labeled'sız
V2  : Kaba Küme + H_labeled (Topolojik Metrik)
CLS : 9 Klasik yöntem (ANOVA, MI, LASSO, RF, GBM, RFE, SHAP, ReliefF, Standard-PFI)

METODOLOJİK DEĞİŞİKLİK (Q1 revizyonu):
Önceki sürümde Jenks binning, epsilon taraması, Gamma-PFI/kararlılık skoru ve
klasik yöntemler TÜM veri seti üzerinde bir kez hesaplanıyor, train/test ayrımı
yalnızca nihai sınıflandırıcı değerlendirmesine uygulanıyordu (özellik seçimi
sızıntısı). Bu sürümde her şey bir RepeatedStratifiedKFold DIŞ döngüsü içinde,
yalnızca o katın TRAIN kısmı üzerinde yeniden hesaplanır; TEST katı yalnızca
train'de seçilmiş öznitelik alt kümesi ve train'de fit edilmiş dönüştürücülerle
değerlendirilir. Bkz. thesis_v1/revize_1.txt Major #2.

Çıktılar:
  results/per_dataset/{ds}_TopologicalResults.xlsx  - her dataset için
  results/master/MASTER_*.xlsx
"""

import os
import math
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wilcoxon, spearmanr, friedmanchisquare
from sklearn.cluster import KMeans
from sklearn.feature_selection import f_classif, mutual_info_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder
from skrebate import ReliefF
import shap
import scikit_posthocs as sp

from yz_algorithms import train_models_given_split

warnings.filterwarnings('ignore')

# =============================================================================
# SECTION 1 - KONFIGURASYON
# =============================================================================

# Veri setleri: isim -> (dosya, hedef_kolon_adi)  None = otomatik tespit
DATASETS = {
    "cyron":     ("cyrondata3_READY_FOR_RS.xlsx",     None),
    "diabet":    ("diabetdata3_READY_FOR_RS.xlsx",    None),
    "kanser":    ("kansersondata3_READY_FOR_RS.xlsx", None),
    "parkinson": ("parkinsondata3_READY_FOR_RS.xlsx", None),
    "sonar":     ("sonar_READY_FOR_RS.xlsx",          None),
    "magic1k":   ("magic1k_READY_FOR_RS.xlsx",       "target"),  # ana calisma n=1000 alt orneklem
}

TARGET_CANDIDATES = [
    'label', 'target', 'Target', 'Class', 'class',
    'Result_of_Treatment', 'status', 'Risk_Class',
]

EXCLUDE_COLS = ['id', 'ID', 'Unnamed: 0', 'index', 'patient_id', 'name']

N_REP        = 30     # Gamma-PFI permutasyon tekrar sayisi
N_EPS_PTS    = 25     # Epsilon tarama nokta sayisi
N_SPLITS_OUTER   = 5  # Nested CV: dis fold sayisi
N_REPEATS_OUTER  = 2  # Nested CV: tekrar sayisi (toplam 10 dis kat)
RANDOM_STATE = 42

# O(n^2) topolojik hesaplar (Gamma/tolerans iliskisi, ReliefF) buyuk veri
# setlerinde (ozellikle magic, n~19000) hesaplanamaz hale gelir. Bu nedenle
# YALNIZCA bu hesaplar icin, sinif oranlarini koruyan bir alt ornekleme
# uygulanir. Asagi akis siniflandirici degerlendirmesi (train_models_given_split)
# bu kisitlamaya tabi degildir (ayri bir sinir, MAX_N_CLASSIFIER_TRAIN).
MAX_N_TOPOLOGICAL   = 3000
MAX_N_CLASSIFIER_TRAIN = 4000  # SVC (rbf) gibi O(n^2-n^3) modeller icin ust sinir
RELIEF_N_NEIGHBORS  = 50
N_REP_STD_PFI       = 20

JENKS_GVF   = 0.80  # Hedef GVF
JENKS_BINS  = 7     # Maksimum bin sayisi

_ROOT       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(_ROOT, 'data')
PER_DS_DIR  = os.path.join(_ROOT, 'results', 'per_dataset')
MASTER_DIR  = os.path.join(_ROOT, 'results', 'master')

CLASSICAL_SCORE_COLS = [
    'ANOVA_Score', 'MI_Score', 'LASSO_Score', 'RF_Score', 'GB_Score',
    'RFE_Score', 'SHAP_Score', 'ReliefF_Score', 'StdPFI_Score',
]


# =============================================================================
# SECTION 2 - YARDIMCI FONKSIYONLAR
# =============================================================================

def _detect_target(df, hint=None):
    if hint and hint in df.columns:
        return hint
    for c in TARGET_CANDIDATES:
        if c in df.columns:
            return c
    return df.columns[-1]


def _is_categorical(series):
    """Obje, bool veya binary integer -> kategorik (binning'e dahil etme)."""
    if series.dtype == object or series.dtype == bool:
        return True
    if pd.api.types.is_integer_dtype(series) and series.nunique() <= 2:
        return True
    return False


def _load_dataset(filename, target_hint=None):
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_excel(path) if filename.endswith(('xlsx', 'xls')) else pd.read_csv(path)

    drop = [c for c in EXCLUDE_COLS if c in df.columns]
    df = df.drop(columns=drop)

    target = _detect_target(df, target_hint)

    if not pd.api.types.is_numeric_dtype(df[target]):
        le = LabelEncoder()
        df[target] = le.fit_transform(df[target].astype(str))

    return df, target


def _get_eps_range(X, n_points=N_EPS_PTS):
    """Veri dagilimina dayali epsilon degerleri (5. - 95. yuzdelik)."""
    d = cdist(X, X, 'cityblock')
    upper = d[np.triu_indices(len(X), 1)]
    candidates = np.unique(
        np.round(np.percentile(upper, np.linspace(5, 95, n_points))).astype(int)
    )
    return sorted([int(e) for e in candidates if e > 0])


def _compute_metrics(X, y, eps):
    """Verilen epsilon icin Gamma (alt yaklasim dogrulugu) ve H_labeled hesaplar."""
    n = len(y)
    d_mat = cdist(X, X, 'cityblock')
    adj = d_mat <= eps

    adj_no_diag = adj.copy()
    np.fill_diagonal(adj_no_diag, False)

    same_class = (y[:, None] == y[None, :])
    intra = int((adj_no_diag & same_class).sum())
    total = int(adj_no_diag.sum())
    h_labeled = intra / (total + 1e-9)

    adj_with_diag = adj.copy()
    np.fill_diagonal(adj_with_diag, True)

    nr = _neighborhood_closure(adj_with_diag)
    lower_mask = np.all((~nr) | same_class, axis=1)
    gamma = lower_mask.sum() / n

    return float(gamma), float(h_labeled)


def _neighborhood_closure(adj_with_diag):
    """
    nr[i,j] = True iff EVERY tolerance-neighbour k of i (adj_with_diag[i,k])
    is also a neighbour of j (adj_with_diag[k,j]).

    Orijinal implementasyon bunu n uzunlugunda bir Python for-donguisu ile
    hesapliyordu (her satirda O(n) numpy islemi -> toplamda O(n^2) is ama
    buyuk Python-seviyesi sabit maliyetle). Bu, n=3000'e kadar alt orneklenen
    buyuk veri setlerinde (ozellikle magic) darboğaz olusturuyordu.

    Matematiksel esdegerlik: nr[i,j]'nin DEGILi ("bad"), "k var oyle ki
    adj[i,k]=True VE adj[k,j]=False" onermesidir - bu tam olarak
    (adj_with_diag @ (~adj_with_diag))[i,j] > 0 boolean matris carpimidir.
    BLAS destekli float32 matris carpimi kullanarak Python dongusu tamamen
    ortadan kaldirilir (dogrulugu birim testle teyit edildi).
    """
    A = adj_with_diag.astype(np.float32)
    not_nr = (A @ (~adj_with_diag).astype(np.float32)) > 0.5
    return ~not_nr


def _compute_gamma_from_dmat(d_mat, y, eps):
    n = len(y)
    adj_with_diag = (d_mat <= eps)
    np.fill_diagonal(adj_with_diag, True)

    same_class = (y[:, None] == y[None, :])
    nr = _neighborhood_closure(adj_with_diag)

    lower_mask = np.all((~nr) | same_class, axis=1)
    return lower_mask.sum() / n


def _compute_h_from_dmat(d_mat, y, eps):
    adj_no_diag = (d_mat <= eps)
    np.fill_diagonal(adj_no_diag, False)
    same_class = (y[:, None] == y[None, :])
    intra = int((adj_no_diag & same_class).sum())
    total = int(adj_no_diag.sum())
    return intra / (total + 1e-9)


def _stratified_subsample(X, y, max_n, random_state=RANDOM_STATE):
    """
    n > max_n ise sinif oranlarini koruyarak alt orneklem indeksi doner.
    Yalnizca O(n^2) topolojik/ReliefF hesaplari icin kullanilir - asagi akis
    siniflandirici egitimi/degerlendirmesi bundan ETKILENMEZ.
    """
    n = len(y)
    if n <= max_n:
        return np.arange(n)
    rng = np.random.RandomState(random_state)
    frac = max_n / n
    idx_parts = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        take = max(1, int(round(len(cls_idx) * frac)))
        take = min(take, len(cls_idx))
        idx_parts.append(rng.choice(cls_idx, size=take, replace=False))
    return np.sort(np.concatenate(idx_parts))


def _quartile_or_positive_select(ranking_df, score_col):
    """
    Algoritma 1 - Stage 7 (Feature Elimination Mechanism) kuralinin kod
    karsiligi (onceki surumde yalnizca makale metninde/pseudocode'da vardi,
    hicbir script'te hesaplanmiyordu - bkz. revize_1.txt Major #7).

    Tum skorlar pozitifse: ilk ceyrek (Q1) ustu secilir.
    Aksi halde: yalnizca S>0 olanlar secilir.
    """
    scores = ranking_df[score_col].values.astype(float)
    if np.all(scores > 0):
        threshold = float(np.percentile(scores, 25))
        mask = ranking_df[score_col] > threshold
        mode = 'quartile_Q1'
    else:
        threshold = 0.0
        mask = ranking_df[score_col] > 0
        mode = 'strict_positive'

    selected = ranking_df.loc[mask, 'Feature'].tolist()
    if not selected:
        # Guvenlik agi: bos kume donmesin (en yuksek skorlu 1 ozellik alinir).
        selected = ranking_df.sort_values(score_col, ascending=False)['Feature'].iloc[:1].tolist()
    return selected, threshold, mode


def _median_select(ranking_df, score_col):
    """Q1 kuralina duyarlilik karsilastirmasi icin: medyan-ustu esik."""
    threshold = float(ranking_df[score_col].median())
    mask = ranking_df[score_col] > threshold
    selected = ranking_df.loc[mask, 'Feature'].tolist()
    if not selected:
        selected = ranking_df.sort_values(score_col, ascending=False)['Feature'].iloc[:1].tolist()
    return selected, threshold, 'median'


# =============================================================================
# SECTION 2b - Faz 2 adaylari (plan: groovy-nibbling-summit.md)
# =============================================================================
# Tani (Faz 1) bulgusu: V1_final, ayni K'daki klasik yontemlerin NEREDEYSE
# HEPSINE 5/6 veri setinde kaybediyor (equal-K karsilastirmasi) ve V1
# siralamasinin klasik yontemlerle Spearman korelasyonu 4/6 veri setinde
# ~0.05-0.12 (neredeyse gurultu). Bu, sorunun oncelikle ESIK degil SIRALAMA
# kalitesi oldugunu gosteriyor -- bu yuzden C (hibrit siralama) en yuksek
# oncelikli aday; A ve B yine de karsilastirma icin uygulaniyor.

def _tstat_select(ranking_df, score_col='Delta_Gamma', sem_col='SEM_Gamma', kappa=1.5):
    """
    Kararlilik-farkindali secim kurali (eq:v3_selection, explain-rough-only.tex,
    'Stability-Aware Feature Selection' bolumu) -- teoride tanimli ama hicbir
    pipeline dosyasinda kodlanmamisti (grep ile dogrulandi). Q1'in ustunde
    olmak yetmez; esigi en az kappa standart hata (SEM_f = sigma_f/sqrt(N))
    kadar asmasi gerekir. Not: kural Stability'ye degil Delta_Gamma'ya
    uygulaniyor -- Stability zaten bir S/N orani, kendi SEM'i kapali formda
    tanimli degil (dokumanin biraktigi bir belirsizligin somutlastirilmasi).
    """
    scores = ranking_df[score_col].values.astype(float)
    sems = ranking_df[sem_col].values.astype(float)
    q1 = float(np.percentile(scores, 25))
    t = (scores - q1) / (sems + 1e-9)
    mask = t > kappa
    selected = ranking_df.loc[mask, 'Feature'].tolist()
    if not selected:
        selected = ranking_df.sort_values(score_col, ascending=False)['Feature'].iloc[:1].tolist()
    return selected, q1, f'tstat_kappa{kappa}'


def _fixed_floor_select(ranking_df, score_col, floor_fraction, p_total):
    """
    Mevcut Q1/strict-positive kurali + tek bir a-priori taban (floor_fraction).
    V2 nested-eps'teki _select_with_floor ile ayni fikir, ama pahali 25x4
    ic-CV grid aramasi OLMADAN -- eps* hala icsel (Gamma-only) kriterle
    seciliyor, yalnizca eleme agresifligi yumusatiliyor. Bu, V2 nested-eps'in
    birbirine karistirdigi iki degiskeni (eps secimi vs eleme agresifligi)
    ayirmak icin.
    """
    selected, threshold, mode = _quartile_or_positive_select(ranking_df, score_col)
    floor_k = max(2, math.ceil(floor_fraction * p_total))
    if len(selected) < floor_k:
        selected = ranking_df.sort_values(score_col, ascending=False)['Feature'].iloc[:floor_k].tolist()
        mode = mode + '+floor'
    return selected, threshold, mode


def _hybrid_select(v1_ranking, cls_ranking, score_col='Stability'):
    """
    Gamma-PFI (topolojik) skorunu klasik yontem konsensusuyla (Classical_Mean_Rank,
    ClassicalMethods.run() -- zaten her fold train'de hesaplaniyor) birlestiren
    hibrit siralama. Her ikisi de z-skorlanip toplanir, Q1 kurali birlesik skora
    uygulanir. SEFFAFLIK SARTI (plan Faz 2 - C): bu, saf V1_final'in YERINE
    degil YANINDA raporlanir; makalenin 'topolojik yontem' iddiasini sulandirma
    riski acikca belirtilir.
    """
    merged = v1_ranking[['Feature', score_col]].merge(
        cls_ranking[['Feature', 'Classical_Mean_Rank']], on='Feature'
    )
    topo = merged[score_col].astype(float)
    cls_rank = merged['Classical_Mean_Rank'].astype(float)
    z_topo = (topo - topo.mean()) / (topo.std(ddof=0) + 1e-9)
    # Classical_Mean_Rank: dusuk = daha onemli -> isareti ters cevir (yuksek=onemli).
    z_cls = -(cls_rank - cls_rank.mean()) / (cls_rank.std(ddof=0) + 1e-9)
    merged = merged.copy()
    merged['Hybrid_Score'] = z_topo + z_cls
    selected, threshold, mode = _quartile_or_positive_select(merged, 'Hybrid_Score')
    return selected, threshold, mode


def _gamma_retention(X_sub, features, selected, y_sub, eps):
    """
    Gozetimsiz, PCA'nin 'aciklanan varyans orani'na benzer bir alt-kume kalite
    skoru: secilen ozellik alt kumesinin KENDI L1/tolerans yapisiyla hesaplanan
    gamma dogrulugu, tam ozellik uzayindaki gamma_base'e (V1.gamma_base) oraniyla
    -- downstream siniflandirici sonucuna hic bakmadan, saf topoloji icinden
    "secilen ozellikler orijinal yapinin ne kadarini koruyor" sorusuna cevap
    verir. Kullanicinin sorusuna karsilik (Faz 2 eklentisi, plan groovy-nibbling-summit.md).
    """
    idx = [features.index(f) for f in selected if f in features]
    if not idx:
        return np.nan
    X_selected = X_sub[:, idx]
    d_sub = cdist(X_selected, X_selected, 'cityblock')
    return _compute_gamma_from_dmat(d_sub, y_sub, eps)


# =============================================================================
# SECTION 3 - AutoJenksDiscretizer (fit/transform ayrimi - sizinti fix'i)
# =============================================================================

class AutoJenksDiscretizer:
    """
    KMeans tabanli Jenks binning. GVF hedefine ulasana kadar k artirir.
    fit() SADECE train verisiyle cagrilir; transform() bin merkezlerini
    train'den miras alarak train VE test'e ayni sekilde uygulanir (nested-CV
    sizinti fix'i - onceki surumde fit_transform tek adimda ve tum veri
    uzerinde yapiliyordu).
    """

    def __init__(self, target_gvf=JENKS_GVF, max_bins=JENKS_BINS, random_state=RANDOM_STATE):
        self.target_gvf = target_gvf
        self.max_bins = max_bins
        self.random_state = random_state
        self.column_mode_ = {}     # col -> 'continuous' | 'categorical'
        self.column_centers_ = {}  # col -> sorted np.array (continuous only)
        self.column_k_ = {}
        self.column_gvf_ = {}

    @staticmethod
    def _gvf(X_flat, labels, centers):
        mean = X_flat.mean()
        sdam = ((X_flat - mean) ** 2).sum()
        if sdam == 0:
            return 1.0
        sdcm = sum(((X_flat[labels == i] - c) ** 2).sum() for i, c in enumerate(centers))
        return (sdam - sdcm) / sdam

    def fit(self, X_df):
        for col in X_df.columns:
            ser = X_df[col]
            if _is_categorical(ser):
                self.column_mode_[col] = 'categorical'
                self.column_k_[col] = int(ser.nunique())
                continue

            X_col = ser.values.reshape(-1, 1).astype(float)
            unique_vals = np.unique(X_col)
            if len(unique_vals) <= 2:
                self.column_mode_[col] = 'categorical'
                self.column_k_[col] = len(unique_vals)
                continue

            best_centers, optimal_k, best_gvf = unique_vals[:1], 1, 1.0
            for k in range(2, min(self.max_bins + 1, len(unique_vals))):
                km = KMeans(n_clusters=k, random_state=self.random_state, n_init=5)
                lbls = km.fit_predict(X_col)
                ctrs = km.cluster_centers_.flatten()
                gvf = self._gvf(X_col.flatten(), lbls, ctrs)
                best_centers, optimal_k, best_gvf = ctrs, k, gvf
                if gvf >= self.target_gvf:
                    break

            self.column_mode_[col] = 'continuous'
            self.column_centers_[col] = np.sort(best_centers)
            self.column_k_[col] = optimal_k
            self.column_gvf_[col] = float(best_gvf)
        return self

    def transform(self, X_df):
        res = X_df.copy()
        for col in res.columns:
            if self.column_mode_.get(col) != 'continuous':
                continue
            centers = self.column_centers_[col]
            vals = res[col].values.reshape(-1, 1).astype(float)
            dists = np.abs(vals - centers.reshape(1, -1))
            labels = dists.argmin(axis=1)
            res[col] = labels + 1
        return res

    def fit_transform(self, X_df):
        return self.fit(X_df).transform(X_df)


# =============================================================================
# SECTION 4 - V1Selector (H_labeled'siz)
# =============================================================================

class V1Selector:
    """
    Kaba Kume tabanli ozellik secimi - H_labeled kullanmaz.
    Epsilon secimi (tek, kodlanmis kural - Method 1/2 anlatisi kaldirildi):
      argmax(Gamma) kosuluyla Gamma < 0.999.
    PFI skoru: Delta_Gamma. Kararlilik: mean(Delta_Gamma)/std(Delta_Gamma).
    """

    def __init__(self, target_col, n_rep=N_REP, random_state=RANDOM_STATE):
        self.target_col = target_col
        self.n_rep = n_rep
        self.random_state = random_state
        self.eps_star = None
        self.gamma_base = None
        self.eps_scan_ = None
        self.ranking_ = None
        self.n_topological_ = None
        self.features_ = None
        self.X_sub_ = None
        self.y_sub_ = None

    def fit(self, df_disc_train):
        features = [c for c in df_disc_train.columns if c != self.target_col]
        X_full = df_disc_train[features].values.astype(float)
        y_full = df_disc_train[self.target_col].values.astype(float)

        sub_idx = _stratified_subsample(X_full, y_full, MAX_N_TOPOLOGICAL, self.random_state)
        X, y = X_full[sub_idx], y_full[sub_idx]
        self.n_topological_ = len(sub_idx)
        self.features_ = features
        self.X_sub_ = X
        self.y_sub_ = y

        eps_range = _get_eps_range(X)
        rows = []
        for eps in eps_range:
            gamma, _ = _compute_metrics(X, y, eps)
            rows.append({'eps': eps, 'gamma': gamma})
        res = pd.DataFrame(rows)
        valid = res[res['gamma'] < 0.999]
        best = (valid if not valid.empty else res)
        best = best.loc[best['gamma'].idxmax()]
        self.eps_star = float(best['eps'])
        self.gamma_base = float(best['gamma'])
        self.eps_scan_ = res

        rng = np.random.RandomState(self.random_state)
        d_base = cdist(X, X, 'cityblock')
        col_dists = [np.abs(X[:, i][:, None] - X[:, i][None, :]) for i in range(len(features))]

        scores = []
        for i, col in enumerate(features):
            delta_list = []
            for _ in range(self.n_rep):
                perm = rng.permutation(X[:, i])
                d_perm = d_base - col_dists[i] + np.abs(perm[:, None] - perm[None, :])
                g_perm = _compute_gamma_from_dmat(d_perm, y, self.eps_star)
                delta_list.append(self.gamma_base - g_perm)
            mean_dg = float(np.mean(delta_list))
            std_dg = float(np.std(delta_list))
            stability = mean_dg / (std_dg + 1e-9)
            # t_f = |mu_f| * sqrt(N) / (sigma_f + eps) -- eq:t_stat, explain-rough-only.tex.
            # Onceden std_dg burada hesaplanip atiliyordu (yalnizca Stability oranında
            # kullanılıyordu); artık SEM/t_f hesaplamak icin ayrica saklaniyor (plan
            # groovy-nibbling-summit.md, Faz 2).
            sem_dg = std_dg / np.sqrt(self.n_rep)
            t_stat = abs(mean_dg) * np.sqrt(self.n_rep) / (std_dg + 1e-9)
            scores.append({
                'Feature': col, 'Delta_Gamma': mean_dg, 'Std_Gamma': std_dg,
                'SEM_Gamma': sem_dg, 'T_stat': t_stat, 'Stability': stability,
            })

        df_scores = pd.DataFrame(scores).sort_values('Delta_Gamma', ascending=False).reset_index(drop=True)
        df_scores['V1_Rank'] = df_scores.index + 1
        self.ranking_ = df_scores
        return self

    def select_final(self, score_col='Stability', rule='quartile'):
        if rule == 'median':
            return _median_select(self.ranking_, score_col)
        return _quartile_or_positive_select(self.ranking_, score_col)


# =============================================================================
# SECTION 4b - V1WeightedSelector (Faz 3 - Aday D, plan groovy-nibbling-summit.md)
# =============================================================================

class V1WeightedSelector(V1Selector):
    """
    V1Selector ile ayni, ama L1 tolerans mesafesi hesaplanmadan once her
    ozellik sutunu ucuz bir ilgi-duzeyi proxy'siyle (ANOVA F-istatistigi,
    yalniz train fold'da hesaplanir) agirliklandiriliyor:
        d_w(x_i, x_j) = sum_f w_f * |x_i,f - x_j,f|
    Bu, her sutunu w_f ile ONCEDEN olceklendirip (w_f > 0 oldugu icin
    |w_f*x_i,f - w_f*x_j,f| = w_f*|x_i,f - x_j,f|) STANDART cdist/gamma
    altyapisini DEGISTIRMEDEN yeniden kullanmakla matematiksel olarak
    esdegerdir -- bu yuzden yalnizca fit() cagrilmadan once X olceklendiriliyor,
    V1Selector'un geri kalani (eps taramasi, PFI permutasyon donguisu,
    Q1/strict-positive secimi) aynen miras aliniyor.

    Hedef: yuksek-p veri setlerinde (sonar p=60, kanser p=26) "distance
    concentration" riskini azaltmak -- bkz. explain-rough-only.tex, "Very High
    Dimensionality" bolumu: agirliksiz L1'de tum boyutlar esit katkida
    bulunuyor, bilgilendirici olmayan boyutlar mesafe yapisini "duzlestiriyor".
    Bilgilendirici ozelliklere daha fazla agirlik vererek komsuluk yapisinin
    daha keskin olmasi hedefleniyor.

    ONEMLI: agirliklar yalnizca ICSEL topoloji hesabini (eps secimi, Gamma-PFI
    siralamasi) etkiler; secilen ozellik ADLARI daha sonra ORIJINAL (agirliksiz)
    train/test verisiyle degerlendirilir (run_dataset()'teki diger tum adaylarla
    ayni sekilde) -- agirliklandirma sizinti riski tasimaz (yalnizca train
    fold'da, y_train ile hesaplaniyor).
    """

    def fit(self, df_disc_train):
        features = [c for c in df_disc_train.columns if c != self.target_col]
        X = df_disc_train[features].values.astype(float)
        y = df_disc_train[self.target_col].values.astype(int)

        f_vals, _ = f_classif(X, y)
        f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
        weights = (f_vals + 1e-6) / (f_vals.mean() + 1e-6)  # ortalama agirlik = 1
        self.feature_weights_ = dict(zip(features, weights))

        df_scaled = df_disc_train.copy()
        for f, w in zip(features, weights):
            df_scaled[f] = df_scaled[f] * w

        return super().fit(df_scaled)


# =============================================================================
# SECTION 5 - V2Selector (H_labeled dahil)
# =============================================================================

class V2Selector:
    """
    Kaba Kume + H_labeled tabanli ozellik secimi.
    Epsilon secimi (tek, kodlanmis kural): joint(Gamma x H_labeled) skorunun
    yerel maksimumu (breakpoint), yoksa global maksimum.
    PFI skoru: Delta_Gamma + Delta_H (korelasyona gore toplamsal/carpimsal).
    """

    def __init__(self, target_col, n_rep=N_REP, random_state=RANDOM_STATE):
        self.target_col = target_col
        self.n_rep = n_rep
        self.random_state = random_state
        self.eps_star = None
        self.gamma_base = None
        self.h_base = None
        self.score_mode = None
        self.eps_scan_ = None
        self.ranking_ = None
        self.n_topological_ = None

    def fit(self, df_disc_train):
        features = [c for c in df_disc_train.columns if c != self.target_col]
        X_full = df_disc_train[features].values.astype(float)
        y_full = df_disc_train[self.target_col].values.astype(float)

        sub_idx = _stratified_subsample(X_full, y_full, MAX_N_TOPOLOGICAL, self.random_state)
        X, y = X_full[sub_idx], y_full[sub_idx]
        self.n_topological_ = len(sub_idx)

        eps_range = _get_eps_range(X)
        rows = []
        for eps in eps_range:
            gamma, h = _compute_metrics(X, y, eps)
            rows.append({'eps': eps, 'gamma': gamma, 'h_labeled': h})
        res = pd.DataFrame(rows)
        valid = res[res['gamma'] < 0.999].reset_index(drop=True)

        max_g = res['gamma'].max() + 1e-9
        max_h = res['h_labeled'].max() + 1e-9

        if not valid.empty:
            valid = valid.copy()
            valid['joint'] = (valid['gamma'] / max_g) * (valid['h_labeled'] / max_h)
            local_max = [
                valid.iloc[i] for i in range(1, len(valid) - 1)
                if valid['joint'].iloc[i] > valid['joint'].iloc[i - 1]
                and valid['joint'].iloc[i] >= valid['joint'].iloc[i + 1]
            ]
            best = max(local_max, key=lambda r: r['joint']) if local_max else valid.loc[valid['joint'].idxmax()]
        else:
            res['joint'] = (res['gamma'] / max_g) * (res['h_labeled'] / max_h)
            best = res.loc[res['joint'].idxmax()]

        self.eps_star = float(best['eps'])
        self.gamma_base = float(best['gamma'])
        self.h_base = float(best['h_labeled'])
        self.eps_scan_ = res

        rng = np.random.RandomState(self.random_state)
        d_base = cdist(X, X, 'cityblock')
        col_dists = [np.abs(X[:, i][:, None] - X[:, i][None, :]) for i in range(len(features))]

        raw = []
        all_dg, all_dh = [], []
        for i, col in enumerate(features):
            dg_list, dh_list = [], []
            for _ in range(self.n_rep):
                perm = rng.permutation(X[:, i])
                d_perm = d_base - col_dists[i] + np.abs(perm[:, None] - perm[None, :])
                g_perm = _compute_gamma_from_dmat(d_perm, y, self.eps_star)
                h_perm = _compute_h_from_dmat(d_perm, y, self.eps_star)
                dg_list.append(self.gamma_base - g_perm)
                dh_list.append(self.h_base - h_perm)
            mean_dg, mean_dh = float(np.mean(dg_list)), float(np.mean(dh_list))
            std_dg = float(np.std(dg_list))
            stability = mean_dg / (std_dg + 1e-9)
            raw.append({'Feature': col, 'Delta_Gamma': mean_dg, 'Delta_H': mean_dh, 'Stability': stability})
            all_dg.append(mean_dg)
            all_dh.append(mean_dh)

        df_scores = pd.DataFrame(raw)
        corr = float(np.corrcoef(all_dg, all_dh)[0, 1]) if len(set(all_dg)) > 1 else 0.0
        max_dg = max(abs(v) for v in all_dg) + 1e-9
        max_dh = max(abs(v) for v in all_dh) + 1e-9

        if abs(corr) > 0.8:
            df_scores['Final_Score'] = df_scores['Delta_Gamma'] / max_dg + df_scores['Delta_H'] / max_dh
            self.score_mode = 'Additive'
        else:
            df_scores['Final_Score'] = (
                df_scores['Delta_Gamma'].clip(lower=0) / max_dg *
                df_scores['Delta_H'].clip(lower=0) / max_dh
            )
            self.score_mode = 'Multiplicative'

        df_scores = df_scores.sort_values('Final_Score', ascending=False).reset_index(drop=True)
        df_scores['V2_Rank'] = df_scores.index + 1
        self.ranking_ = df_scores
        return self

    def select_final(self, score_col='Stability', rule='quartile'):
        if rule == 'median':
            return _median_select(self.ranking_, score_col)
        return _quartile_or_positive_select(self.ranking_, score_col)


# =============================================================================
# SECTION 6 - ClassicalMethods (+ ReliefF, Standard PFI - Major #9 fix)
# =============================================================================

class ClassicalMethods:
    """
    Ham (binlenmemis) TRAIN verisi uzerinde 9 klasik ozellik secim yontemi.
    ReliefF ve standart (gamma'siz) Permutation Importance eklendi - onceki
    surumde Table 13'te bunlara yapilan checkmark iddialari hicbir kod
    tarafindan desteklenmiyordu (bkz. revize_1.txt Major #9).
    """

    def __init__(self, target_col, random_state=RANDOM_STATE):
        self.target_col = target_col
        self.random_state = random_state

    def run(self, X_df, y):
        features = list(X_df.columns)
        X = X_df.values.astype(float)
        y = np.asarray(y).astype(int)

        scores = {'Feature': features}

        f_vals, _ = f_classif(X, y)
        scores['ANOVA_Score'] = f_vals

        mi = mutual_info_classif(X, y, random_state=self.random_state)
        scores['MI_Score'] = mi

        lasso = LogisticRegression(penalty='l1', solver='liblinear', max_iter=1000, random_state=self.random_state)
        lasso.fit(X, y)
        coef = lasso.coef_
        scores['LASSO_Score'] = np.abs(coef).max(axis=0) if coef.ndim > 1 else np.abs(coef)

        rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        rf.fit(X, y)
        scores['RF_Score'] = rf.feature_importances_

        gb = GradientBoostingClassifier(n_estimators=100, random_state=self.random_state)
        gb.fit(X, y)
        scores['GB_Score'] = gb.feature_importances_

        rfe_rf = RandomForestClassifier(n_estimators=50, random_state=self.random_state)
        rfe = RFE(rfe_rf, n_features_to_select=1)
        rfe.fit(X, y)
        scores['RFE_Score'] = (len(features) + 1 - rfe.ranking_).astype(float)

        shap_rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        shap_rf.fit(X, y)
        explainer = shap.TreeExplainer(shap_rf)
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_imp = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
        elif shap_vals.ndim == 3:
            shap_imp = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            shap_imp = np.abs(shap_vals).mean(axis=0)
        scores['SHAP_Score'] = shap_imp

        # --- ReliefF (O(n^2)-ish komsuluk arama; buyuk n icin alt orneklenir) ---
        sub_idx = _stratified_subsample(X, y, MAX_N_TOPOLOGICAL, self.random_state)
        X_rel, y_rel = X[sub_idx], y[sub_idx]
        n_neighbors = max(3, min(RELIEF_N_NEIGHBORS, len(y_rel) - 1))
        relief = ReliefF(n_neighbors=n_neighbors)
        relief.fit(X_rel, y_rel)
        scores['ReliefF_Score'] = relief.feature_importances_

        # --- Standart (Gamma'siz) Permutation Importance ---
        pi_rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        pi_rf.fit(X, y)
        pi = permutation_importance(
            pi_rf, X, y, n_repeats=N_REP_STD_PFI,
            random_state=self.random_state, scoring='accuracy'
        )
        scores['StdPFI_Score'] = pi.importances_mean

        df = pd.DataFrame(scores)
        for sc in CLASSICAL_SCORE_COLS:
            rank_col = sc.replace('_Score', '_Rank')
            df[rank_col] = df[sc].rank(ascending=False, method='min').astype(int)

        rank_cols = [c for c in df.columns if c.endswith('_Rank')]
        df['Classical_Mean_Rank'] = df[rank_cols].mean(axis=1)
        df = df.sort_values('Classical_Mean_Rank').reset_index(drop=True)
        return df


# =============================================================================
# SECTION 7 - Siniflandirici degerlendirmesi yardimcilari
# =============================================================================

EVAL_CLASSIFIERS = ['GBC', 'GNB', 'LDA', 'LOGREG', 'RFC', 'SVC', 'XGBC', 'HYBRID']


def _cap_train_for_classifier(X_train, y_train, max_n=MAX_N_CLASSIFIER_TRAIN, random_state=RANDOM_STATE):
    """SVC (rbf) gibi O(n^2-n^3) maliyetli modeller icin train boyutu ustsiniri."""
    if len(y_train) <= max_n:
        return X_train, y_train
    idx = _stratified_subsample(X_train, y_train, max_n, random_state)
    return X_train[idx], y_train[idx]


def _evaluate_feature_set(X_train_df, X_test_df, y_train, y_test, feature_list, random_state=RANDOM_STATE):
    cols = [f for f in feature_list if f in X_train_df.columns]
    if not cols:
        cols = list(X_train_df.columns)
    Xtr = X_train_df[cols].values.astype(float)
    Xte = X_test_df[cols].values.astype(float)
    Xtr_c, ytr_c = _cap_train_for_classifier(Xtr, y_train, random_state=random_state)
    return train_models_given_split(Xtr_c, Xte, ytr_c, y_test, random_state=random_state), len(cols)


# =============================================================================
# SECTION 8 - Nested-CV ana dongusu
# =============================================================================

def run_dataset(ds_name, filename, target_hint=None,
                 n_splits=N_SPLITS_OUTER, n_repeats=N_REPEATS_OUTER):
    print("\n" + "=" * 80)
    print(f"DATASET: {ds_name.upper()}  (nested CV: {n_splits} fold x {n_repeats} tekrar)")
    print("=" * 80)

    df_raw, target = _load_dataset(filename, target_hint)
    features_all = [c for c in df_raw.columns if c != target]
    X_all_df = df_raw[features_all]
    y_all = df_raw[target].values.astype(int)
    print(f"  Sekil: {df_raw.shape} | Hedef: '{target}' | Ozellik sayisi: {len(features_all)}")

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE)

    fold_rows = []          # siniflandirici performansi (ALL / V1_final / V2_final / Faz2 adaylari)
    epsq1_rows = []          # her kat icin secilen eps*/Q1 esigi/secilen ozellik sayisi
    corr_rows = []           # V1/V2 siralamasi ile klasik yontemler arasi Spearman
    ranking_detail_rows = []  # Faz 2: V1'in t_f/SEM_f/Std_Gamma detayi (t_min hesaplamak icin)

    for fold_id, (train_idx, test_idx) in enumerate(cv.split(X_all_df, y_all), start=1):
        X_train_df = X_all_df.iloc[train_idx].reset_index(drop=True)
        X_test_df = X_all_df.iloc[test_idx].reset_index(drop=True)
        y_train = y_all[train_idx]
        y_test = y_all[test_idx]

        # --- Jenks: SADECE train'e fit, train+test'e transform (sizinti fix'i) ---
        disc = AutoJenksDiscretizer(random_state=RANDOM_STATE)
        disc.fit(X_train_df)
        X_train_disc = disc.transform(X_train_df)
        df_disc_train = pd.concat(
            [X_train_disc, pd.Series(y_train, name=target)], axis=1
        )

        # --- V1 / V2 (train fold'da fit) ---
        v1 = V1Selector(target, random_state=RANDOM_STATE).fit(df_disc_train)
        v2 = None   # LEAN: makale V2'yi raporlamiyor, pahali fit atlandi
        v1w = None  # LEAN: makale V1_weighted'i raporlamiyor

        v1_final, v1_thr, v1_mode = v1.select_final('Stability', rule='quartile')
        v2_final, v2_thr, v2_mode = [], float('nan'), 'NA'
        v1_final_med, v1_thr_med, _ = v1.select_final('Stability', rule='median')
        v2_final_med, v2_thr_med = [], float('nan')
        v1w_final, v1w_thr, v1w_mode = [], float('nan'), 'NA'

        # --- Klasik yontemler (train fold'da fit) ---
        cls_ranking = ClassicalMethods(target, random_state=RANDOM_STATE).run(X_train_df, y_train)

        # --- Faz 2 adaylari (plan groovy-nibbling-summit.md): ayni v1.ranking_ ve
        # cls_ranking'den turetiliyor, sifir ekstra O(n^2)/permutasyon maliyeti. ---
        p_total_features = len(features_all)
        v1_tstat_final, _, v1_tstat_mode = _tstat_select(
            v1.ranking_, 'Delta_Gamma', 'SEM_Gamma', kappa=1.5)
        v1_floor_final, _, v1_floor_mode = _fixed_floor_select(
            v1.ranking_, 'Stability', floor_fraction=0.3, p_total=p_total_features)
        v1_hybrid_final, _, v1_hybrid_mode = _hybrid_select(
            v1.ranking_, cls_ranking, 'Stability')

        # "Guvenle zararli" ozellik bayragi: Delta_Gamma < 0 VE t_f > kappa=1.5
        # (permutasyonlar arasinda TUTARLI bicimde zararli -- sadece isarete
        # bakan mevcut strict_positive kuralinin gormedigi bir ayrim; secim
        # davranisini DEGISTIRMIYOR, yalnizca gorunur kiliyor).
        for _, r in v1.ranking_.iterrows():
            confidently_negative = bool(r['Delta_Gamma'] < 0 and r['T_stat'] > 1.5)
            ranking_detail_rows.append({
                'Dataset': ds_name, 'Fold': fold_id, 'Feature': r['Feature'],
                'Delta_Gamma': r['Delta_Gamma'], 'Std_Gamma': r['Std_Gamma'],
                'SEM_Gamma': r['SEM_Gamma'], 'T_stat': r['T_stat'],
                'Stability': r['Stability'], 'V1_Rank': r['V1_Rank'],
                'Confidently_Negative': confidently_negative,
            })

        # Gamma_Retention: PCA'nin aciklanan-varyans-orani benzeri, gozetimsiz
        # alt-kume kalite skoru -- her aday icin, "topolojik yapinin ne kadari
        # korunuyor" (bkz. _gamma_retention docstring).
        gamma_retention = {}
        for _name, _feats in [
            ('V1_final', v1_final), ('V1_tstat', v1_tstat_final),
        ]:
            g_sub = _gamma_retention(v1.X_sub_, v1.features_, _feats, v1.y_sub_, v1.eps_star)
            gamma_retention[_name] = g_sub / (v1.gamma_base + 1e-9) if v1.gamma_base else np.nan

        epsq1_rows.append({
            'Dataset': ds_name, 'Fold': fold_id,
            'V1_eps_star': v1.eps_star, 'V1_gamma_base': v1.gamma_base,
            'V1_n_topological': v1.n_topological_,
            'V1_Q1_threshold': v1_thr, 'V1_Q1_mode': v1_mode, 'V1_n_selected_Q1': len(v1_final),
            'V1_median_threshold': v1_thr_med, 'V1_n_selected_median': len(v1_final_med),
            'V2_eps_star': None, 'V2_gamma_base': None, 'V2_h_base': None,
            'V2_score_mode': None,
            'V2_Q1_threshold': v2_thr, 'V2_Q1_mode': v2_mode, 'V2_n_selected_Q1': len(v2_final),
            'V2_median_threshold': v2_thr_med, 'V2_n_selected_median': len(v2_final_med),
            'N_features_total': len(features_all),
            'V1_final_GammaRetention': gamma_retention.get('V1_final'),
            'V1_tstat_GammaRetention': gamma_retention.get('V1_tstat'),
            'V1_floor30_GammaRetention': gamma_retention.get('V1_floor30'),
            'V1_hybrid_GammaRetention': gamma_retention.get('V1_hybrid'),
        })

        # --- Spearman korelasyon: V1/V2 sirasi vs her klasik yontem sirasi ---
        merged = v1.ranking_[['Feature', 'V1_Rank']].merge(cls_ranking, on='Feature')
        merged['V2_Rank'] = np.nan
        for rank_col in [c for c in merged.columns if c.endswith('_Rank') and c not in ('V1_Rank', 'V2_Rank')]:
            method_name = rank_col.replace('_Rank', '')
            rho_v1, _ = spearmanr(merged['V1_Rank'], merged[rank_col])
            rho_v2 = np.nan
            corr_rows.append({
                'Dataset': ds_name, 'Fold': fold_id, 'Classical_Method': method_name,
                'Spearman_V1_vs_Classical': rho_v1, 'Spearman_V2_vs_Classical': rho_v2,
            })

        # --- Siniflandirici degerlendirmesi: ALL / V1_final / V2_final ---
        # Klasik yontemlerden, V1_final ile ayni buyuklukte (K) bir karsilastirma
        # kumesi olustur (Major #9: Table 13'u ampirik kilmak icin esit-K kiyasi).
        # DUZELTME 2026-07-22: matched-K, makalenin raporladigi yontem olan
        # CASPER-t (V1_tstat) kardinalitesine eslestirilir (onceden V1_final).
        k_match = max(1, len(v1_tstat_final))
        method_feature_sets = {
            'ALL': features_all,
            'V1_tstat': v1_tstat_final,
        }
        # Not: K, V1_final'in o kata ozgu boyutuna esitlenir (fold'lar arasi
        # degisebilir - bkz. N_Features_Used kolonu); etiket sabit tutulur ki
        # Summary'de gruplama fold'lar arasinda parcalanmasin.
        for sc in CLASSICAL_SCORE_COLS:
            rank_col = sc.replace('_Score', '_Rank')
            method_name = sc.replace('_Score', '')
            ordered = cls_ranking.sort_values(rank_col)['Feature'].tolist()
            method_feature_sets[f'{method_name}_matchK'] = ordered[:k_match]

        for method_name, feat_list in method_feature_sets.items():
            results, n_used = _evaluate_feature_set(
                X_train_df, X_test_df, y_train, y_test, feat_list, random_state=RANDOM_STATE
            )
            for clf_name, metrics in results.items():
                fold_rows.append({
                    'Dataset': ds_name, 'Fold': fold_id, 'Method': method_name,
                    'N_Features_Used': n_used, 'Classifier': clf_name,
                    **metrics,
                })

        print(f"  [Fold {fold_id}/{n_splits * n_repeats}] "
              f"V1: eps*={v1.eps_star} K={len(v1_final)} ({v1_mode}) | "
              f"tstat: K={len(v1_tstat_final)} ({v1_tstat_mode}) | "
              f"floor30: K={len(v1_floor_final)} ({v1_floor_mode}) | "
              f"hybrid: K={len(v1_hybrid_final)} ({v1_hybrid_mode}) | "
              f"weighted: K={len(v1w_final)} ({v1w_mode})")

    fold_df = pd.DataFrame(fold_rows)
    epsq1_df = pd.DataFrame(epsq1_rows)
    corr_df = pd.DataFrame(corr_rows)
    ranking_detail_df = pd.DataFrame(ranking_detail_rows)

    METRIC_COLS = ['ACCU', 'PREC', 'RECA', 'F1_S', 'AUC']
    summary_df = (
        fold_df.groupby(['Method', 'Classifier'])[METRIC_COLS]
        .agg(['mean', 'std']).reset_index()
    )
    summary_df.columns = ['_'.join(c).strip('_') for c in summary_df.columns]
    summary_df.insert(0, 'Dataset', ds_name)

    # Anlamlılık testi artık yalnızca Accuracy değil, F1 ve AUC için de
    # (kullanıcı talebi: "yalnızca Accuracy değil F1/AUC de raporlanmalı").
    sig_rows = []
    for clf_name in EVAL_CLASSIFIERS:
        for metric in ['ACCU', 'F1_S', 'AUC']:
            all_vals = (fold_df[(fold_df.Method == 'ALL') & (fold_df.Classifier == clf_name)]
                        .sort_values('Fold')[metric].values)
            for method_name in ['V1_tstat']:
                sel_vals = (fold_df[(fold_df.Method == method_name) & (fold_df.Classifier == clf_name)]
                            .sort_values('Fold')[metric].values)
                valid = (len(all_vals) == len(sel_vals) and len(all_vals) >= 6
                         and not np.any(np.isnan(all_vals)) and not np.any(np.isnan(sel_vals))
                         and np.any(all_vals != sel_vals))
                if valid:
                    try:
                        stat, p = wilcoxon(sel_vals, all_vals)
                    except ValueError:
                        stat, p = np.nan, np.nan
                else:
                    stat, p = np.nan, np.nan
                sig_rows.append({
                    'Dataset': ds_name, 'Classifier': clf_name, 'Metric': metric,
                    'Comparison': f'{method_name}_vs_ALL',
                    'Mean_Selected': float(np.nanmean(sel_vals)) if len(sel_vals) else np.nan,
                    'Mean_ALL': float(np.nanmean(all_vals)) if len(all_vals) else np.nan,
                    'Wilcoxon_stat': stat, 'p_value': p, 'N_folds': len(all_vals),
                })
    sig_df = pd.DataFrame(sig_rows)

    os.makedirs(PER_DS_DIR, exist_ok=True)
    out_path = os.path.join(PER_DS_DIR, f"{ds_name}_TopologicalResults.xlsx")
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        fold_df.to_excel(writer, sheet_name='Fold_Detail', index=False)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        sig_df.to_excel(writer, sheet_name='Significance', index=False)
        corr_df.to_excel(writer, sheet_name='Rank_Correlation', index=False)
        epsq1_df.to_excel(writer, sheet_name='Epsilon_Q1_Log', index=False)
        ranking_detail_df.to_excel(writer, sheet_name='V1_Ranking_Detail', index=False)
    print(f"\n  OK {out_path} yazildi.")

    return {
        'fold': fold_df, 'summary': summary_df, 'sig': sig_df,
        'corr': corr_df, 'epsq1': epsq1_df, 'ranking_detail': ranking_detail_df,
    }


def _method_list():
    classical = [sc.replace('_Score', '_matchK') for sc in CLASSICAL_SCORE_COLS]
    return ['ALL', 'V1_tstat'] + classical


def _metric_matrix(master_summary, metric_col, classifier_selector):
    """
    (Dataset x Method) matrisi doner. classifier_selector 'HYBRID' gibi tek bir
    sınıflandırıcı adı olabilir, ya da 'MEAN_OF_CLASSIFIERS' verilirse
    EVAL_CLASSIFIERS ortalaması alınır (fold-bazlı ortalamaların ortalaması -
    özet-seviyesinde bir yaklaşıklıktır, ham fold verisinden yeniden hesaplanmaz).
    """
    methods = _method_list()
    df = master_summary[master_summary['Method'].isin(methods)]
    if classifier_selector == 'MEAN_OF_CLASSIFIERS':
        df = df[df['Classifier'].isin(EVAL_CLASSIFIERS)]
        piv = df.groupby(['Dataset', 'Method'])[metric_col].mean().reset_index()
    else:
        df = df[df['Classifier'] == classifier_selector]
        piv = df[['Dataset', 'Method', metric_col]]
    mat = piv.pivot(index='Dataset', columns='Method', values=metric_col)
    mat = mat[[m for m in methods if m in mat.columns]]
    return mat.dropna(axis=0, how='any')


def run_friedman_nemenyi(master_summary):
    """
    Coklu-yontem x coklu-veri-seti karsilastirmasi icin Friedman testi
    (genel fark var mi?) ve anlamliysa Nemenyi post-hoc testi (ikili
    karsilastirmalar). Kullanici talebi: yalnizca fold-bazli Wilcoxon degil,
    Demsar (2006) tarzi standart coklu-karsilastirma protokolu de raporlansin.
    """
    rows_summary, rows_ranks, rows_nemenyi = [], [], []
    metrics = [('ACCU_mean', 'Accuracy'), ('F1_S_mean', 'F1'), ('AUC_mean', 'AUC')]
    selectors = ['HYBRID', 'MEAN_OF_CLASSIFIERS']

    for metric_col, metric_name in metrics:
        for sel in selectors:
            mat = _metric_matrix(master_summary, metric_col, sel)
            if mat.shape[0] < 3 or mat.shape[1] < 3:
                rows_summary.append({
                    'Metric': metric_name, 'ClassifierSelection': sel,
                    'N_Datasets': mat.shape[0], 'N_Methods': mat.shape[1],
                    'Friedman_stat': np.nan, 'Friedman_p': np.nan,
                    'Note': 'Yetersiz veri (dataset veya method sayisi < 3)',
                })
                continue

            stat, p = friedmanchisquare(*[mat[c].values for c in mat.columns])
            rows_summary.append({
                'Metric': metric_name, 'ClassifierSelection': sel,
                'N_Datasets': mat.shape[0], 'N_Methods': mat.shape[1],
                'Friedman_stat': float(stat), 'Friedman_p': float(p),
                'Note': '',
            })

            # Ortalama sira (dusuk sira = daha iyi; metrikler "yuksek daha iyi"
            # oldugundan, sira hesabi icin isareti ters ceviriyoruz).
            ranks = (-mat).rank(axis=1, method='average')
            mean_ranks = ranks.mean(axis=0).sort_values()
            for method_name, r in mean_ranks.items():
                rows_ranks.append({
                    'Metric': metric_name, 'ClassifierSelection': sel,
                    'Method': method_name, 'Mean_Rank': float(r),
                })

            if p < 0.05:
                nem = sp.posthoc_nemenyi_friedman(mat.values)
                nem.index = mat.columns
                nem.columns = mat.columns
                for a in nem.index:
                    for b in nem.columns:
                        if a < b:
                            rows_nemenyi.append({
                                'Metric': metric_name, 'ClassifierSelection': sel,
                                'Method_A': a, 'Method_B': b,
                                'Nemenyi_p': float(nem.loc[a, b]),
                            })

    return (pd.DataFrame(rows_summary), pd.DataFrame(rows_ranks), pd.DataFrame(rows_nemenyi))


def run_full_pipeline():
    all_fold, all_summary, all_sig, all_corr, all_epsq1, all_ranking_detail = [], [], [], [], [], []

    for ds_name, (filename, target_hint) in DATASETS.items():
        try:
            result = run_dataset(ds_name, filename, target_hint)
            all_fold.append(result['fold'])
            all_summary.append(result['summary'])
            all_sig.append(result['sig'])
            all_corr.append(result['corr'])
            all_epsq1.append(result['epsq1'])
            all_ranking_detail.append(result['ranking_detail'])
        except Exception as e:
            print(f"\n  HATA [{ds_name}]: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("MASTER RAPORLAR YAZILIYOR")
    print("=" * 80)
    os.makedirs(MASTER_DIR, exist_ok=True)

    master_summary = pd.concat(all_summary, ignore_index=True)

    pd.concat(all_fold, ignore_index=True).to_excel(
        os.path.join(MASTER_DIR, 'MASTER_FOLD_DETAIL.xlsx'), index=False)
    master_summary.to_excel(
        os.path.join(MASTER_DIR, 'MASTER_SUMMARY.xlsx'), index=False)
    pd.concat(all_sig, ignore_index=True).to_excel(
        os.path.join(MASTER_DIR, 'MASTER_SIGNIFICANCE.xlsx'), index=False)
    pd.concat(all_corr, ignore_index=True).to_excel(
        os.path.join(MASTER_DIR, 'MASTER_RANK_CORRELATION.xlsx'), index=False)
    pd.concat(all_epsq1, ignore_index=True).to_excel(
        os.path.join(MASTER_DIR, 'MASTER_EPSILON_Q1_LOG.xlsx'), index=False)
    pd.concat(all_ranking_detail, ignore_index=True).to_excel(
        os.path.join(MASTER_DIR, 'MASTER_V1_RANKING_DETAIL.xlsx'), index=False)

    print("  OK MASTER_FOLD_DETAIL.xlsx")
    print("  OK MASTER_SUMMARY.xlsx")
    print("  OK MASTER_SIGNIFICANCE.xlsx")
    print("  OK MASTER_RANK_CORRELATION.xlsx")
    print("  OK MASTER_EPSILON_Q1_LOG.xlsx")
    print("  OK MASTER_V1_RANKING_DETAIL.xlsx")

    print("\n  Friedman + Nemenyi (coklu-veri-seti, coklu-yontem) hesaplaniyor...")
    fried_summary, fried_ranks, fried_nemenyi = run_friedman_nemenyi(master_summary)
    with pd.ExcelWriter(os.path.join(MASTER_DIR, 'MASTER_FRIEDMAN_NEMENYI.xlsx'), engine='openpyxl') as w:
        fried_summary.to_excel(w, sheet_name='Friedman_Summary', index=False)
        fried_ranks.to_excel(w, sheet_name='Average_Ranks', index=False)
        fried_nemenyi.to_excel(w, sheet_name='Nemenyi_Pairwise_p', index=False)
    print("  OK MASTER_FRIEDMAN_NEMENYI.xlsx")
    print("\nPipeline tamamlandi.")


def run_one(ds_name):
    """Tek veri seti kos (SLURM array icin). Per-dataset xlsx yazilir."""
    filename, target_hint = DATASETS[ds_name]
    run_dataset(ds_name, filename, target_hint)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        for _ds in sys.argv[1:]:
            run_one(_ds.strip())
    else:
        run_full_pipeline()
