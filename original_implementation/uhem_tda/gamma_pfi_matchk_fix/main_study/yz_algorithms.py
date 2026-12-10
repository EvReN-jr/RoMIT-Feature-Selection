import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')


import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

# =============================================================================
# 1. KONFİGÜRASYON
# =============================================================================
CONFIG = {
    # Excel/CSV dosya yolu
     #'file_path': r'data/kazadata.xlsx',
    #'file_path': r'data/Diabet.xlsx',
    #'file_path': r'data/KANSER.xlsx',
    #'file_path':  r'data/cyrotrpy2.xlsx',
    #'file_path':  r"data/kanserdata_READY_FOR_RS.xlsx",
    #'file_path': r"data/wine_dataset.xlsx",
    #'file_path': r"data/ionosphere_dataset.xlsx",
    'file_path': r"data/Credit_Card_Final_Model_Data.csv",
    # 'file_path': r"data/parkinsons_verisi.xlsx",



    # Hedef (Tahmin edilecek) sütun ismi
    'target_column':'label', #""target",#'status', #"target",#'Risk_Class',#"target",#"Result_of_Treatment",#"Class",# "status",#"default payment next month" ,#'Class',#,#"target",#,#'Risk_Class', #,#,#"class",###'Risk_Class',"Result_of_Treatment"

    # İşleme alınmayacak gereksiz sütunlar (ID, İsim vb.)
    'ignore_columns':[],#['Unnamed: 0'],#["name"],#['Unnamed: 0'],#["name"]#[], ## ['Unnamed: 0']
    # Seçili özelliklerin indeksleri (Aşağıdaki listede çıkan numaraları buraya yazın)
    'selected_features':[9, 6, 5, 10, 11, 7, 2, 3, 4, 1, 8, 12],#[1, 2, 3, 4, 5, 6, 7, 10, 11, 14, 16, 17],
    #[1, 8, 21, 27, 28],# [1, 5, 6, 7, 8, 12, 13, 14, 15, 18, 19, 20, 22, 25, 26, 27, 28, 29, 30],#[1, 2, 3, 4, 5, 6, 7, 10, 11, 14, 16, 17],
    #[1, 3, 4, 5, 6, 7, 9, 13, 17, 19, 20, 22],#[1, 2, 5, 6, 7, 8, 12, 13, 14, 15, 18, 19, 20, 22, 25, 26, 28, 29, 30],
    #[5,7,21,28,1,17,30,8,22,11,26],#[1, 4, 5, 6, 7, 11, 12, 13, 14, 17, 18, 19, 21, 24, 25, 26, 27, 28, 29],
    #[20, 14, 6, 30, 5, 25, 19, 26, 29, 7, 13, 18, 27, 15, 12, 8, 1, 22, 17,2],
   # [1, 7, 20, 19, 3, 18, 6, 4, 17, 2, 22, 13, 9],
    #[3, 19, 4, 13, 20, 22, 7, 9, 6, 5, 17, 1, 21, 2],
    #[1, 22, 21, 2, 15, 5, 25, 10, 20, 9, 18, 17, 30, 29, 11, 6, 13, 12, 16, 14],
    #[20, 30, 5, 26, 14, 6, 8, 12, 28, 15, 25, 19, 7, 27, 18, 16, 13, 22, 1],
    #[27, 28, 14, 12, 8, 22, 13, 32, 31, 21, 9, 25, 18, 7, 4, 33, 20, 19, 6, 11, 15, 5, 17, 29, 10, 23],
    #[10, 13, 1, 9, 12, 2, 3, 8, 5, 11],wine 1 epsilon 30
    #[5, 10, 1, 11, 13, 2, 9, 3, 12, 8],epsilon 30 wine 2
    #[1, 10, 5, 11, 9, 12, 13, 3, 6, 8],#epsilon 29 wine2
#[2, 22, 15, 9, 20, 10, 13, 14, 12, 21, 29, 28, 1, 11, 19, 16],
    #[20, 30, 5, 26, 14, 6, 8, 12, 28, 15, 25, 19, 7, 27, 18, 16, 13, 22, 1],#epislon 71 pozitifler en yüksek bu
    # [25, 28, 1, 13, 11, 14, 2, 10, 21, 27, 12, 26],#epsilon 66 pozitifler
    # [15, 10, 25, 5, 22, 2, 20, 30, 9, 28, 27, 29, 1, 6, 16, 13, 12, 21, 11, 14],#epsilon 64 pozitifler
    #[1, 7, 20, 19, 3, 18, 6, 4, 17, 2, 22, 13, 9],
    #[15, 4, 16, 3, 5, 21, 7, 17, 1, 19, 20, 18, 2, 22, 6],
    #[3, 19, 4, 13, 20, 22, 7, 9, 6, 5, 17, 1, 21],#bu son oekyy
    #[3, 18, 15, 4, 21, 16, 19, 1, 17, 5, 20],
    #[1, 2, 3, 4, 5, 9, 15, 16, 17, 18, 19, 20, 21],
    #[9, 15, 3, 4, 1, 16, 20, 19, 7, 17, 18],#29 temizlenmiş veri 11 öz
    #[1, 2, 3, 4, 5, 7, 9, 15, 16, 17, 18, 19, 20, 21],
    #[4, 21, 5, 19, 7, 20, 17, 22, 6, 15, 8, 2, 16, 1, 3, 18],
    #[17, 20, 3, 12, 13, 14, 18, 11, 10, 2, 1, 9, 22, 5, 16, 7, 19],#63
    #[4, 21, 19, 7, 5, 20, 22, 17, 6, 8, 15, 1, 2, 16, 3, 18],#epsilon 50 16 özellik pozitif
    #[17, 20, 3, 12, 13, 14, 18, 11, 10, 2, 1, 9, 22, 5, 16, 7, 19],
    #[5, 14, 16, 15, 8, 21, 19, 1, 22, 20, 18, 3, 6, 12, 23, 9],
    #[10, 11, 9, 17, 8, 18, 7, 12, 20, 16, 15, 21, 22, 13, 6, 19, 5, 2, 3, 23, 1],#eps 51 ımportance
    #[5, 14, 16, 15, 8, 21, 19, 1, 22, 20, 18, 3, 6, 12, 23, 9,], #temizlenmiş data  epsilon 49
    #[10, 17, 11, 12, 16, 8, 20, 9, 15, 18, 7, 13, 19, 21, 22, 6, 2, 3, 5, 23, 1], #epsilon 51 pozitifler
    #[19, 27, 3, 5, 31, 30, 21, 24, 8, 32, 29, 13, 15, 34, 23, 17, 33, 26, 7, 9, 11, 10, 20, 16, 6, 14, 1, 4, 25],#62 İONOSFER
    #[8, 10, 30, 16, 6, 24, 18, 26, 29, 12, 31, 21, 23, 27, 5, 33, 17, 1, 3, 11, 13, 15, 4, 7, 32, 14, 28, 25],
    #[6, 27, 7, 31, 5, 3, 21, 8, 4, 33, 28, 10, 30, 12, 26, 25, 22, 11, 9, 20, 15, 29, 14], #EPSİLON 55 POZİTİFLER
    #[27, 3, 7, 21, 4, 29, 13, 15, 26, 28, 5, 31, 17, 11, 23, 9, 8, 1, 14, 33, 10, 32, 22, 18, 25, 24, 19, 12, 20],#EPSİLON63
       # [1, 13, 10, 6, 8, 3, 9, 5, 2, 12],#EPSİLON 33 TÜM POZİTİFLER
    #[1, 10, 5, 13, 3, 12, 2, 4, 6, 11, 9, 8],#epilson 27 POZİİFLER SON 2Yİ ÇIKARABİLİR YİNE AYNI
    #[1, 10, 9, 13, 2, 3, 12, 5, 7],#epsilon 30 wine 0,69 üstü
        #[12, 9, 11, 10, 30, 20, 2, 14, 5, 25, 1, 22, 15, 8, 27, 7, 29, 28],#epsilon 54 ilk18
    #[1, 10, 5, 13, 3, 12, 2, 4, 6, 11, 9, 8],
        #[4, 2, 3, 1, 10, 7],
    #[28, 1, 7, 30, 20, 8, 27, 17, 6, 14, 15, 19, 16, 9, 10, 26, 5, 25, 22, 2],
    #[30, 19, 20, 15, 10, 6, 9, 17, 14, 7, 22, 5, 16, 28, 8, 26, 1, 25, 27], epsilon 57
    #[7, 9, 1, 17, 15, 29, 28, 14, 8, 11, 27, 22, 25, 10, 2, 5, 30, 18, 26, 16, 20],
   # [7, 28, 1, 9, 17, 29, 8, 15, 27, 14, 10, 22, 11, 25, 30, 5, 2, 18, 26, 16, 20],# kanser epsilon 60 ,pozitif skorlar
    #[12, 18, 3, 1, 16, 10, 8, 11, 13, 15, 14, 2],
    #[12, 30, 16, 17, 20, 9, 15, 18, 5, 6, 22, 10, 29, 19, 4, 25, 11, 14],
    #[17, 9, 16, 18, 20, 6, 5, 22, 12, 15, 30, 25, 10, 19, 29, 2, 4, 24, 11, 13, 14, 7],
    #[3,4,2],
    #[10, 3,4,1,7,8],
    #[17, 16, 9, 20, 18, 6, 22, 5, 12, 15, 19, 10, 29, 4, 25, 30, 11, 2, 14, 24, 7, 8, 21],
    #[9, 5, 11, 19, 20, 10, 24, 21, 17, 18, 1, 29, 3, 6, 22, 4, 16, 15, 30, 13, 14, 25, 23, 26],
        #[9, 5, 16, 22, 20, 17, 19, 10, 29, 24, 11, 18, 21, 23, 15, 6, 26, 30, 3, 13, 1, 12, 4],
    #[9,20,6,15,5,16,10,29,25,11,1,18,22,17,4,24,21,19,30,13,23,7,8,26],#:#[1,2,3],
    #[12,3,28,14,25,2,10,27,8,15,4,13,26,24,1,17,21,7,23,22,16,5,29,11], KANSER E=78 MUTLAK BÜYÜKTEN KÜÇÜĞE
    #[19,6,18,20,9,11,29,5,16,22,23,7,21,17,1,24,26,13,4,15,30,8,27,10], KANSER E=78 BÜYÜKTEN KÜÇÜĞE
     #[9,20,6,15,5,16,10,29,25,11,1,18,22,17,4,24,21,19,30,13,23,7,8,26] ,#KANSER E=77 TÜM POZİTİFLER
    #[18,12,3],
    #[12,3,1,18,15,2,7,6,8,11,10,16],
    #[6,18,19,5,13,17,12,8,14],

    # Test veri seti oranı
    'test_size': 0.2,

    # Rastgelelik sabiti
    'random_state': 42
}


# =============================================================================
# 2. YARDIMCI FONKSİYONLAR
# =============================================================================

def get_arrow(val_full, val_sel):
    """Değişime göre ok işareti ve yönünü belirler."""
    diff = val_sel - val_full
    if diff > 0.001:
        return "↑"  # İyileşme
    elif diff < -0.001:
        return "↓"  # Kötüleşme
    else:
        return "="  # Eşit


def calculate_metrics(y_true, y_pred, y_score=None):
    """
    Metrikleri hesaplar ve sözlük döner. (Binary problemlere göre güncellendi)
    y_score verilirse (pozitif sınıf olasılığı / karar skoru), AUC de eklenir.
    """

    # Veri setinizde 2'den fazla sınıf varsa 'macro', sadece 2 sınıf varsa 'binary' kullanır
    num_classes = len(np.unique(y_true))
    avg_method = 'binary' if num_classes == 2 else 'macro'

    metrics = {
        'ACCU': accuracy_score(y_true, y_pred),
        'PREC': precision_score(y_true, y_pred, average=avg_method, zero_division=0),
        'RECA': recall_score(y_true, y_pred, average=avg_method, zero_division=0),
        'F1_S': f1_score(y_true, y_pred, average=avg_method, zero_division=0)
    }

    if y_score is not None:
        try:
            metrics['AUC'] = roc_auc_score(y_true, y_score)
        except ValueError:
            # Fold'da tek sınıf kaldıysa (çok küçük veri setlerinde olabilir) AUC tanımsızdır.
            metrics['AUC'] = np.nan
    else:
        metrics['AUC'] = np.nan

    return metrics


def build_base_models(random_state=42, xgb_scale_weight=1):
    """
    Tüm karşılaştırmalarda (train_models, TDA_feature_selection_pipeline,
    evaluate_v1_v2_yz) kullanılan TEK hiperparametre kaynağı.
    Reprodüktibilite için: bkz. makale Ek Tablo "Classifier Hyperparameters".
    """
    return {
        # GBC, GNB ve LDA'nın sklearn içinde doğrudan bir 'class_weight' parametresi yoktur.
        'GBC': GradientBoostingClassifier(random_state=random_state),
        'GNB': GaussianNB(),
        'LDA': LinearDiscriminantAnalysis(),

        # LOGREG, RFC ve SVC için 'balanced' ayarı eklendi.
        'LOGREG': LogisticRegression(max_iter=1000, random_state=random_state, class_weight='balanced'),
        'RFC': RandomForestClassifier(random_state=random_state, class_weight='balanced'),
        'SVC': svm.SVC(kernel='rbf', C=1.0, random_state=random_state, class_weight='balanced'),

        # XGBoost 'class_weight' yerine 'scale_pos_weight' kullanır.
        'XGBC': XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=0,
            random_state=random_state,
            scale_pos_weight=xgb_scale_weight
        )
    }


SCALED_MODELS = ('GBC', 'SVC', 'LOGREG', 'LDA')


def train_models_given_split(X_train, X_test, y_train, y_test, random_state=42):
    """
    Önceden ayrılmış (train/test veya outer-fold) veri üzerinde modelleri eğitir.
    Sızıntı yaratmamak için scaler SADECE X_train'e fit edilir.

    HYBRID modeli: 7 temel sınıflandırıcının (GBC, GNB, LDA, LOGREG, RFC, SVC,
    XGBC) test seti tahminleri üzerinden yapılan SERT ÇOĞUNLUK OYLAMASIDIR
    (majority voting): oy toplamı > 7/2 ise sınıf 1, aksi halde 0. Ağırlıksız,
    olasılık-tabanlı olmayan (hard-voting) bir ensemble'dır; ikili sınıflandırma
    varsayar.
    """
    scaler = MinMaxScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    num_neg = np.sum(y_train == 0)
    num_pos = np.sum(y_train == 1)
    xgb_scale_weight = (num_neg / num_pos) if num_pos > 0 else 1

    models = build_base_models(random_state=random_state, xgb_scale_weight=xgb_scale_weight)

    results = {}
    preds_pool = []  # Hybrid için

    for name, model in models.items():
        Xtr, Xte = (X_train_s, X_test_s) if name in SCALED_MODELS else (X_train, X_test)
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)

        # AUC icin pozitif-sinif skoru: predict_proba varsa onu, SVC icin
        # (probability=True maliyetinden kacinmak amaciyla) decision_function
        # kullanilir - roc_auc_score sirali herhangi bir skorla calisir,
        # kalibre olasilik sartina gerek yoktur.
        if hasattr(model, 'predict_proba'):
            y_score = model.predict_proba(Xte)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_score = model.decision_function(Xte)
        else:
            y_score = preds

        results[name] = calculate_metrics(y_test, preds, y_score)
        preds_pool.append(preds)

    # --- HYBRID MODEL (hard-voting majority) ---
    preds_pool = np.array(preds_pool)
    sum_votes = np.sum(preds_pool, axis=0)
    threshold = len(models) / 2
    hybrid_preds = np.array([1 if vote > threshold else 0 for vote in sum_votes])
    hybrid_score = sum_votes / len(models)  # oy fraksiyonu = AUC icin soft skor

    results['HYBRID'] = calculate_metrics(y_test, hybrid_preds, hybrid_score)

    return results


def train_models(X, y, test_size=0.2, random_state=42):
    """Verilen X ve y için train/test ayırır, modelleri eğitir ve sonuçları döner."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return train_models_given_split(X_train, X_test, y_train, y_test, random_state=random_state)


# =============================================================================
# 3. ANA FONKSİYON VE TABLO ÇİZDİRME
# =============================================================================

def Universal_YZ_With_Config(df, config):
    """
    DataFrame ve config alarak model karşılaştırması yapar
    """
    print("\n" + "=" * 80)
    print("YAPAY ZEKA MODEL KARŞILAŞTIRMA ANALİZİ")
    print("=" * 80)

    # 1. Veri Hazırlığı (Ignore Kolonları Atma)
    target = config['target_column']
    ignores = config.get('ignore_columns', [])

    # Mevcut olmayan ignore kolonlarını filtrele
    existing_ignores = [col for col in ignores if col in df.columns]
    df_clean = df.drop(columns=existing_ignores)

    if target not in df_clean.columns:
        print(f"HATA: Hedef sütun '{target}' bulunamadı!")
        print("Mevcut sütunlar (index : kolon adı):")
        for i, col in enumerate(df_clean.columns):
            print(f"{i} : {col}")
        return

    y = df_clean[target].copy()

    # Label Encoding (Eğer target string ise)
    le = LabelEncoder()
    y = le.fit_transform(y)

    X_full = df_clean.drop(columns=[target])

    # -------------------------------------------------------------------------
    # EKLENEN KISIM: TÜM ÖZELLİKLERİ YAZDIRMA
    # -------------------------------------------------------------------------
    feature_names = list(X_full.columns)
    print(f"\n🔢 ÖZELLİK LİSTESİ (Toplam: {len(feature_names)})")
    print(f"   Lütfen 'selected_features' için aşağıdaki numaraları kullanın.")
    print("-" * 60)
    # Ekrana sığması için 3 kolonlu yazdırma mantığı (opsiyonel, düz de yazdırılabilir)
    for i in range(0, len(feature_names), 3):
        row_cols = feature_names[i:i + 3]
        row_str = ""
        for j, col in enumerate(row_cols):
            idx = i + j + 1  # 1'den başlatan index
            row_str += f"{idx:2d}. {col[:20]:<22}"  # İsimleri 20 karakterle sınırla
        print(row_str)
    print("-" * 60 + "\n")
    # -------------------------------------------------------------------------

    # 2. Seçili Özellikleri Ayarlama
    selected_indices = config.get('selected_features', [])

    # Kullanıcı 1'den başlatıyor, Python 0'dan. (index - 1)
    valid_indices = [i - 1 for i in selected_indices if 0 < i <= len(feature_names)]

    if not valid_indices:
        print("UYARI: Geçerli seçili özellik bulunamadı, sadece Full analiz yapılacak.")
        X_sel = X_full.copy()
        sel_feat_names = feature_names
    else:
        X_sel = X_full.iloc[:, valid_indices].copy()
        sel_feat_names = [feature_names[i] for i in valid_indices]

    # Başlık Bilgisi Yazdır
    # print(f"📊 Toplam Özellik Sayısı (Full): {len(feature_names)}") # Yukarıda yazdırdık
    print(f"📊 Seçili Özellik Sayısı: {len(sel_feat_names)}")

    # Özellik isimlerini yazdır
    feat_str = ", ".join(sel_feat_names)
    if len(feat_str) > 80:
        feat_str = feat_str[:500] + "..."
    print(f"📋 Seçili Özellikler: {feat_str}\n")

    # 3. Modelleri Çalıştır (Full ve Selected)
    print(">> Modeller Eğitiliyor (Full Dataset)...")
    res_full = train_models(
        X_full.values, y,
        config['test_size'],
        config['random_state']
    )

    print(">> Modeller Eğitiliyor (Selected Features)...")
    res_sel = train_models(
        X_sel.values, y,
        config['test_size'],
        config['random_state']
    )

    # 4. TABLO FORMATLAMA
    header = (
        f"| {'Model':<7} | "
        f"{'ACCU(Full)':<10} | {'ACCU(Sel)':<10} | {'Δ':<3} | "
        f"{'PREC(Full)':<10} | {'PREC(Sel)':<10} | {'Δ':<3} | "
        f"{'RECA(Full)':<10} | {'RECA(Sel)':<10} | {'Δ':<3} | "
        f"{'F1_S(Full)':<10} | {'F1_S(Sel)':<10} | {'Δ':<3} |"
    )

    print("\n" + "-" * len(header))
    print(header)
    print("|" + "-" * (len(header) - 2) + "|")

    # Rows
    model_order = ['GBC', 'GNB', 'HYBRID', 'LDA', 'LOGREG', 'RFC', 'SVC', 'XGBC']

    for model in model_order:
        if model not in res_full:
            continue

        # Metrikleri çek
        f_acc, s_acc = res_full[model]['ACCU'], res_sel[model]['ACCU']
        f_pre, s_pre = res_full[model]['PREC'], res_sel[model]['PREC']
        f_rec, s_rec = res_full[model]['RECA'], res_sel[model]['RECA']
        f_f1, s_f1 = res_full[model]['F1_S'], res_sel[model]['F1_S']

        # Ok işaretleri
        arr_acc = get_arrow(f_acc, s_acc)
        arr_pre = get_arrow(f_pre, s_pre)
        arr_rec = get_arrow(f_rec, s_rec)
        arr_f1 = get_arrow(f_f1, s_f1)

        row_str = (
            f"| {model:<7} | "
            f"{f_acc:.3f}      | {s_acc:.3f}      | {arr_acc:<3} | "
            f"{f_pre:.3f}      | {s_pre:.3f}      | {arr_pre:<3} | "
            f"{f_rec:.3f}      | {s_rec:.3f}      | {arr_rec:<3} | "
            f"{f_f1:.3f}      | {s_f1:.3f}      | {arr_f1:<3} |"
        )
        print(row_str)

    print("=" * len(header))
    print("\n✅ Analiz tamamlandı!\n")


# =============================================================================
# 4. ANA PROGRAM
# =============================================================================

def main():
    """Ana çalıştırma fonksiyonu"""
    print("\n" + "=" * 80)
    print("🚀 ML MODEL KARŞILAŞTIRMA ARACI")
    print("=" * 80)

    print("\n📋 YAPILANDIRMA:")
    print(f"   ├─ Dosya: {CONFIG['file_path']}")
    print(f"   ├─ Hedef Sütun: {CONFIG['target_column']}")
    print(f"   └─ Test Oranı: {CONFIG['test_size']}\n")

    try:
        # Dosyayı yükle
        file_path = CONFIG['file_path']

        print("📂 Veri yükleniyor...")
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Desteklenmeyen dosya formatı: {file_path}")

        print(f"✅ Veri yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun\n")

        # Analizi çalıştır
        Universal_YZ_With_Config(df, CONFIG)

    except FileNotFoundError:
        print(f"\n❌ HATA: Dosya bulunamadı: {CONFIG['file_path']}")
        print("   Lütfen dosya yolunu kontrol edin.\n")
    except Exception as e:
        print(f"\n❌ HATA OLUŞTU!")
        print(f"   {str(e)}\n")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


# =============================================================================
# 4. ANA PROGRAM
# =============================================================================

def main():
    """Ana çalıştırma fonksiyonu"""
    print("\n" + "=" * 80)
    print("🚀 ML MODEL KARŞILAŞTIRMA ARACI")
    print("=" * 80)

    print("\n📋 YAPILANDIRMA:")
    print(f"   ├─ Dosya: {CONFIG['file_path']}")
    print(f"   ├─ Hedef Sütun: {CONFIG['target_column']}")
    print(f"   ├─ Ignore Sütunlar: {CONFIG['ignore_columns']}")
    print(f"   ├─ Seçili Özellik İndeksleri: {CONFIG['selected_features']}")
    print(f"   ├─ Test Oranı: {CONFIG['test_size']}")
    print(f"   └─ Random State: {CONFIG['random_state']}\n")

    try:
        # Dosyayı yükle
        file_path = CONFIG['file_path']

        print("📂 Veri yükleniyor...")
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Desteklenmeyen dosya formatı: {file_path}")

        print(f"✅ Veri yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun\n")

        # Analizi çalıştır
        Universal_YZ_With_Config(df, CONFIG)

    except FileNotFoundError:
        print(f"\n❌ HATA: Dosya bulunamadı: {CONFIG['file_path']}")
        print("   Lütfen dosya yolunu kontrol edin.\n")
    except Exception as e:
        print(f"\n❌ HATA OLUŞTU!")
        print(f"   {str(e)}\n")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()



import os

# =============================================================================
# run_experiment / ExperimentConfig  (compare_*.py scriptleri için)
# =============================================================================

from dataclasses import dataclass
from sklearn.decomposition import PCA as _PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as _LDA


@dataclass
class ExperimentConfig:
    test_size: float = 0.2
    random_state: int = 42


def _run_space(X_arr, y, cfg, transformer=None):
    """
    X_arr üzerinde tüm modelleri çalıştırır; transformer verilmişse
    ölçeklendirme sonrası fit (train) / transform (train+test) uygular.
    Returns {model_name: {metric: value}} ya da None (hata durumunda).
    """
    from sklearn.model_selection import train_test_split as _split
    from sklearn.preprocessing import MinMaxScaler as _Scaler

    try:
        Xtr, Xte, ytr, yte = _split(
            X_arr, y,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=y,
        )
    except ValueError:
        return None

    sc = _Scaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)

    if transformer is not None:
        try:
            Xtr_s = transformer.fit_transform(Xtr_s, ytr)
            Xte_s = transformer.transform(Xte_s)
        except Exception:
            return None

    n_cls = len(np.unique(y))
    avg   = 'binary' if n_cls == 2 else 'macro'

    n_neg = np.sum(ytr == 0)
    n_pos = np.sum(ytr == 1)
    xgb_w = float(n_neg / n_pos) if n_pos > 0 else 1.0

    _models = {
        'GBC':    GradientBoostingClassifier(random_state=cfg.random_state),
        'GNB':    GaussianNB(),
        'LDA':    LinearDiscriminantAnalysis(),
        'LOGREG': LogisticRegression(max_iter=1000, random_state=cfg.random_state,
                                     class_weight='balanced'),
        'RFC':    RandomForestClassifier(random_state=cfg.random_state,
                                         class_weight='balanced'),
        'SVC':    svm.SVC(kernel='rbf', C=1.0, random_state=cfg.random_state,
                          class_weight='balanced'),
        'XGBC':   XGBClassifier(use_label_encoder=False, eval_metric='logloss',
                                verbosity=0, random_state=cfg.random_state,
                                scale_pos_weight=xgb_w),
    }

    results    = {}
    preds_pool = []
    for name, model in _models.items():
        try:
            model.fit(Xtr_s, ytr)
            preds = model.predict(Xte_s)
        except Exception:
            preds = np.zeros(len(yte), dtype=int)
        results[name] = {
            'Accuracy':  accuracy_score(yte, preds),
            'Precision': precision_score(yte, preds, average=avg, zero_division=0),
            'Recall':    recall_score(yte, preds, average=avg, zero_division=0),
            'F1 Score':  f1_score(yte, preds, average=avg, zero_division=0),
        }
        preds_pool.append(preds)

    hybrid = (np.array(preds_pool).sum(axis=0) > len(_models) / 2).astype(int)
    results['HYBRID'] = {
        'Accuracy':  accuracy_score(yte, hybrid),
        'Precision': precision_score(yte, hybrid, average=avg, zero_division=0),
        'Recall':    recall_score(yte, hybrid, average=avg, zero_division=0),
        'F1 Score':  f1_score(yte, hybrid, average=avg, zero_division=0),
    }
    return results


def run_experiment(df: pd.DataFrame, selected_idx: list, cfg: ExperimentConfig) -> pd.DataFrame:
    """
    df'nin son kolonu hedef, geri kalanı özellik kabul edilir.
    selected_idx: 0-tabanlı özellik indeksleri (SELECTED space için).
    4 space çalıştırır: ALL / SELECTED / PCA / LDA
    Returns DataFrame: Model, FeatureSpace, # Features, Accuracy, Precision, Recall, F1 Score
    """
    from sklearn.preprocessing import LabelEncoder as _LE

    X  = df.iloc[:, :-1].values.astype(float)
    y  = _LE().fit_transform(df.iloc[:, -1].values)

    n_feat   = X.shape[1]
    n_sel    = len(selected_idx)
    n_cls    = len(np.unique(y))
    n_pca    = min(n_sel, X.shape[0] - 1, n_feat)
    n_lda    = max(1, min(n_cls - 1, n_feat))

    X_sel = X[:, selected_idx]

    spaces = {
        'ALL':      (X,     None),
        'SELECTED': (X_sel, None),
        'PCA':      (X,     _PCA(n_components=n_pca, random_state=cfg.random_state)),
        'LDA':      (X,     _LDA(n_components=n_lda)),
    }

    MODEL_ORDER = ['GBC', 'GNB', 'HYBRID', 'LDA', 'LOGREG', 'RFC', 'SVC', 'XGBC']
    SPACE_ORDER = ['ALL', 'SELECTED', 'PCA', 'LDA']

    rows = []
    for space_name, (X_sp, trf) in spaces.items():
        res = _run_space(X_sp, y, cfg, trf)
        if res is None:
            continue
        n_f = (X_sp.shape[1] if trf is None
               else (n_pca if space_name == 'PCA' else n_lda))
        for m in MODEL_ORDER:
            if m in res:
                rows.append({'Model': m, 'FeatureSpace': space_name,
                             '# Features': n_f, **res[m]})

    out = pd.DataFrame(rows)
    out['Model']        = pd.Categorical(out['Model'],        categories=MODEL_ORDER, ordered=True)
    out['FeatureSpace'] = pd.Categorical(out['FeatureSpace'], categories=SPACE_ORDER, ordered=True)
    return out