"""Çok sınıflı değerlendirici (B3b ön kaydı). İkili değerlendiriciyle (yz_algorithms.train_models_given_split) aynı
7 sınıflandırıcı ve hiperparametreler; HYBRID = çoğunluk (plurality) oyu. Ölçekleme yalnız eğitim katında;
eğitim ≤4000 tabakalı alt örnek."""
import os, sys
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from yz_algorithms import build_base_models, SCALED_MODELS  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "Casper_t_v2", "R2", "code"))
from casper_core import stratified_subsample  # noqa: E402

CAP = 4000


def majority(ytr, yte):
    vals, cnt = np.unique(ytr, return_counts=True); c = vals[np.argmax(cnt)]
    pred = np.full(len(yte), c)
    return dict(ACCU=accuracy_score(yte, pred), F1_S=f1_score(yte, pred, average="macro", zero_division=0), AUC=0.5)


def evaluate_mc(Xtr, Xte, ytr, yte, random_state=42):
    """Xtr, Xte: numpy; y: 0..C-1 tamsayı. Döner {clf: {ACCU, F1_S, AUC}}."""
    if len(ytr) > CAP:
        idx = stratified_subsample(ytr.astype(float), CAP, random_state); Xtr, ytr = Xtr[idx], ytr[idx]
    sc = MinMaxScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    classes = np.unique(ytr); res, pool = {}, []
    for name, model in build_base_models(random_state=random_state, xgb_scale_weight=1).items():
        a, b = (Xtr_s, Xte_s) if name in SCALED_MODELS else (Xtr, Xte)
        model.fit(a, ytr); pred = model.predict(b); pool.append(pred)
        auc = np.nan
        if hasattr(model, "predict_proba") and len(classes) == len(np.unique(yte)):
            try:
                auc = roc_auc_score(yte, model.predict_proba(b), multi_class="ovr", labels=classes)
            except ValueError:
                pass
        res[name] = dict(ACCU=accuracy_score(yte, pred), F1_S=f1_score(yte, pred, average="macro", zero_division=0), AUC=auc)
    P = np.array(pool)
    vote = np.array([np.bincount(P[:, j].astype(int), minlength=int(classes.max()) + 1).argmax() for j in range(P.shape[1])])
    res["HYBRID"] = dict(ACCU=accuracy_score(yte, vote), F1_S=f1_score(yte, vote, average="macro", zero_division=0), AUC=np.nan)
    return res
