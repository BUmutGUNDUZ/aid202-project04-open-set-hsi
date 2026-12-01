"""Project 04 değerlendirmesi. Yüksek skor = daha bilinmeyen.

Eşik, bilinen doğrulama örnekleriyle seçilir; testten yeniden hesaplanmaz.
Etiket 0 değerlendirilmez. Girdiler aynı piksel sırasındaki tek boyutlu dizilerdir.
"""

import math
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def _vector(values, name, integer=False):
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} tek boyutlu olmalı; boyut: {array.shape}")
    if integer and array.dtype.kind not in "iu":
        raise ValueError(f"{name} tam sayı etiketleri içermeli.")
    return array if integer else array.astype(float)


def _class_ids(values, name):
    array = _vector(values, name, integer=True)
    if len(array) == 0 or np.any(array <= 0):
        raise ValueError(f"{name} boş olamaz; sınıf numaraları pozitif olmalı.")
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} tekrarlanan sınıf içeriyor.")
    return array


def calibrate_threshold(validation_scores, y_validation, known_classes, target_frr=0.05):
    """Bilinen doğrulama örneklerinden bir reddetme eşiği seç.

    Reddetme kuralı: score > threshold.
    En fazla floor(target_frr * n_validation) örneği reddedecek eşik seçilir.
    Eşit skorlar nedeniyle gerçek oran hedeften düşük kalabilir.
    Doğrulamada bilinmeyen sınıf varsa hata verir; label 0 yok sayılır.
    """
    known = _class_ids(known_classes, "known_classes")
    y = _vector(y_validation, "y_validation", integer=True)
    scores = _vector(validation_scores, "validation_scores")
    if len(y) != len(scores):
        raise ValueError("Doğrulama etiketi ve skor sayıları eşit olmalı.")
    if not np.isfinite(target_frr) or not 0 <= target_frr < 1:
        raise ValueError("target_frr, 0 dahil ve 1 hariç aralıkta olmalı.")

    valid = y != 0
    y, scores = y[valid], scores[valid]
    if len(y) == 0:
        raise ValueError("Etiketli doğrulama örneği yok.")
    if not np.all(np.isin(y, known)):
        raise ValueError("Doğrulama kümesinde bilinmeyen/beklenmeyen sınıf var.")
    if not np.all(np.isin(known, y)):
        raise ValueError("Bazı bilinen sınıflar doğrulama kümesinde bulunmuyor.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Etiketli doğrulama skorlarında NaN veya sonsuz değer var.")

    allowed = math.floor(float(target_frr) * len(scores) + 1e-12)
    threshold = float(np.sort(scores)[len(scores) - allowed - 1])
    return {
        "threshold": threshold,
        "n_val_known": int(len(scores)),
        "target_val_false_rejection_rate": float(target_frr),
        "actual_val_false_rejection_rate": float(np.mean(scores > threshold)),
    }


def evaluate_open_set(y_true, known_predictions, anomaly_scores,
                      known_classes, unknown_classes, threshold):
    """Bir senaryonun test sonuçlarını hesapla.

    known_predictions: Reddetme uygulanmamış, bilinen sınıflar arasındaki
    sınıflandırıcı tahmini. Örneğin Random Forest.predict(X_test).
    anomaly_scores: Aynı piksellerdeki sürekli bilinmeyenlik skorları.
    threshold: Daha önce calibrate_threshold ile seçilen sabit eşik.

    Proje protokolü gereği tanımlanan her bilinen/bilinmeyen sınıfın testte
    temsil edilmesi gerekir. Eksik sınıf varsa sessizce ölçü üretmek yerine
    hata verilir. Bu kontrol veri ayrımındaki sorunları erken yakalar.
    """
    known = _class_ids(known_classes, "known_classes")
    unknown = _class_ids(unknown_classes, "unknown_classes")
    if np.intersect1d(known, unknown).size:
        raise ValueError("Bilinen ve bilinmeyen sınıflar çakışamaz.")
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold sonlu bir sayı olmalı.")

    y = _vector(y_true, "y_true", integer=True)
    predictions = _vector(known_predictions, "known_predictions", integer=True)
    scores = _vector(anomaly_scores, "anomaly_scores")
    if not len(y) == len(predictions) == len(scores):
        raise ValueError("Test etiketleri, tahminleri ve skorları aynı uzunlukta olmalı.")

    valid = y != 0
    n_ignored = int(np.sum(~valid))
    y, predictions, scores = y[valid], predictions[valid], scores[valid]
    declared = np.concatenate([known, unknown])
    if len(y) == 0 or not np.all(np.isin(y, declared)):
        raise ValueError("Test etiketleri boş veya senaryoda tanımlanmamış sınıf var.")
    missing = declared[~np.isin(declared, y)]
    if missing.size:
        raise ValueError(f"Testte örneği olmayan sınıflar var: {missing.tolist()}")
    if not np.all(np.isin(predictions, known)):
        raise ValueError("known_predictions yalnızca bilinen sınıf tahminleri içermeli.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Etiketli test skorlarında NaN veya sonsuz değer var.")

    is_known = np.isin(y, known)
    is_unknown = np.isin(y, unknown)
    rejected = scores > threshold
    final_predictions = predictions.astype(np.int64, copy=True)
    final_predictions[rejected] = -1  # Birleşik 'bilinmeyen' tahmini.

    # Reddedilen bilinenler burada tutulur ve hata olarak hesaba katılır.
    known_f1 = f1_score(y[is_known], final_predictions[is_known],
                       labels=known.tolist(), average="macro", zero_division=0)
    closed_f1 = f1_score(y[is_known], predictions[is_known],
                        labels=known.tolist(), average="macro", zero_division=0)
    return {
        "threshold": threshold,
        "auroc": float(roc_auc_score(is_unknown, scores)),
        "known_macro_f1": float(known_f1),
        "closed_set_known_macro_f1": float(closed_f1),
        "unknown_precision": float(precision_score(is_unknown, rejected, zero_division=0)),
        "unknown_recall": float(recall_score(is_unknown, rejected, zero_division=0)),
        "known_false_rejection_rate": float(np.mean(rejected[is_known])),
        "n_test_known": int(np.sum(is_known)),
        "n_test_unknown": int(np.sum(is_unknown)),
        "n_test_unlabeled_ignored": n_ignored,
        "n_predicted_unknown": int(np.sum(rejected)),
        "n_known_rejected": int(np.sum(rejected & is_known)),
    }
