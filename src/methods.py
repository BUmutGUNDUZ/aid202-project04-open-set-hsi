"""Bilinmeyen tespiti için yöntemler. Yüksek skor = daha bilinmeyen.

Dedektörler: fit(X_train, y_train), ardından score(X).
Yalnızca ilgili bütçenin bilinen eğitim piksellerini fit'e verin.
Etiket 0 veya saklanan sınıflar eğitim verisine dahil edilmemeli.

Birleştirici piksel değil, iki yöntemin hazır skorlarını alır. Normalizasyon
yalnızca bilinen referans skorlarından öğrenilir; testte tekrar öğrenilmez.
Buradaki varsayılanlar başlangıç ayarlarıdır, ortak deney kararı değildir.
"""

import numbers

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from sklearn.base import BaseEstimator
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


def _features(values, name):
    """Float dönüşümü uint16 piksel değerlerinde çıkarma taşmasını önler."""
    raw = np.asarray(values)
    if raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} sayısal bir özellik matrisi olmalı.')
    X = raw.astype(np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f'{name} boş olmayan iki boyutlu bir matris olmalı.')
    if not np.isfinite(X).all():
        raise ValueError(f'{name} NaN veya sonsuz değer içeremez.')
    return X


def _training_data(X_train, y_train, standardize):
    X = _features(X_train, 'X_train')
    y = np.asarray(y_train)
    if (y.ndim != 1 or len(y) != len(X) or y.dtype.kind not in 'iu'
            or np.any(y <= 0)):
        raise ValueError('y_train her piksel için pozitif, tam sayı sınıf etiketi içermeli.')
    if len(X) < 2:
        raise ValueError('En az iki eğitim örneği gerekli.')
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError('standardize True veya False olmalı.')
    # False durumunda yalnızca merkezleme yapılır; birim ölçekleme yapılmaz.
    scaler = StandardScaler(with_std=bool(standardize)).fit(X)
    Z = scaler.transform(X)
    if not np.any(np.var(Z, axis=0) > 0):
        raise ValueError('Eğitim örnekleri tamamen aynı; değişkenlik gerekli.')
    return Z, y, scaler


class _FeatureDetector(BaseEstimator):
    def _transform(self, X):
        check_is_fitted(self, ['scaler_', 'n_features_in_', 'classes_'])
        X = _features(X, 'X')
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Özellik/bant sayısı eğitim verisiyle aynı olmalı.')
        return self.scaler_.transform(X)


class PCADetector(_FeatureDetector):
    """Bilinen sınıflar üzerinde tek PCA; skor = bant başına ortalama hata karesi.

    n_components: Pozitif tam sayı veya (0, 1) arasında açıklanan varyans hedefi.
    Örneğin 0.95, eğitim varyansının en az %95'ini tutan bileşenleri seçer.
    standardize=True ise hata eğitimden öğrenilen standartlaştırılmış uzayda
    ölçülür. False ise merkezlenmiş ham ölçüm uzayında ölçülür.

    Bütün özellikleri tutan PCA her girdiyi yeniden oluşturabilir; böyle bir
    ayarda hata vermek, sessizce işlevsiz reddetme skoru üretmeyi önler.
    n_components_ seçilen gerçek bileşen sayısını kaydetmek için kullanılabilir.
    """

    def __init__(self, n_components=0.95, standardize=True):
        self.n_components = n_components
        self.standardize = standardize

    def fit(self, X_train, y_train):
        Z, y, scaler = _training_data(X_train, y_train, self.standardize)
        maximum = min(Z.shape[0] - 1, Z.shape[1] - 1)
        if maximum < 1:
            raise ValueError('PCA hata yöntemi için en az iki özellik gerekli.')
        value = self.n_components
        if isinstance(value, (bool, np.bool_)):
            raise ValueError('n_components tam sayı veya varyans oranı olmalı.')
        if isinstance(value, numbers.Integral):
            if not 1 <= value <= maximum:
                raise ValueError(f'n_components 1 ile {maximum} arasında olmalı.')
            value = int(value)
        elif isinstance(value, numbers.Real) and np.isfinite(value) and 0 < value < 1:
            value = float(value)
        else:
            raise ValueError('n_components pozitif tam sayı veya (0, 1) oranı olmalı.')
        pca = PCA(n_components=value, svd_solver='full').fit(Z)
        if pca.n_components_ > maximum:
            raise ValueError('PCA tüm özellikleri tutuyor; daha az bileşen/varyans oranı seçin.')
        self.pca_ = pca
        self.scaler_ = scaler
        self.n_features_in_ = Z.shape[1]
        self.classes_ = np.unique(y)
        self.n_components_ = int(pca.n_components_)
        return self

    def score(self, X):
        Z = self._transform(X)
        reconstructed = self.pca_.inverse_transform(self.pca_.transform(Z))
        return np.mean(np.square(Z - reconstructed), axis=1)


class MahalanobisDetector(_FeatureDetector):
    """Ledoit-Wolf kovaryansı ile kare Mahalanobis uzaklığı.

    mode='global': tüm bilinen eğitim örnekleri için tek dağılım (RX türü).
    mode='classwise': sınıf başına dağılım; skor en küçük sınıf uzaklığıdır.
    Bu iki seçenek aynı yöntem değildir; raporda kullanılanı açıkça belirtin.

    Ledoit-Wolf az örnekte kovaryansı düzenlileştirir. ridge, ortalama varyans
    ile çarpılıp köşegene eklenir; tekil yönlerde sıfır uzaklığı önler.
    Cholesky çözümü kullanılır; kovaryansın elle tersi alınmaz.
    """

    def __init__(self, mode='global', standardize=True, ridge=1e-6):
        self.mode = mode
        self.standardize = standardize
        self.ridge = ridge

    def fit(self, X_train, y_train):
        if self.mode not in ('global', 'classwise'):
            raise ValueError("mode 'global' veya 'classwise' olmalı.")
        if (not isinstance(self.ridge, numbers.Real)
                or not np.isfinite(self.ridge) or self.ridge <= 0):
            raise ValueError('ridge pozitif ve sonlu olmalı.')
        Z, y, scaler = _training_data(X_train, y_train, self.standardize)
        classes = np.unique(y)
        groups = [Z] if self.mode == 'global' else [Z[y == c] for c in classes]
        locations, covariances, factors = [], [], []
        for group in groups:
            if len(group) < 2:
                raise ValueError('Her kovaryans dağılımı için en az iki örnek gerekli.')
            estimator = LedoitWolf(store_precision=False).fit(group)
            covariance = estimator.covariance_.copy()
            variance = float(np.trace(covariance) / Z.shape[1])
            if not np.isfinite(variance) or variance <= 0:
                raise ValueError('Kovaryans grubu tamamen sabit; değişkenlik gerekli.')
            covariance.flat[::Z.shape[1] + 1] += float(self.ridge) * variance
            factors.append(cholesky(covariance, lower=True))
            locations.append(estimator.location_.copy())
            covariances.append(covariance)
        self.locations_ = np.asarray(locations)
        self.covariances_ = np.asarray(covariances)
        self.cholesky_factors_ = factors
        self.scaler_ = scaler
        self.n_features_in_ = Z.shape[1]
        self.classes_ = classes
        return self

    def score(self, X):
        Z = self._transform(X)
        # Her dağılım sırayla değerlendirilir; piksel x sınıf x bant dizisi yok.
        nearest = np.full(len(Z), np.inf)
        for location, factor in zip(self.locations_, self.cholesky_factors_):
            whitened = solve_triangular(factor, (Z - location).T, lower=True)
            squared_distance = np.sum(np.square(whitened), axis=0)
            nearest = np.minimum(nearest, squared_distance)
        return nearest


def _score_pair(centroid_scores, pca_scores):
    columns = []
    for name, values in [('centroid_scores', centroid_scores), ('pca_scores', pca_scores)]:
        raw = np.asarray(values)
        if raw.dtype.kind not in 'iuf':
            raise ValueError(f'{name} sayısal olmalı.')
        scores = raw.astype(np.float64)
        if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
            raise ValueError(f'{name} sonlu değerlerden oluşan, boş olmayan 1B dizi olmalı.')
        columns.append(scores)
    if len(columns[0]) != len(columns[1]):
        raise ValueError('İki skor dizisi aynı pikselleri, aynı sırayla içermeli.')
    return np.column_stack(columns)


class WeightedScoreCombiner(BaseEstimator):
    """Hazır merkez uzaklığı ve PCA skorlarını sabit ağırlıklarla birleştirir.

    fit(centroid_reference, pca_reference): bilinen referans skorlarını alır.
    score(centroid_scores, pca_scores): sabit dönüşümle yeni skorları birleştirir.

    normalization='zscore': referans ortalama/std ile iki puanı ölçekler.
    'none': ölçeklemeden birleştirir. Sabit referans bileşeninde std yerine 1
    kullanılır; bu durum constant_components_ ile görülebilir.

    Önerilen referans bilinen doğrulama örnekleridir. Bu, PCA/RF'ye ek eğitim
    vermez; yalnızca skor dönüşümünü belirler. Eşik yine bilinen doğrulamada
    seçilir. Bilinmeyen veya test skorlarıyla fit çağırmayın. 0.5 ağırlık ve
    zscore başlangıç seçenekleridir; nihai deney ayarı olarak kabul etmeyin.
    Bu sınıf Sude'nin merkez yöntemini yeniden eğitmez veya değiştirmez.
    """

    def __init__(self, centroid_weight=0.5, normalization='zscore'):
        self.centroid_weight = centroid_weight
        self.normalization = normalization

    def fit(self, centroid_reference, pca_reference):
        weight = self.centroid_weight
        if (not isinstance(weight, numbers.Real) or not np.isfinite(weight)
                or not 0 <= weight <= 1):
            raise ValueError('centroid_weight 0 ile 1 arasında olmalı.')
        if self.normalization not in ('zscore', 'none'):
            raise ValueError("normalization 'zscore' veya 'none' olmalı.")
        scores = _score_pair(centroid_reference, pca_reference)
        if len(scores) < 2:
            raise ValueError('Normalizasyon için en az iki bilinen referans örneği gerekli.')
        scaler = StandardScaler(with_mean=self.normalization == 'zscore',
                                with_std=self.normalization == 'zscore').fit(scores)
        self.scaler_ = scaler
        self.weights_ = np.array([float(weight), 1 - float(weight)])
        self.constant_components_ = np.ptp(scores, axis=0) == 0
        return self

    def score(self, centroid_scores, pca_scores):
        check_is_fitted(self, ['scaler_', 'weights_'])
        scores = _score_pair(centroid_scores, pca_scores)
        return self.scaler_.transform(scores) @ self.weights_
