"""Unknown-detection methods. Higher scores indicate greater unknownness.

Detectors expose fit(X_train, y_train), followed by score(X).
Fit only on known training pixels available under the current label budget.
Exclude label 0 and withheld classes from training data.

The combiner takes scores from two methods rather than pixel features.
Learn normalization from known reference scores only; never refit on test data.
Defaults follow the shared method settings recorded in configs/README.md.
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
    """Convert to float to prevent unsigned subtraction overflow in uint16 pixels."""
    raw = np.asarray(values)
    if raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a numeric feature matrix.')
    X = raw.astype(np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f'{name} must be a nonempty two-dimensional matrix.')
    if not np.isfinite(X).all():
        raise ValueError(f'{name} must not contain NaN or infinite values.')
    return X


def _training_data(X_train, y_train, standardize):
    X = _features(X_train, 'X_train')
    y = np.asarray(y_train)
    if (y.ndim != 1 or len(y) != len(X) or y.dtype.kind not in 'iu'
            or np.any(y <= 0)):
        raise ValueError('y_train must contain one positive integer class label per pixel.')
    if len(X) < 2:
        raise ValueError('At least two training samples are required.')
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError('standardize must be True or False.')
    # When False, center features without scaling them to unit variance.
    scaler = StandardScaler(with_std=bool(standardize)).fit(X)
    Z = scaler.transform(X)
    if not np.any(np.var(Z, axis=0) > 0):
        raise ValueError('Training samples are identical; nonzero variation is required.')
    return Z, y, scaler


class _FeatureDetector(BaseEstimator):
    def _transform(self, X):
        check_is_fitted(self, ['scaler_', 'n_features_in_', 'classes_'])
        X = _features(X, 'X')
        if X.shape[1] != self.n_features_in_:
            raise ValueError('The feature/band count must match the training data.')
        return self.scaler_.transform(X)


class PCADetector(_FeatureDetector):
    """Fit one PCA on known classes; score is mean squared error per band.

    n_components: A positive integer or an explained-variance target in (0, 1).
    For example, 0.95 retains components explaining at least 95% of training
    variance, as selected for the shared experiments. With standardize=True,
    compute mean squared errors in the standardized space learned from training
    data; otherwise report errors in squared raw measurement units.

    PCA retaining all features can reconstruct any input. Reject that setting
    instead of silently returning an ineffective rejection score.
    Use n_components_ to record the actual number of retained components.
    """

    def __init__(self, n_components=0.95, standardize=True):
        self.n_components = n_components
        self.standardize = standardize

    def fit(self, X_train, y_train):
        Z, y, scaler = _training_data(X_train, y_train, self.standardize)
        maximum = min(Z.shape[0] - 1, Z.shape[1] - 1)
        if maximum < 1:
            raise ValueError('PCA reconstruction error requires at least two features.')
        value = self.n_components
        if isinstance(value, (bool, np.bool_)):
            raise ValueError('n_components must be an integer or an explained-variance fraction.')
        if isinstance(value, numbers.Integral):
            if not 1 <= value <= maximum:
                raise ValueError(f'n_components must be between 1 and {maximum}.')
            value = int(value)
        elif isinstance(value, numbers.Real) and np.isfinite(value) and 0 < value < 1:
            value = float(value)
        else:
            raise ValueError('n_components must be a positive integer or a fraction in (0, 1).')
        pca = PCA(n_components=value, svd_solver='full').fit(Z)
        if pca.n_components_ > maximum:
            raise ValueError('PCA retains all features; select fewer components or a lower variance target.')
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
    """Squared Mahalanobis distance with Ledoit-Wolf covariance estimation.

    mode='global': one distribution for all known training samples (RX style).
    mode='classwise': one distribution per class; return the smallest distance.
    The shared experiments use global mode; classwise is an optional variant.

    Ledoit-Wolf regularizes covariance estimation with limited samples.
    Add ridge times the mean variance to the diagonal to avoid zero distance
    along singular directions. Use a Cholesky solve, not an explicit inverse.
    """

    def __init__(self, mode='global', standardize=True, ridge=1e-6):
        self.mode = mode
        self.standardize = standardize
        self.ridge = ridge

    def fit(self, X_train, y_train):
        if self.mode not in ('global', 'classwise'):
            raise ValueError("mode must be 'global' or 'classwise'.")
        if (not isinstance(self.ridge, numbers.Real)
                or not np.isfinite(self.ridge) or self.ridge <= 0):
            raise ValueError('ridge must be positive and finite.')
        Z, y, scaler = _training_data(X_train, y_train, self.standardize)
        classes = np.unique(y)
        groups = [Z] if self.mode == 'global' else [Z[y == c] for c in classes]
        locations, covariances, factors = [], [], []
        for group in groups:
            if len(group) < 2:
                raise ValueError('Each covariance distribution requires at least two samples.')
            estimator = LedoitWolf(store_precision=False).fit(group)
            covariance = estimator.covariance_.copy()
            variance = float(np.trace(covariance) / Z.shape[1])
            if not np.isfinite(variance) or variance <= 0:
                raise ValueError('The covariance group is constant; nonzero variation is required.')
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
        # Process distributions sequentially without a pixels x classes x bands array.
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
            raise ValueError(f'{name} must be numeric.')
        scores = raw.astype(np.float64)
        if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
            raise ValueError(f'{name} must be a nonempty 1D array of finite values.')
        columns.append(scores)
    if len(columns[0]) != len(columns[1]):
        raise ValueError('Both score arrays must describe the same pixels in the same order.')
    return np.column_stack(columns)


class WeightedScoreCombiner(BaseEstimator):
    """Combine existing centroid-distance and PCA scores with fixed weights.

    fit(centroid_reference, pca_reference): accept known reference scores.
    score(centroid_scores, pca_scores): apply the fixed score transformation.

    normalization='zscore': scale using reference means and standard deviations.
    'none': combine without scaling. Use a scale of 1 for constant reference
    components; inspect constant_components_ to identify them.

    The shared protocol uses known validation samples as the reference,
    zscore normalization, and weight 0.5. This determines the score transformation
    without adding training data to PCA or RF. Calibrate the threshold on known
    validation data as well. Never fit on unknown or test scores. This class
    consumes centroid scores without retraining the centroid method.
    """

    def __init__(self, centroid_weight=0.5, normalization='zscore'):
        self.centroid_weight = centroid_weight
        self.normalization = normalization

    def fit(self, centroid_reference, pca_reference):
        weight = self.centroid_weight
        if (not isinstance(weight, numbers.Real) or not np.isfinite(weight)
                or not 0 <= weight <= 1):
            raise ValueError('centroid_weight must be between 0 and 1.')
        if self.normalization not in ('zscore', 'none'):
            raise ValueError("normalization must be 'zscore' or 'none'.")
        scores = _score_pair(centroid_reference, pca_reference)
        if len(scores) < 2:
            raise ValueError('Normalization requires at least two known reference samples.')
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
