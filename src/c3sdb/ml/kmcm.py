"""K-means clustering with multiple estimators (KMCMulti) ensemble estimator."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.svm import SVR


class KMCMulti(RegressorMixin, BaseEstimator):
    """Split samples into clusters with K-means, then fit a separate regressor on each cluster.

    Parameters
    ----------
    n_clusters : int
        number of clusters to fit
    seed : int
        random seed of the clustering
    use_estimator : sklearn regressor, optional
        regressor that is cloned for each cluster, ``SVR()`` by default
    estimator_params : sequence of dict, optional
        parameters to set on the regressor of each cluster, one dictionary per cluster
    """

    def __init__(
        self,
        n_clusters: int,
        seed: int = 69,
        use_estimator: Any = None,
        estimator_params: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.seed = seed
        self.n_clusters = n_clusters
        self.use_estimator = use_estimator
        self.estimator_params = estimator_params

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> KMCMulti:
        """Fit the clustering and one regressor per cluster.

        Parameters
        ----------
        X : array of float
            features, one row per sample
        y : array of float
            targets

        Returns
        -------
        self : KMCMulti
            the fitted regressor
        """
        params = [{}] * self.n_clusters if self.estimator_params is None else self.estimator_params
        if len(params) != self.n_clusters:
            raise ValueError(f"Got parameters for {len(params)} estimators but there are {self.n_clusters} clusters")
        estimator = SVR() if self.use_estimator is None else self.use_estimator

        self.kmeans_ = KMeans(n_clusters=self.n_clusters, random_state=self.seed).fit(X)
        self.cluster_sizes_ = np.bincount(self.kmeans_.labels_, minlength=self.n_clusters).tolist()
        self.estimators_ = []
        for cluster in range(self.n_clusters):
            in_cluster = self.kmeans_.labels_ == cluster
            self.estimators_.append(clone(estimator).set_params(**params[cluster]).fit(X[in_cluster], y[in_cluster]))
        return self

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Predict each sample with the regressor of the cluster it is nearest to.

        Parameters
        ----------
        X : array of float
            features, one row per sample

        Returns
        -------
        y : array of float
            predicted values
        """
        clusters = self.kmeans_.predict(X)
        y = np.empty(len(X))
        for cluster in np.unique(clusters):
            in_cluster = clusters == cluster
            y[in_cluster] = self.estimators_[cluster].predict(X[in_cluster])
        return y


def kmcm_p_grid(n_clusters: Iterable[int], est_params: Mapping[str, Sequence[Any]]) -> list[dict[str, list[Any]]]:
    """Generate a parameter grid for hyperparameter tuning of KMCMulti with GridSearchCV.

    Parameters
    ----------
    n_clusters : iterable of int
        numbers of clusters to try
    est_params : dict of str to sequence
        values to try for the parameters of the individual estimators, in the style of the GridSearchCV parameter grid

    Returns
    -------
    p_grid : list of dict
        parameter grid for use with GridSearchCV, with every combination of estimator parameters across the clusters
    """
    combinations = [dict(zip(est_params, values, strict=True)) for values in product(*est_params.values())]
    return [
        {"n_clusters": [n], "estimator_params": [list(params) for params in product(combinations, repeat=n)]}
        for n in n_clusters
    ]
