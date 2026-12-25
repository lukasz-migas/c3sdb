"""Trained CCS prediction model, stored as plain arrays and evaluated with numpy."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np
import numpy.typing as npt

from c3sdb.features import N_MQNS

FloatArray = npt.NDArray[np.float64]

# Rows evaluated at once, which bounds the memory taken by the kernel matrix
_BATCH_SIZE = 2048


@dataclass(frozen=True, eq=False)
class SupportVectorRegressor:
    """Fitted support vector regressor with an RBF kernel."""

    support_vectors: FloatArray
    dual_coef: FloatArray
    intercept: float
    gamma: float

    def predict(self, x: FloatArray) -> FloatArray:
        """Predict values for scaled features."""
        kernel = np.exp(-self.gamma * _squared_distances(x, self.support_vectors))
        return np.asarray(kernel @ self.dual_coef + self.intercept)


@dataclass(frozen=True, eq=False)
class CCSModel:
    """Trained CCS prediction model.

    Features are m/z, the one-hot encoded adduct and 42 MQNs. They are centered and scaled, assigned to the nearest
    K-means cluster, and evaluated by the support vector regressor that was trained on that cluster.

    Parameters
    ----------
    adducts : array of str
        adduct labels, in the order they are one-hot encoded
    mean, scale : array of float
        mean and standard deviation of each feature
    centers : array of float
        cluster centers, one row per cluster
    regressors : tuple of SupportVectorRegressor
        one regressor per cluster
    """

    adducts: npt.NDArray[np.str_]
    mean: FloatArray
    scale: FloatArray
    centers: FloatArray
    regressors: tuple[SupportVectorRegressor, ...]

    @classmethod
    def load(cls, path: str | Path) -> CCSModel:
        """Load a model from an npz file. Pickled content is refused."""
        with np.load(path, allow_pickle=False) as arrays:
            return cls(
                adducts=arrays["adducts"],
                mean=arrays["mean"],
                scale=arrays["scale"],
                centers=arrays["centers"],
                regressors=tuple(
                    SupportVectorRegressor(
                        support_vectors=arrays[f"support_vectors_{i}"],
                        dual_coef=arrays[f"dual_coef_{i}"],
                        intercept=float(arrays[f"intercept_{i}"]),
                        gamma=float(arrays[f"gamma_{i}"]),
                    )
                    for i in range(len(arrays["centers"]))
                ),
            )

    def save(self, path: str | Path) -> None:
        """Save the model to an npz file."""
        arrays: dict[str, npt.NDArray] = {
            "adducts": self.adducts,
            "mean": self.mean,
            "scale": self.scale,
            "centers": self.centers,
        }
        for i, regressor in enumerate(self.regressors):
            arrays[f"support_vectors_{i}"] = regressor.support_vectors
            arrays[f"dual_coef_{i}"] = regressor.dual_coef
            arrays[f"intercept_{i}"] = np.array(regressor.intercept)
            arrays[f"gamma_{i}"] = np.array(regressor.gamma)
        np.savez_compressed(path, **arrays)  # type: ignore[arg-type]

    def predict(self, mzs: npt.ArrayLike, adducts: npt.ArrayLike, mqns: npt.ArrayLike) -> FloatArray:
        """Predict CCS from features that were computed beforehand.

        Parameters
        ----------
        mzs : array-like of float
            m/z of each ion
        adducts : array-like of str
            adduct of each ion, must be one of the adducts of this model
        mqns : array-like of int
            MQNs of each ion, one row of 42 values per ion

        Returns
        -------
        ccs : array of float
            predicted CCS (in square angstrom)
        """
        mzs = np.asarray(mzs, dtype=np.float64)
        adducts = np.asarray(adducts, dtype=np.str_)
        encoded = adducts[:, np.newaxis] == self.adducts
        if not encoded.any(axis=1).all():
            unknown = sorted(set(adducts[~encoded.any(axis=1)].tolist()))
            raise ValueError(f"Adducts are not known to the model: {unknown}")
        features = np.column_stack([mzs, encoded, np.asarray(mqns, dtype=np.float64).reshape(-1, N_MQNS)])
        x = (features - self.mean) / self.scale
        ccs = np.empty(len(x))
        for start in range(0, len(x), _BATCH_SIZE):
            batch = x[start : start + _BATCH_SIZE]
            clusters = _squared_distances(batch, self.centers).argmin(axis=1)
            for cluster in np.unique(clusters):
                in_cluster = clusters == cluster
                ccs[start : start + _BATCH_SIZE][in_cluster] = self.regressors[cluster].predict(batch[in_cluster])
        return ccs


def _squared_distances(a: FloatArray, b: FloatArray) -> FloatArray:
    """Squared euclidean distances between every row of a and every row of b."""
    distances = (a**2).sum(axis=1)[:, np.newaxis] + (b**2).sum(axis=1) - 2 * a @ b.T
    return np.asarray(np.maximum(distances, 0))


@cache
def pretrained_model() -> CCSModel:
    """Load the model that is shipped with this package."""
    with as_file(files("c3sdb") / "pretrained" / "c3sdb_model.npz") as path:
        return CCSModel.load(path)
