"""Training data for the CCS prediction model, retrieved from the C3S.db database."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from c3sdb.features import N_MQNS, OTHER_ADDUCT, SUPPORTED_ADDUCTS
from c3sdb.ml.kmcm import KMCMulti
from c3sdb.model import CCSModel, SupportVectorRegressor


def _group_uncommon_adducts(adducts: npt.NDArray[np.str_]) -> npt.NDArray[np.str_]:
    """Replace adducts that are too rare to be encoded on their own with a single label."""
    return np.where(np.isin(adducts, SUPPORTED_ADDUCTS), adducts, OTHER_ADDUCT)


class C3SD:
    """Training data from the C3S.db database.

    Retrieves the data (optionally only from some sources), produces the features, splits them into training and test
    sets, and centers and scales them. The methods have to be called in the order ``assemble_features``,
    ``train_test_split``, ``center_and_scale``.

    Parameters
    ----------
    db_path : str or Path
        path to the C3S.db database file
    datasets : str or sequence of str, optional
        source dataset(s) to use, all of them by default
    seed : int
        random seed used to split the data

    Attributes
    ----------
    g_id_, cmpd_, mz_, adduct_, ccs_, src_, smi_, cls_lab_ : array
        identifier, name, m/z, adduct, CCS, source, SMILES and rough chemical class of each entry
    mqn_ : array
        MQNs of each entry
    N_ : int
        number of entries
    datasets_ : str or list of C3SD
        name of the source if ``datasets`` is a single name, otherwise a separate object for each of the sources
    X_, y_, n_features_ : array, array, int
        features, labels and number of features, set by ``assemble_features``
    OHEncoder_ : OneHotEncoder
        encoder of the adducts, set by ``assemble_features``
    X_train_, y_train_, N_train_, X_test_, y_test_, N_test_ : array, array, int
        training and test sets and their sizes, set by ``train_test_split``
    SSSplit_ : StratifiedShuffleSplit
        splitter, set by ``train_test_split``
    SScaler_ : StandardScaler
        scaler fitted on the training set, set by ``center_and_scale``
    X_train_ss_, X_test_ss_ : array
        centered and scaled features, set by ``center_and_scale``
    """

    def __init__(self, db_path: str | Path, datasets: str | Sequence[str] = (), seed: int = 69) -> None:
        self.db_path_, self.seed_ = db_path, seed
        single_dataset = isinstance(datasets, str)
        datasets = [datasets] if isinstance(datasets, str) else list(datasets)
        # everything comes from one query, so that MQNs cannot be assigned to the wrong entry
        query = (
            "SELECT master.g_id, name, mz, adduct, ccs, src_tag, smi, chem_class_label, mqns.* "
            "FROM master INNER JOIN mqns ON mqns.g_id = master.g_id WHERE smi IS NOT NULL"
        )
        if datasets:
            query += f" AND src_tag IN ({','.join('?' * len(datasets))})"
        with closing(sqlite3.connect(db_path)) as con:
            rows = con.execute(f"{query} ORDER BY master.rowid", datasets).fetchall()
        if not rows:
            raise ValueError(f"Database {str(db_path)!r} has no entries for datasets: {datasets or 'all'}")
        g_ids, names, mzs, adducts, ccss, srcs, smis, cls_labs, _, *mqns = zip(*rows, strict=True)
        self.g_id_, self.cmpd_, self.adduct_ = np.array(g_ids), np.array(names), np.array(adducts)
        self.mz_, self.ccs_ = np.array(mzs), np.array(ccss)
        self.src_, self.smi_, self.cls_lab_ = np.array(srcs), np.array(smis), np.array(cls_labs)
        self.mqn_ = np.array(mqns).T
        self.N_ = len(rows)
        self.datasets_: str | list[C3SD] = (
            datasets[0] if single_dataset else [C3SD(db_path, src, seed) for src in datasets or dict.fromkeys(srcs)]
        )

        self.n_features_: int | None = None
        self.N_train_: int | None = None
        self.N_test_: int | None = None
        self.SSSplit_: StratifiedShuffleSplit | None = None
        self.X_: Any = None
        self.y_: Any = None
        self.OHEncoder_: OneHotEncoder | None = None
        self.X_train_: Any = None
        self.y_train_: Any = None
        self.X_test_: Any = None
        self.y_test_: Any = None
        self.SScaler_: StandardScaler | None = None
        self.X_train_ss_: Any = None
        self.X_test_ss_: Any = None

    def assemble_features(
        self, encoded_adduct: bool = True, mqn_indices: Literal["all"] | Sequence[int] | None = "all"
    ) -> None:
        """Combine m/z, one-hot encoded adducts and MQNs into features, also for each of the objects in ``datasets_``.

        Parameters
        ----------
        encoded_adduct : bool
            include the encoded adduct
        mqn_indices : "all" or sequence of int, optional
            indices of the MQNs to include, or None to leave them out
        """
        columns = [self.mz_.reshape(-1, 1)]
        self.OHEncoder_ = None
        if encoded_adduct:
            self.OHEncoder_ = OneHotEncoder(sparse_output=False)
            columns.append(self.OHEncoder_.fit_transform(_group_uncommon_adducts(self.adduct_).reshape(-1, 1)))
        if mqn_indices == "all":
            columns.append(self.mqn_)
        elif mqn_indices:
            columns.append(self.mqn_[:, list(mqn_indices)])
        self.X_ = np.hstack(columns)
        self.y_ = self.ccs_
        self.n_features_ = self.X_.shape[1]
        if not isinstance(self.datasets_, str):
            for dataset in self.datasets_:
                dataset.assemble_features(encoded_adduct=encoded_adduct, mqn_indices=mqn_indices)

    def train_test_split(self, stratify: Literal["source", "ccs"], test_frac: float = 0.2) -> None:
        """Shuffle the data and split it into training and test sets.

        Parameters
        ----------
        stratify : "source" or "ccs"
            keep the proportions of the data sources, or the rough distribution of CCS, the same in both sets
        test_frac : float
            fraction of the data to reserve as the test set
        """
        if self.X_ is None or self.y_ is None:
            raise RuntimeError("assemble_features() must be called before train_test_split()")
        if stratify not in ("source", "ccs"):
            raise ValueError(f"stratify={stratify!r} is invalid, must be 'source' or 'ccs'")
        categories = self.src_ if stratify == "source" else self._get_categorical_y(self.y_)
        self.SSSplit_ = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=self.seed_)
        train, test = next(self.SSSplit_.split(self.X_, categories))
        self.X_train_, self.X_test_ = self.X_[train], self.X_[test]
        self.y_train_, self.y_test_ = self.y_[train], self.y_[test]
        self.N_train_, self.N_test_ = len(train), len(test)

    @staticmethod
    def _get_categorical_y(y: npt.NDArray[np.float64]) -> npt.NDArray[np.intp]:
        """Bin labels at their quartiles and at the midpoints between the quartiles."""
        q1, q2, q3 = np.percentile(y, [25, 50, 75])
        return np.digitize(y, [q1, (q1 + q2) / 2, q2, (q2 + q3) / 2, q3])

    def center_and_scale(self) -> None:
        """Scale features so that each has a mean of 0 and variance of 1 in the training set."""
        if self.X_train_ is None:
            raise RuntimeError("train_test_split() must be called before center_and_scale()")
        self.SScaler_ = StandardScaler()
        self.X_train_ss_ = self.SScaler_.fit_transform(self.X_train_)
        self.X_test_ss_ = self.SScaler_.transform(self.X_test_)

    def export_model(self, estimator: KMCMulti) -> CCSModel:
        """Convert an estimator that was trained on this data to a model that does not need scikit-learn.

        Parameters
        ----------
        estimator : KMCMulti
            estimator fitted on ``X_train_ss_`` and ``y_train_``, made of SVR with an RBF kernel

        Returns
        -------
        model : CCSModel
            model that can be saved, or passed to ``c3sdb.predict_ccs``
        """
        if self.OHEncoder_ is None or self.SScaler_ is None:
            raise RuntimeError("Encoded adducts and center_and_scale() are needed to export a model")
        n_adducts = len(self.OHEncoder_.categories_[0])
        if len(self.SScaler_.mean_) != 1 + n_adducts + N_MQNS:
            raise ValueError("Only models that use all of the MQNs can be exported")
        if not all(isinstance(svr, SVR) and svr.kernel == "rbf" for svr in estimator.estimators_):
            raise ValueError("Only SVR estimators with an RBF kernel can be exported")
        return CCSModel(
            adducts=self.OHEncoder_.categories_[0].astype(np.str_),
            mean=self.SScaler_.mean_,
            scale=self.SScaler_.scale_,
            centers=estimator.kmeans_.cluster_centers_,
            regressors=tuple(
                SupportVectorRegressor(
                    support_vectors=svr.support_vectors_,
                    dual_coef=svr.dual_coef_[0],
                    intercept=float(svr.intercept_[0]),
                    gamma=float(svr._gamma),  # numeric value, also when the parameter is "scale" or "auto"
                )
                for svr in estimator.estimators_
            ),
        )
