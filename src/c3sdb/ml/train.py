"""Train the standard CCS prediction model.

Use ``python -m c3sdb.ml.train C3S.db`` to reproduce the model that is shipped with this package.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.svm import SVR

from c3sdb.ml.data import C3SD
from c3sdb.ml.kmcm import KMCMulti
from c3sdb.ml.metrics import Metrics, compute_metrics_train_test, train_test_summary_figure
from c3sdb.model import CCSModel

N_CLUSTERS = 5
SEED = 2345


def train_standard_model(db_path: str | Path, seed: int = SEED) -> tuple[CCSModel, dict[str, Metrics]]:
    """Train a model with the hyperparameters of the original C3SDB model.

    Parameters
    ----------
    db_path : str or Path
        path to the C3S.db database file
    seed : int
        random seed used to split the data and to initialize the clustering

    Returns
    -------
    model : CCSModel
        trained model
    summary : dict
        metrics of the ``train`` and ``test`` sets
    """
    data = C3SD(db_path, seed=seed)
    data.assemble_features()
    data.train_test_split("ccs")
    data.center_and_scale()
    estimator = KMCMulti(
        n_clusters=N_CLUSTERS,
        seed=seed,
        use_estimator=SVR(cache_size=1024),
        estimator_params=[{"C": 10000, "gamma": 0.001}] * N_CLUSTERS,
    )
    estimator.fit(data.X_train_ss_, data.y_train_)
    summary = compute_metrics_train_test(
        data.y_train_, data.y_test_, estimator.predict(data.X_train_ss_), estimator.predict(data.X_test_ss_)
    )
    return data.export_model(estimator), summary


def main() -> None:
    """Command line interface."""
    parser = argparse.ArgumentParser(description="Train the standard CCS prediction model")
    parser.add_argument("database", type=Path, help="C3S.db made by python -m c3sdb.build_utils.standard_build")
    parser.add_argument("-o", "--output", type=Path, default=Path("c3sdb_model.npz"), help="model file to write")
    parser.add_argument("-f", "--figure", type=Path, default=Path("metrics.png"), help="summary figure to write")
    args = parser.parse_args()
    model, summary = train_standard_model(args.database)
    model.save(args.output)
    train_test_summary_figure(summary, args.figure)
    for name, metrics in summary.items():
        print(name, metrics)


if __name__ == "__main__":
    main()
