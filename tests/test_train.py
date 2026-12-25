import sys

import numpy as np
import pytest

import c3sdb

pytest.importorskip("sklearn", reason="requires the train extra")
pytest.importorskip("matplotlib", reason="requires the train extra")

from sklearn.svm import SVR

from c3sdb.features import compute_mqns
from c3sdb.ml.data import C3SD, _group_uncommon_adducts
from c3sdb.ml.kmcm import KMCMulti, kmcm_p_grid
from c3sdb.ml.metrics import compute_metrics, compute_metrics_train_test, train_test_summary_figure
from c3sdb.ml.train import main


@pytest.fixture(scope="module")
def data(database) -> C3SD:
    data = C3SD(database, datasets=["zhou1016", "hine0817"], seed=1)
    data.assemble_features()
    data.train_test_split("ccs")
    data.center_and_scale()
    return data


@pytest.fixture(scope="module")
def estimator(data) -> KMCMulti:
    params = [{"C": 1000, "gamma": 0.001}] * 3
    return KMCMulti(3, seed=1, use_estimator=SVR(), estimator_params=params).fit(data.X_train_ss_, data.y_train_)


def test_mqns_belong_to_the_structure(data):
    for i in range(0, data.N_, 50):
        assert data.mqn_[i].tolist() == compute_mqns(data.smi_[i])


def test_features(data):
    n_adducts = len(data.OHEncoder_.categories_[0])
    assert data.X_.shape == (data.N_, 1 + n_adducts + 42) == (data.N_, data.n_features_)
    assert set(data.src_) == {"zhou1016", "hine0817"}
    assert data.N_train_ + data.N_test_ == data.N_
    assert data.N_test_ == pytest.approx(0.2 * data.N_, abs=1)
    np.testing.assert_allclose(data.X_train_ss_.mean(axis=0), 0, atol=1e-9)


def test_single_dataset(database):
    data = C3SD(database, datasets="zhou1016")
    assert data.datasets_ == "zhou1016"
    data.assemble_features(encoded_adduct=False, mqn_indices=[0, 5])
    np.testing.assert_array_equal(data.X_, np.column_stack([data.mz_, data.mqn_[:, 0], data.mqn_[:, 5]]))
    data.assemble_features(encoded_adduct=False, mqn_indices=None)
    assert data.X_.shape == (data.N_, 1)


def test_rare_adducts_are_grouped():
    # 'other' used to be truncated to 'othe' if all of the adducts were short
    assert _group_uncommon_adducts(np.array(["[M]+"])).tolist() == ["other"]
    assert _group_uncommon_adducts(np.array(["[M+H]+", "[M]+"])).tolist() == ["[M+H]+", "other"]


def test_wrong_order_of_calls(database):
    data = C3SD(database, datasets="zhou1016")
    with pytest.raises(RuntimeError, match="assemble_features"):
        data.train_test_split("ccs")
    with pytest.raises(RuntimeError, match="train_test_split"):
        data.center_and_scale()
    data.assemble_features()
    with pytest.raises(ValueError, match="stratify"):
        data.train_test_split("adduct")
    with pytest.raises(ValueError, match="no entries"):
        C3SD(database, datasets="missing")


def test_exported_model_matches_estimator(data, estimator):
    model = data.export_model(estimator)
    known = np.isin(data.adduct_, c3sdb.SUPPORTED_ADDUCTS)
    expected = estimator.predict(data.SScaler_.transform(data.X_[known]))
    predicted = model.predict(data.mz_[known], data.adduct_[known], data.mqn_[known])
    np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-6)


def test_export_rejects_unsupported_estimators(data):
    linear = KMCMulti(2, use_estimator=SVR(kernel="linear")).fit(data.X_train_ss_[:50], data.y_train_[:50])
    with pytest.raises(ValueError, match="RBF"):
        data.export_model(linear)


def test_kmcm(data, estimator):
    assert sum(estimator.cluster_sizes_) == data.N_train_
    metrics = compute_metrics(data.y_test_, estimator.predict(data.X_test_ss_))
    assert metrics["R2"] > 0.9
    with pytest.raises(ValueError, match="2 clusters"):
        KMCMulti(2, estimator_params=[{}]).fit(data.X_train_ss_, data.y_train_)


def test_parameter_grid():
    grid = kmcm_p_grid([1, 2], {"C": [1, 10], "gamma": [0.1]})
    assert [params["n_clusters"] for params in grid] == [[1], [2]]
    assert grid[0]["estimator_params"] == [[{"C": 1, "gamma": 0.1}], [{"C": 10, "gamma": 0.1}]]
    assert len(grid[1]["estimator_params"]) == 4


def test_metrics(tmp_path):
    y = np.full(4, 100.0)
    metrics = compute_metrics(y, np.array([100.5, 102.0, 96.0, 120.0]))
    assert metrics["MAE"] == pytest.approx(6.625)
    assert metrics["MDRE"] == pytest.approx(3.0)
    # used to be a fraction, and slightly too large
    assert metrics["CE135A"] == [25.0, 50.0, 75.0, 75.0]

    y = np.array([100.0, 150.0, 200.0])
    summary = compute_metrics_train_test(y, y, y + 1, y + 2)
    train_test_summary_figure(summary, tmp_path / "metrics.png")
    assert (tmp_path / "metrics.png").stat().st_size > 0


def test_train_command(database, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["train", str(database), "-o", str(tmp_path / "m.npz"), "-f", str(tmp_path / "f.png")]
    )
    main()
    assert "MDRE" in capsys.readouterr().out
    model = c3sdb.CCSModel.load(tmp_path / "m.npz")
    ccs = c3sdb.predict_ccs(["CN1C=NC2=C1C(=O)N(C(=O)N2C)C"], "[M+H]+", model=model)
    assert ccs[0] == pytest.approx(138, abs=5)
