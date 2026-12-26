import subprocess
import sys
from importlib.resources import files

import numpy as np
import pytest
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdmolfiles import MolFromSmiles

import c3sdb
from c3sdb.features import ADDUCT_MASS_SHIFTS, compute_mqns

CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
# predictions of the shipped model for caffeine [M+H]+ and glucose [M+Na]+
SHIPPED = [137.6145, 142.1974]
GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"
CHOLINE = "C[N+](C)(C)CCO"
ETHYLAMINE_HCL = "CCN.Cl"
SODIUM_ACETATE = "CC(=O)[O-].[Na+]"


def test_matches_original_release(data_dir):
    """The numpy model must reproduce scikit-learn predictions of c3sdb 2.1.0 when it uses the same weights."""
    model = c3sdb.CCSModel.load(data_dir / "model_2_1_0.npz")
    with np.load(data_dir / "reference_2_1_0.npz") as reference:
        smiles, adducts, mzs, mqns, expected = (reference[key] for key in ("smiles", "adducts", "mzs", "mqns", "ccs"))
    assert set(adducts) == set(c3sdb.SUPPORTED_ADDUCTS)
    np.testing.assert_allclose(model.predict(mzs, adducts, mqns), expected, rtol=0, atol=1e-6)

    # RDKit 2026.9 changed how rings are counted in cyclodextrins, one of them is in the reference
    computed = {s: compute_mqns(s) for s in set(smiles.tolist())}
    same = np.array([computed[s] for s in smiles.tolist()] == mqns).all(axis=1)
    assert same.mean() > 0.99
    ccs = c3sdb.predict_ccs(smiles.tolist(), adducts.tolist(), model=model)
    np.testing.assert_allclose(ccs[same], expected[same], rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("adduct", "ion", "lost"),
    [
        ("[M+H]+", "[H+]", None),
        ("[M+Na]+", "[Na+]", None),
        ("[M-H]-", None, "[H+]"),
        ("[M+NH4]+", "[NH4+]", None),
        ("[M+K]+", "[K+]", None),
        ("[M+H-H2O]+", "[H+]", "O"),
        ("[M+HCOO]-", "[O-]C=O", None),
        ("[M+CH3COO]-", "[O-]C(=O)C", None),
        ("[M+Na-2H]-", "[Na+]", "[H+].[H+]"),
    ],
)
def test_adduct_mass_shifts(adduct, ion, lost):
    gained_mass, lost_mass = (ExactMolWt(MolFromSmiles(s)) if s else 0 for s in (ion, lost))
    assert ADDUCT_MASS_SHIFTS[adduct] == pytest.approx(gained_mass - lost_mass, abs=1e-6)


def test_shipped_model():
    """Guard against accidental changes of the shipped weights."""
    ccs = c3sdb.predict_ccs([CAFFEINE, GLUCOSE], ["[M+H]+", "[M+Na]+"])
    assert ccs.dtype == np.float64
    np.testing.assert_allclose(ccs, SHIPPED, atol=0.01)


def test_single_adduct_is_used_for_all_molecules():
    np.testing.assert_array_equal(
        c3sdb.predict_ccs([CAFFEINE, GLUCOSE], "[M+H]+"), c3sdb.predict_ccs([CAFFEINE, GLUCOSE], ["[M+H]+"] * 2)
    )


@pytest.mark.parametrize("missing", ["not a molecule", "", None, float("nan"), CHOLINE, ETHYLAMINE_HCL, SODIUM_ACETATE])
def test_unusable_molecules_are_nan(missing):
    expected = c3sdb.predict_ccs([CAFFEINE], "[M+H]+")[0]
    ccs = c3sdb.predict_ccs([missing, CAFFEINE, missing], "[M+H]+")
    np.testing.assert_array_equal(ccs, [np.nan, expected, np.nan])
    # the original release failed if there was nothing to predict
    assert np.isnan(c3sdb.predict_ccs([missing], "[M+H]+")).all()


def test_no_molecules():
    assert c3sdb.predict_ccs([], []).shape == (0,)


def test_invalid_inputs():
    with pytest.raises(ValueError, match=r"Unsupported adducts: \['\[M\+Cl\]-'\]"):
        c3sdb.predict_ccs([CAFFEINE, CAFFEINE], ["[M+H]+", "[M+Cl]-"])
    with pytest.raises(ValueError, match="2 SMILES but 1 adducts"):
        c3sdb.predict_ccs([CAFFEINE, CAFFEINE], ["[M+H]+"])
    with pytest.raises(TypeError, match="sequence of SMILES"):
        c3sdb.predict_ccs(CAFFEINE, "[M+H]+")


def test_model_rejects_unknown_adducts(data_dir):
    model = c3sdb.CCSModel.load(data_dir / "model_2_1_0.npz")
    with pytest.raises(ValueError, match="not known to the model"):
        model.predict([200.0], ["[M+Cl]-"], [compute_mqns(CAFFEINE)])


def test_model_round_trip(data_dir, tmp_path):
    model = c3sdb.CCSModel.load(data_dir / "model_2_1_0.npz")
    model.save(tmp_path / "model.npz")
    np.testing.assert_array_equal(
        c3sdb.predict_ccs([CAFFEINE], "[M+H]+", model=c3sdb.CCSModel.load(tmp_path / "model.npz")),
        c3sdb.predict_ccs([CAFFEINE], "[M+H]+", model=model),
    )


def test_model_refuses_pickled_content(tmp_path):
    np.savez(tmp_path / "model.npz", adducts=np.array([{"any": "object"}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        c3sdb.CCSModel.load(tmp_path / "model.npz")


def test_prediction_is_lightweight():
    """Prediction must not import the dependencies of the train extra, nor unpickle anything."""
    code = (
        "import sys, c3sdb; c3sdb.predict_ccs(['CCO'], '[M+H]+');"
        "print(sorted({'sklearn', 'scipy', 'matplotlib', 'requests'} & set(sys.modules)))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
    assert not [f.name for f in files("c3sdb").joinpath("pretrained").iterdir() if f.name.endswith(".pkl")]
