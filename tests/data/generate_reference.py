"""Regenerate the c3sdb 2.1.0 reference files used by the parity tests.

This has to run against the original 2.1.0 release, not against this package:

    uv venv -p 3.12 .venv-2.1.0
    uv pip install -p .venv-2.1.0 numpy==1.26.3 rdkit==2023.9.4 scikit-learn==1.4.0 \
        "c3sdb @ https://github.com/dylanhross/c3sdb/archive/5f1393eec6f0acea9af9c592b911d5602a9236ea.tar.gz"
    .venv-2.1.0/bin/python tests/data/generate_reference.py src/c3sdb/_include/src_data

It writes ``reference_2_1_0.npz`` (inputs and predictions) and ``model_2_1_0.npz`` (the 2.1.0 weights
as plain arrays) next to this file.
"""

import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from c3sdb.build_utils.mqns import compute_mqns
from c3sdb.ml.data import data_for_inference, pretrained_data

HERE = Path(__file__).parent
N_SMILES = 300
MASS_SHIFTS = {
    "[M+H]+": 1.00727645,
    "[M+Na]+": 22.98922070,
    "[M-H]-": -1.00727645,
    "[M+NH4]+": 18.03382555,
    "[M+K]+": 38.96315810,
    "[M+H-H2O]+": -17.00328823,
    "[M+HCOO]-": 44.99820285,
    "[M+CH3COO]-": 59.01385291,
    "[M+Na-2H]-": 20.97466772,
}


def main() -> None:
    """Write both reference files."""
    encoder_path = pretrained_data("c3sdb_OHEncoder.pkl")
    scaler_path = pretrained_data("c3sdb_SScaler.pkl")
    encoder, scaler, model = (
        pickle.loads(path.read_bytes()) for path in (encoder_path, scaler_path, pretrained_data("c3sdb_kmcm_svr.pkl"))
    )

    arrays = {
        "adducts": encoder.categories_[0].astype(str),
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "centers": model.kmeans_.cluster_centers_,
    }
    for i, svr in enumerate(model.estimators_):
        arrays[f"support_vectors_{i}"] = svr.support_vectors_
        arrays[f"dual_coef_{i}"] = svr.dual_coef_[0]
        arrays[f"intercept_{i}"] = np.float64(svr.intercept_[0])
        arrays[f"gamma_{i}"] = np.float64(svr._gamma)
    np.savez_compressed(HERE / "model_2_1_0.npz", **arrays)

    smiles = set()
    for path in sorted(Path(sys.argv[1]).glob("*.json")):
        smiles.update(entry["smi"] for entry in json.loads(path.read_text("utf-8"))["data"] if entry.get("smi"))
    molecules = {s: Chem.MolFromSmiles(s) for s in sorted(smiles)}
    neutral = [s for s, mol in molecules.items() if mol is not None and Chem.GetFormalCharge(mol) == 0]
    chosen = random.Random(0).sample(neutral, N_SMILES)
    rows = [(ExactMolWt(molecules[s]) + shift, adduct, s) for s in chosen for adduct, shift in MASS_SHIFTS.items()]
    mzs, adducts, smis = (np.array(column) for column in zip(*rows, strict=True))
    features, included = data_for_inference(mzs, adducts, smis, encoder_path, scaler_path)
    assert all(included)
    np.savez_compressed(
        HERE / "reference_2_1_0.npz",
        smiles=smis,
        adducts=adducts,
        mzs=mzs,
        mqns=np.array([compute_mqns(s) for s in smis], dtype=np.int16),
        ccs=model.predict(features),
    )


if __name__ == "__main__":
    main()
