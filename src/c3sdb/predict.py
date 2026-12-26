"""Prediction of CCS values from chemical structures."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from c3sdb.features import ADDUCT_MASS_SHIFTS, SUPPORTED_ADDUCTS, compute_descriptors
from c3sdb.model import CCSModel, FloatArray, pretrained_model


def predict_ccs(smiles: Sequence[str], adducts: str | Sequence[str], *, model: CCSModel | None = None) -> FloatArray:
    """Predict nitrogen CCS values of ions.

    Parameters
    ----------
    smiles : sequence of str
        SMILES of the neutral molecules
    adducts : str or sequence of str
        adduct of each molecule, or a single adduct that is used for all of them. Must be among
        ``c3sdb.SUPPORTED_ADDUCTS``. ``[M+NH4]+``, ``[M+HCOO]-`` and ``[M+CH3COO]-`` were almost only measured
        for lipids, do not rely on their predictions for other types of molecules.
    model : CCSModel, optional
        model to use instead of the one shipped with this package

    Returns
    -------
    ccs : array of float
        predicted CCS (in square angstrom), in the order of the inputs. NaN where the SMILES is missing, cannot be
        parsed, has a net charge or consists of several fragments (such as a salt).

    Raises
    ------
    ValueError
        if an adduct is not supported, or the number of adducts and molecules differ

    Examples
    --------
    >>> import c3sdb
    >>> ccs = c3sdb.predict_ccs(["CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "OCC1OC(O)C(O)C(O)C1O"], ["[M+H]+", "[M+Na]+"])
    """
    if isinstance(smiles, str):
        raise TypeError("Expected a sequence of SMILES, got a single string")
    smiles = list(smiles)
    adducts = [adducts] * len(smiles) if isinstance(adducts, str) else [str(adduct) for adduct in adducts]
    if len(smiles) != len(adducts):
        raise ValueError(f"Got {len(smiles)} SMILES but {len(adducts)} adducts")
    unsupported = sorted(set(adducts) - set(SUPPORTED_ADDUCTS))
    if unsupported:
        raise ValueError(f"Unsupported adducts: {unsupported}. Choose from {list(SUPPORTED_ADDUCTS)}")

    # the same molecule is often requested with several adducts, so describe each one only once
    descriptors = {s: compute_descriptors(s) for s in set(smiles)}
    rows, mzs, mqns = [], [], []
    for row, (s, adduct) in enumerate(zip(smiles, adducts, strict=True)):
        molecule = descriptors[s]
        # the m/z and MQNs of a salt would include its counterion
        if molecule is not None and molecule.charge == 0 and molecule.n_fragments == 1:
            rows.append(row)
            mzs.append(molecule.mass + ADDUCT_MASS_SHIFTS[adduct])
            mqns.append(molecule.mqns)

    ccs = np.full(len(smiles), np.nan)
    if rows:
        model = pretrained_model() if model is None else model
        ccs[rows] = model.predict(mzs, [adducts[row] for row in rows], mqns)
    return ccs
