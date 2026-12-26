"""Molecular descriptors and adducts used as model features."""

from __future__ import annotations

from typing import NamedTuple

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, MQNs_

# Number of Molecular Quantum Numbers (MQNs) computed for each molecule
N_MQNS = 42

# Label given to every adduct without enough training data to be encoded on its own
OTHER_ADDUCT = "other"

# Adducts with enough training data to be encoded explicitly, mapped to the mass (in Da) that they add to the
# neutral molecule. All of them are singly charged, so m/z = monoisotopic mass + shift.
ADDUCT_MASS_SHIFTS: dict[str, float] = {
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

SUPPORTED_ADDUCTS: tuple[str, ...] = tuple(ADDUCT_MASS_SHIFTS)


class Descriptors(NamedTuple):
    """Properties of a molecule that the model depends on."""

    mass: float
    charge: int
    n_fragments: int
    mqns: list[int]


def compute_descriptors(smiles: str) -> Descriptors | None:
    """Compute monoisotopic mass, net charge, number of disconnected fragments and MQNs of a molecule.

    Parameters
    ----------
    smiles : str
        SMILES string of the structure

    Returns
    -------
    descriptors : Descriptors or None
        None if the SMILES is empty or cannot be parsed
    """
    if not isinstance(smiles, str) or not smiles:  # tables often hold None or NaN where a structure is missing
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return Descriptors(
        mass=CalcExactMolWt(mol),
        charge=Chem.GetFormalCharge(mol),
        n_fragments=len(Chem.GetMolFrags(mol)),
        mqns=list(MQNs_(mol)),
    )


def compute_mqns(smiles: str) -> list[int] | None:
    """Compute the complete set of 42 Molecular Quantum Numbers (MQNs).

    They are described in Nguyen et al. ChemMedChem 4:1803-5 (2009).

    Parameters
    ----------
    smiles : str
        SMILES string of the structure

    Returns
    -------
    mqns : list of int or None
        None if the SMILES is empty or cannot be parsed
    """
    descriptors = compute_descriptors(smiles)
    return None if descriptors is None else descriptors.mqns
