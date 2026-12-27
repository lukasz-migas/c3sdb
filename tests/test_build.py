import json
import re
import sqlite3
import sys
from contextlib import closing

import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from c3sdb.build_utils import _remote, smiles
from c3sdb.build_utils._parsing import parse_carbohydrate, parse_lipid, parse_peptide
from c3sdb.build_utils.db_init import create_db
from c3sdb.build_utils.src_data import _SRC_DATA_PATH, ALL_SRC_TAGS, add_dataset
from c3sdb.build_utils.standard_build import build_database
from c3sdb.features import compute_mqns


def formula(smi: str) -> str:
    return CalcMolFormula(Chem.MolFromSmiles(smi))


class FakeSession:
    """Answers web requests from a dictionary, everything else is not found."""

    def __init__(self, answers: dict[str, str], not_found: tuple[int, str] = (404, "Status: 404")) -> None:
        self.answers, self.not_found, self.urls = answers, not_found, []

    def get(self, url: str, timeout: float):
        self.urls.append(url)
        for part, text in self.answers.items():
            if part in url:
                return FakeResponse(200, text)
        return FakeResponse(*self.not_found)


class FakeResponse:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code, self.text, self.ok = status_code, text, status_code < 400

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if not self.ok:
            raise RuntimeError(self.status_code)


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch):
    monkeypatch.setattr(_remote, "_REQUEST_DELAY", 0)


def test_build_offline(database):
    """The original wheel did not contain the files that are needed for this."""
    with closing(sqlite3.connect(database)) as con:
        sources = {tag for (tag,) in con.execute("SELECT DISTINCT src_tag FROM master")}
        n_entries, n_smiles = con.execute("SELECT count(*), count(smi) FROM master").fetchone()
        (n_mqns,) = con.execute("SELECT count(*) FROM mqns").fetchone()
        (n_unlabeled,) = con.execute("SELECT count(*) FROM master WHERE chem_class_label IS NULL").fetchone()
    assert sources == set(ALL_SRC_TAGS)
    assert n_entries == 17847
    assert n_smiles / n_entries > 0.94
    assert n_mqns / n_smiles > 0.99
    assert n_unlabeled == 0


def test_all_source_datasets_are_used():
    from pathlib import Path

    assert {path.stem for path in Path(_SRC_DATA_PATH).glob("*.json")} == set(ALL_SRC_TAGS)


def test_unknown_dataset():
    with closing(sqlite3.connect(":memory:")) as con, pytest.raises(ValueError, match="missing not found"):
        add_dataset(con.cursor(), "missing")


def test_online_needs_cache(tmp_path):
    with pytest.raises(ValueError, match="cache_path"):
        build_database(tmp_path / "C3S.db", online=True)


def test_online_without_requests_keeps_database(tmp_path, monkeypatch):
    path = tmp_path / "C3S.db"
    path.write_bytes(b"existing")
    monkeypatch.setitem(sys.modules, "requests", None)  # makes the import fail
    with pytest.raises(ImportError):
        build_database(path, online=True, cache_path=tmp_path / "cache.json")
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize(
    ("name", "n_carbon", "n_unsat", "n_chains"),
    [("PC(38:3)", 38, 3, 0), ("PC(18:1/20:2)", 38, 3, 2), ("TG(16:0/18:1/18:2)", 52, 3, 3)],
)
def test_parse_lipid(name, n_carbon, n_unsat, n_chains):
    lipid = parse_lipid(name)
    assert (lipid["n_carbon"], lipid["n_unsat"], len(lipid.get("fa_comp", []))) == (n_carbon, n_unsat, n_chains)


def test_parse_names():
    assert parse_lipid("caffeine") is None
    assert parse_lipid("Cer(d36:2)")["fa_mod"] == "d"
    assert parse_peptide("PEPTIDEK")
    assert not parse_peptide("LSD")
    assert parse_peptide("LSD", exclude=False)
    assert parse_carbohydrate("Sucrose")
    assert not parse_carbohydrate("caffeine")


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("G", "C2H5NO2"),
        ("T", "C4H9NO3"),
        ("ACDEFGHIKLMNPQRSTVWY", "C107H159N29O30S2"),
        ("WWWWWW", "C66H62N12O7"),  # needs ring numbers above 9
    ],
)
def test_peptide_smiles(sequence, expected):
    assert formula(smiles._peptide_seq_to_smiles(sequence)) == expected


def test_threonine_stereochemistry():
    threonine = "C[C@H]([C@@H](C(=O)O)N)O"  # L-threonine from PubChem, CID 6288
    assert Chem.CanonSmiles(smiles._peptide_seq_to_smiles("T")) == Chem.CanonSmiles(threonine)


@pytest.mark.parametrize(
    ("lipid_class", "n_carbon", "n_unsat", "expected"),
    [
        ("PC", 34, 1, "C42H82NO8P"),
        ("PC", 35, 3, "C43H80NO8P"),
        ("PC", 40, 14, "C48H68NO8P"),  # too unsaturated for a CH2 between all of the double bonds
        ("PE", 33, 1, "C38H74NO8P"),
        ("PS", 34, 2, "C40H74NO10P"),
        ("DG", 35, 1, "C38H72O5"),
        ("LPC", 18, 1, "C26H52NO7P"),
        ("TG", 52, 3, "C55H100O6"),
        ("SM", 34, 1, "C39H79N2O6P"),
        ("Cer", 34, 1, "C34H67NO3"),
    ],
)
def test_lipid_smiles(lipid_class, n_carbon, n_unsat, expected):
    """Odd numbers of carbons and double bonds used to give too many of both."""
    smi = smiles._generate_lipid_smiles(lipid_class, n_carbon, n_unsat)
    assert formula(smi) == expected  # the formula also includes the net charge
    assert compute_mqns(smi) is not None


def test_lipid_smiles_not_implemented():
    assert smiles._generate_lipid_smiles("CL", 72, 8) is None
    assert smiles._generate_lipid_smiles("PC", 34, 1, "p") is None


def test_lipid_search_uses_sorted_chains():
    session = FakeSession({"abbrev_chains/PC%2816%3A0_18%3A1%29": '{"Row1": {"smiles": "A"}, "Row2": {"smiles": "B"}}'})
    assert _remote.lmaps_fetch_smiles(session, parse_lipid("PC(18:1/16:0)")) == ("A", 1)


def test_lipid_search_falls_back_to_total_composition():
    session = FakeSession({"abbrev/TG%2852%3A3%29": '{"smiles": "A"}'}, not_found=(200, "[]"))
    assert _remote.lmaps_fetch_smiles(session, parse_lipid("TG(16:0/18:1/18:2)")) == ("A", 2)
    assert _remote.lmaps_fetch_smiles(session, parse_lipid("TG(50:3)")) == (None, 1)


def test_pubchem_search():
    session = FakeSession({"name/a%2Fb%23c/cids": "12\n34\n", "cid/12/property/CanonicalSMILES": "CCO\n"})
    assert smiles._search_smiles(session, "a/b#c") == ("CCO", 3)
    assert smiles._search_smiles(session, "unknown") == (None, 2)


def test_add_smiles_updates_cache_and_searches_once(tmp_path):
    create_db(str(tmp_path / "C3S.db"))
    entry = "INSERT INTO master VALUES (?, ?, '[M+H]+', 1, 1, 1, 1, NULL, NULL, 'x', 'DT', 'x')"
    session = FakeSession({"name/ethanol/cids": "1", "cid/1/property/IsomericSMILES": "CCO"}, not_found=(200, "[]"))
    cache = {"cached": "C"}
    with closing(sqlite3.connect(tmp_path / "C3S.db")) as con:
        cur = con.cursor()
        names = ["ethanol", "ethanol", "cached", "TG(52:3)", "GGG"]
        cur.executemany(entry, [(str(i), name) for i, name in enumerate(names)])
        assert smiles.add_smiles_to_db(cur, session, cache) == (5, 3)
        found = dict(cur.execute("SELECT name, smi FROM master").fetchall())
    assert cache == {"cached": "C", "ethanol": "CCO"}
    assert found["cached"] == "C"
    assert found["ethanol"] == "CCO"
    assert formula(found["TG(52:3)"]) == "C55H100O6"
    assert len([url for url in session.urls if re.search("name/ethanol", url)]) == 1


def test_mqns():
    assert compute_mqns("CCO")[:2] == [2, 0]
    assert len(compute_mqns("CCO")) == 42
    assert compute_mqns("not a molecule") is None
