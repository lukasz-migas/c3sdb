from pathlib import Path

import pytest

from c3sdb.build_utils.standard_build import build_database

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Folder with reference files."""
    return DATA


@pytest.fixture(scope="session")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Database built offline, from nothing but the files in the installed package."""
    path = tmp_path_factory.mktemp("database") / "C3S.db"
    build_database(path)
    return path
