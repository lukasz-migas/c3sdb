"""Standard build script for the CCSbase database (C3S.db).

Use ``python -m c3sdb.build_utils.standard_build`` to create it in the current directory. This works offline: SMILES
structures come from the source datasets, the search cache in this package, and generated structures of peptides and
lipids. Use ``--online`` to also search PubChem and LIPID MAPS for the compounds that are not in the search cache.
"""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from c3sdb.build_utils.classification import label_class_byname
from c3sdb.build_utils.db_init import create_db
from c3sdb.build_utils.mqns import add_mqns_to_db
from c3sdb.build_utils.smiles import add_smiles_to_db, load_smiles_search_cache, save_smiles_search_cache
from c3sdb.build_utils.src_data import ALL_SRC_TAGS, add_dataset


def build_database(db_path: str | Path, *, online: bool = False, cache_path: str | Path | None = None) -> None:
    """Build the database from the source datasets in this package.

    Parameters
    ----------
    db_path : str or Path
        database to create, it is overwritten if it exists
    online : bool
        search PubChem and LIPID MAPS for structures that are not in the search cache
    cache_path : str or Path, optional
        search cache that is used instead of the one in this package if it exists. New structures are saved to it, so
        an interrupted search continues where it stopped.
    """
    if online and cache_path is None:
        raise ValueError("A cache_path is needed to save the structures that are found online")
    if online:
        import requests  # before the existing database is overwritten, because it is an optional dependency

    create_db(str(db_path))
    with closing(sqlite3.connect(db_path)) as con:
        cur = con.cursor()
        for src_tag in ALL_SRC_TAGS:
            print(f"added {add_dataset(cur, src_tag)} entries from {src_tag}")

        has_cache = cache_path is not None and Path(cache_path).is_file()
        cache = load_smiles_search_cache(str(cache_path) if has_cache else None)
        if online and cache_path is not None:
            try:
                with requests.Session() as session:
                    n_smiles, n_requests = add_smiles_to_db(cur, session, cache)
            finally:
                save_smiles_search_cache(cache, str(cache_path))
        else:
            n_smiles, n_requests = add_smiles_to_db(cur, None, cache)
        print(f"added {n_smiles} SMILES structures using {n_requests} web requests")

        print(f"added MQNs to {add_mqns_to_db(cur)} entries")
        label_class_byname(cur)
        con.commit()


def main() -> None:
    """Command line interface."""
    parser = argparse.ArgumentParser(description="Build the CCSbase database (C3S.db)")
    parser.add_argument("-o", "--output", type=Path, default=Path("C3S.db"), help="database file to write")
    parser.add_argument("--online", action="store_true", help="search the web for structures that are not cached")
    parser.add_argument(
        "--cache", type=Path, default=Path("smiles_search_cache.json"), help="search cache to use and update"
    )
    args = parser.parse_args()
    build_database(args.output, online=args.online, cache_path=args.cache)


if __name__ == "__main__":
    main()
