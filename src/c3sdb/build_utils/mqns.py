"""Adding Molecular Quantum Numbers (MQNs) to the database."""

import sqlite3

from c3sdb.features import N_MQNS, compute_mqns


def add_mqns_to_db(cursor: sqlite3.Cursor) -> int:
    """Compute the MQNs of every entry with a structure and add them to the mqns table.

    Parameters
    ----------
    cursor : sqlite3.Cursor
        cursor of the C3S.db database

    Returns
    -------
    n_mqns : int
        number of entries with MQNs
    """
    entries = cursor.execute("SELECT g_id, smi FROM master WHERE smi IS NOT NULL").fetchall()
    rows = [(g_id, *mqns) for g_id, smi in entries if (mqns := compute_mqns(smi)) is not None]
    cursor.executemany(f"INSERT INTO mqns VALUES ({','.join('?' * (N_MQNS + 1))})", rows)  # noqa: S608
    return len(rows)
