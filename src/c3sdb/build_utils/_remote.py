"""Utilities for accessing remote information via web APIs.

- PubChem REST API to search for compounds and obtain SMILES structures
  (see: http://pubchemdocs.ncbi.nlm.nih.gov/pug-rest-tutorial)
- Lipid MAPS REST API to search the LMSD for lipid SMILES structures
"""

from __future__ import annotations

from time import sleep
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

if TYPE_CHECKING:
    import requests


# delay (in seconds) before sending any request
_REQUEST_DELAY: float = 0.25

# time (in seconds) to wait for a response
_TIMEOUT: float = 60


def pubchem_search_by_name(session: requests.Session, name: str) -> tuple[list[int] | None, int]:
    """
    Searches for a PubChem CID using a compound name, returning a list of results,
    returns None if any errors

    Parameters
    ----------
    session : ``requests.Session``
        requests session
    name : ``str``
        name of the compound to search

    Returns
    -------
    pubchem_cids ``list(int)`` or ``None``
        list of PubChem CID(s) matching the search name or None if unsuccessful
    n_requests : ``int``
        number of web requests sent
    """
    # construct the request URL per REST API documentation
    url_prolog = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
    url_input = "compound/name/"
    url_command = "/cids/"
    url_output = "TXT"
    url = url_prolog + url_input + quote(name, safe="") + url_command + url_output
    sleep(_REQUEST_DELAY)
    resp = session.get(url, timeout=_TIMEOUT)
    # check for a failed search response
    if not resp.ok:
        return None, 1
    # split response on whitespace
    return [int(_) for _ in resp.text.split()], 1


def pubchem_cid_fetch_smiles(session: requests.Session, cid: int, canonical: bool = True) -> tuple[str | None, int]:
    """
    Fetche the SMILES structure from the record with the specified PubChem CID

    Either the Canonical SMILES or the Isomeric SMILES may be fetched, cannonical
    is default since that is more likely to be present but isomeric is preferred
    when available since the overall goal will be to produce 3D structures

    Parameters
    ----------
    session : ``requests.Session``
        requests session
    cid : ``int``
        PubChem CID
    canonical : ``bool``, default=True
        Whether to fetch the canonical SMILES (True) or the isomeric SMILES (False)

    Returns
    -------
    smiles : ``str`` or None
        SMILES structure or None if no results
    n_requests : ``int``
        number of web requests sent
    """
    # construct the request URL per REST API documentation
    url_prolog = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
    url_input = "compound/cid/"
    # option to search for Isomeric SMILES
    stype = "Canonical" if canonical else "Isomeric"
    url_command = f"/property/{stype}SMILES/"
    url_output = "TXT"
    url = url_prolog + url_input + str(cid) + url_command + url_output
    sleep(_REQUEST_DELAY)
    resp = session.get(url, timeout=_TIMEOUT)
    # check for a failed search response
    if not resp.ok:
        return None, 1
    return resp.text.strip(), 1


def _str_from_lipid_dict(lipid: dict[str, Any], ign_fa_comp: bool) -> str:
    """
    Converts a lipid definition in the form of a dictionary returned by ``parse_lipid``
    into a single string with standardized formatting such that it may be recognized by the
    Lipid MAPS structure database REST API.

    Parameters
    ----------
    lipid : ``dict(...)``
        dict defining target lipid, as returned by ``parse_lipid``
    ign_fa_comp : ``bool``
        flag indicating whether to ignore individual fatty acid composition and just construct
        the name using the sum composition

    Returns
    -------
    lipid_name : ``str``
        lipid name in standardized format
    """
    lipid_str = "{}(".format(lipid["lipid_class"])
    if "fa_mod" in lipid:
        # add in fatty acid modifier
        lipid_str += "{}-".format(lipid["fa_mod"].capitalize())
    if not ign_fa_comp and "fa_comp" in lipid:
        # deal with individual chains, Lipid MAPS only finds them if they are sorted
        chains = sorted((fa["n_carbon"], fa["n_unsat"]) for fa in lipid["fa_comp"])
        lipid_str += "_".join(f"{n_carbon}:{n_unsat}" for n_carbon, n_unsat in chains)
    else:
        # total fatty acid composition
        lipid_str += "{}:{}".format(lipid["n_carbon"], lipid["n_unsat"])
    lipid_str += ")"
    return lipid_str


def lmaps_fetch_smiles(session: requests.Session, lipid: dict[str, Any]) -> tuple[str | None, int]:
    """
    Uses the Lipid MAPS REST API to search the LMSD for lipid SMILES structures.

    Takes as input a lipid in the form of a dictionary, as returned by
    ``parse_lipid``. If individual fatty acid composition is specified, then
    try searching using the 'abbrev_chains' input item first, then the 'abbrev' input
    item if that fails.

    Parameters
    ----------
    session : ``requests.Session``
        requests session
    lipid : ``dict(...)``
        dict defining target lipid, as returned by ``parse_lipid``

    Returns
    -------
    smiles : ``str`` or ``None``
        SMILES structure or None in case of error
    n_requests : ``int``
        number of web requests sent
    """
    names = [("abbrev", _str_from_lipid_dict(lipid, True))]
    if "fa_comp" in lipid:
        # includes individual fatty acid composition, try it before the total composition
        names.insert(0, ("abbrev_chains", _str_from_lipid_dict(lipid, False)))
    for n_requests, (item, name) in enumerate(names, start=1):
        sleep(_REQUEST_DELAY)
        resp = session.get(f"https://lipidmaps.org/rest/compound/{item}/{quote(name)}/smiles/", timeout=_TIMEOUT)
        resp.raise_for_status()
        result = resp.json()
        if result:
            # if there are multiple results, just return the first one
            return result.get("Row1", result).get("smiles"), n_requests
    return None, len(names)
