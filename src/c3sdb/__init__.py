"""Collision cross section (CCS) prediction and the C3SDB database it is trained on.

Originally written by Dylan H. Ross, see https://github.com/dylanhross/c3sdb.
"""

from importlib.metadata import version

from c3sdb.features import SUPPORTED_ADDUCTS
from c3sdb.model import CCSModel
from c3sdb.predict import predict_ccs

__version__ = version("c3sdb")

__all__ = ["SUPPORTED_ADDUCTS", "CCSModel", "__version__", "predict_ccs"]
