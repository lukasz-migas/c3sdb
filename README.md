# C3SDB (Combined Collision Cross Section DataBase)
__Dylan H. Ross__

- If used in published work, please cite: https://doi.org/10.1021/acs.analchem.9b05772
- CCSbase website: https://www.ccsbase.net
- Contact: Libin Xu (libinxu@uw.edu)

> This is a fork of [dylanhross/c3sdb](https://github.com/dylanhross/c3sdb). Version 3 has a new prediction API, stores
> the model without pickles and uses a retrained model. See [Changes from 2.1](#changes-from-21).


## Overview
__C3SDB__ is an aggregation of large collision cross section (CCS) collections
covering many diverse chemical classes and measured on a number of different
instruments. The basic criteria for inclusion in the database are:
* sufficiently large collection of values (~100 minimum)
* publicly available
* performed in Nitrogen drift gas
* reliable measurements; general agreement between datasets on overlapping values


The purpose of this database is to be able to use large-scale CCS collections,
either individually or in user-defined combinations, for building predictive CCS
models using machine learning or other techniques.


## Installation
Python 3.11 to 3.15 are supported. The package is not on PyPI, install it from GitHub:

```shell
# only prediction, needs numpy and rdkit
pip install "c3sdb @ git+https://github.com/lukasz-migas/c3sdb"
# also training of the model, and online search for structures
pip install "c3sdb[train] @ git+https://github.com/lukasz-migas/c3sdb"
```


## Predicting CCS
```python
import c3sdb

# caffeine and glucose
smiles = ["CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "OCC1OC(O)C(O)C(O)C1O"]

c3sdb.predict_ccs(smiles, ["[M+H]+", "[M+Na]+"])  # one adduct per molecule
c3sdb.predict_ccs(smiles, "[M+H]+")               # the same adduct for all of them
```

The result is an array of CCS values (in square angstrom) in the order of the inputs. The m/z is calculated from the
structure.

- `c3sdb.SUPPORTED_ADDUCTS` lists the adducts that can be used, any other adduct raises a `ValueError`.
- `[M+NH4]+`, `[M+HCOO]-` and `[M+CH3COO]-` were almost only measured for lipids. Do not rely on their predictions for
  other types of molecules.
- Molecules that are missing, cannot be parsed or have a net charge give NaN. Use the neutral structure and select the
  ion with the adduct.
- Salts and other structures with several fragments also give NaN. Remove the counterion first, for example use `CCN`
  instead of `CCN.Cl`.
- RDKit 2026.9 changed how it counts the rings of cyclodextrins, so their predictions depend on the RDKit version.


## Building the database
```shell
python -m c3sdb.build_utils.standard_build
```

This creates the database (`C3S.db`) in the current directory. It works offline, using the structures in the source
datasets, a cache of earlier searches that is part of the package, and generated structures of peptides and lipids.

Use `--online` to also search PubChem and LIPID MAPS for compounds that are not in the cache. This needs the `train`
extra. Results are saved to `smiles_search_cache.json` in the current directory, which is used by later builds.

For more control over the build process, make a copy of `src/c3sdb/build_utils/standard_build.py` and modify it.


## Training the prediction model
All of this needs the `train` extra, and a database that was built as described above. To reproduce the model in this
package (K-means clustering with one support vector regressor per cluster, as in the original paper):

```shell
python -m c3sdb.ml.train C3S.db --output c3sdb_model.npz --figure metrics.png
```

Pass the model to the prediction function to use it:

```python
model = c3sdb.CCSModel.load("c3sdb_model.npz")
c3sdb.predict_ccs(smiles, "[M+H]+", model=model)
```

### Hyperparameter optimization
```python
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR

from c3sdb.ml.data import C3SD
from c3sdb.ml.kmcm import KMCMulti, kmcm_p_grid
from c3sdb.ml.metrics import compute_metrics_train_test, train_test_summary_figure

# prepare the dataset
data = C3SD("C3S.db", seed=2345)
data.assemble_features()
data.train_test_split("ccs")
data.center_and_scale()

# this generates a ton of parameter combinations, especially with higher numbers of clusters
grid = kmcm_p_grid([4, 5], {"C": [1000, 10000], "gamma": [0.001, 0.1]})
search = GridSearchCV(
    KMCMulti(n_clusters=5, seed=2345, use_estimator=SVR(cache_size=1024)),
    param_grid=grid,
    n_jobs=-1,
    cv=3,
    scoring="neg_mean_squared_error",
    verbose=3,
)
search.fit(data.X_train_ss_, data.y_train_)
best = search.best_estimator_

# save the trained model
data.export_model(best).save("c3sdb_model.npz")

# compute metrics for the trained model
summary = compute_metrics_train_test(
    data.y_train_, data.y_test_, best.predict(data.X_train_ss_), best.predict(data.X_test_ss_)
)
train_test_summary_figure(summary, "metrics.png")
```


## Development
```shell
uv venv
uv pip install -e . --group dev
uv run --no-sync pytest
uv run --no-sync ruff check src tests
uv run --no-sync mypy
```


## Changes from 2.1
- `c3sdb.predict_ccs` replaces `data_for_inference`, `pretrained_data` and unpickling the model.
- The model is stored as plain arrays. Nothing is unpickled, and prediction does not need scikit-learn.
- `C3SD.export_model` replaces `C3SD.save_encoder_and_scaler`.
- The database can be built from an installed package, and without internet access.
- These errors in the structures of the training data are corrected:
  - threonine had an extra carbon, and proline a six-membered ring
  - peptides with 10 or more rings were not valid
  - unsaturation of lipids with three listed chains was wrong, for example 19 instead of 3 for `TG(16:0/18:1/18:2)`
  - generated lipids with an odd number of carbons or double bonds had too many of both
  - generated PC and LPC had a net charge
  - lipids were never searched by their individual chains
- The cumulative error in the metrics is now a percentage. It was a fraction, and slightly too large.
- The model is retrained on the corrected data, with the same method and hyperparameters. In five repeated tests on
  compounds that were left out of training, the median error went from 1.26% to 1.20%.
- Predictions differ from 2.1.0, by 0.8% (median) for a set of 300 diverse molecules with all adducts. Differences are
  much larger, up to 44%, for some combinations of molecule and adduct that are unlike the training data.


## License
The code in this repository is available under the MIT license, see [LICENSE.txt](LICENSE.txt). It was added by the
original author to the repository that this fork is based on, which also contains the data and the pretrained model.

The [CCSbase website](https://ccsbase.net/about) has different terms for its database and predictions: they may only be
used for academic, non-commercial purposes, and commercial users are asked to contact Libin Xu and UW CoMotion for a
license. It is not clear if these terms also apply to the data in this repository and to models trained with it,
including the retrained model. Please check with the original authors before any commercial use.

The CCS values were collected from published papers, which have their own terms. The references are in the `metadata` of
each file in `src/c3sdb/_include/src_data`.
