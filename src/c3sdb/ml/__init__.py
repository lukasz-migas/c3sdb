"""Training of the CCS prediction model. Requires the ``train`` extra."""

try:
    import matplotlib  # noqa: F401, ICN001
    import sklearn  # noqa: F401
except ImportError as error:
    raise ImportError(
        "Training the model needs extra dependencies, install them with: "
        "pip install 'c3sdb[train] @ git+https://github.com/lukasz-migas/c3sdb'"
    ) from error
