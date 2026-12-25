"""Standard metrics for evaluating a CCS prediction model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import mean_squared_error, r2_score


class Metrics(TypedDict):
    """Agreement between predicted and reference values.

    R2 is the coefficient of determination, RMSE the root mean squared error, MAE and MDAE the mean and median absolute
    error, MRE and MDRE the mean and median relative error (%), and CE135A the percentage of predictions with a relative
    error of less than 1, 3, 5 and 10%.
    """

    R2: float
    MAE: float
    MDAE: float
    MRE: float
    MDRE: float
    RMSE: float
    CE135A: list[float]


def compute_metrics(y: npt.NDArray[np.float64], y_pred: npt.NDArray[np.float64]) -> Metrics:
    """Compute a standard set of metrics between reference and predicted values.

    Parameters
    ----------
    y : array of float
        reference values
    y_pred : array of float
        predicted values

    Returns
    -------
    metrics : Metrics
        dictionary with the metrics
    """
    error = np.abs(y_pred - y)
    percent_error = 100 * error / y
    return {
        "R2": float(r2_score(y, y_pred)),
        "MAE": float(np.mean(error)),
        "MDAE": float(np.median(error)),
        "MRE": float(np.mean(percent_error)),
        "MDRE": float(np.median(percent_error)),
        "RMSE": float(np.sqrt(mean_squared_error(y, y_pred))),
        "CE135A": [float(100 * np.mean(percent_error < level)) for level in (1, 3, 5, 10)],
    }


def compute_metrics_train_test(
    y_train: npt.NDArray[np.float64],
    y_test: npt.NDArray[np.float64],
    y_pred_train: npt.NDArray[np.float64],
    y_pred_test: npt.NDArray[np.float64],
) -> dict[str, Metrics]:
    """Compute a standard set of metrics separately for the training and test sets.

    Parameters
    ----------
    y_train, y_test : array of float
        reference values of the training and test sets
    y_pred_train, y_pred_test : array of float
        predicted values of the training and test sets

    Returns
    -------
    summary : dict
        metrics of the ``train`` and ``test`` sets
    """
    return {"train": compute_metrics(y_train, y_pred_train), "test": compute_metrics(y_test, y_pred_test)}


def _grouped_bars(ax: Axes, labels: list[str], train: list[float], test: list[float], ylabel: str) -> None:
    """Draw bars of the training (blue) and test (red) sets next to each other."""
    x = np.arange(len(labels))
    ax.bar(x - 0.125, train, color="b", width=0.25)
    ax.bar(x + 0.125, test, color="r", width=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(x, labels, rotation="vertical")
    ax.set_ylabel(ylabel)


def train_test_summary_figure(
    summary: Mapping[str, Metrics], fig_name: str | Path, r2_range: tuple[float, float] = (0.95, 1.0)
) -> None:
    """Save a figure that shows the metrics of the training (blue) and test (red) sets.

    Parameters
    ----------
    summary : dict
        metrics returned by ``compute_metrics_train_test``
    fig_name : str or Path
        file to save the figure to
    r2_range : tuple of float
        lower and upper bounds of the R-squared axis
    """
    train, test = summary["train"], summary["test"]
    fig = Figure(figsize=(6, 3), layout="constrained")
    FigureCanvasAgg(fig)  # draw without a display, and without changing the backend of the caller
    ax_r2, ax_error, ax_relative, ax_cumulative = fig.subplots(1, 4, width_ratios=[1.2, 3, 2, 4])
    _grouped_bars(ax_r2, [""], [train["R2"]], [test["R2"]], r"R$^2$")
    ax_r2.set_ylim(r2_range)
    _grouped_bars(
        ax_error,
        ["MAE", "MDAE", "RMSE"],
        [train["MAE"], train["MDAE"], train["RMSE"]],
        [test["MAE"], test["MDAE"], test["RMSE"]],
        r"CCS ($\AA^2$)",
    )
    _grouped_bars(
        ax_relative, ["MRE", "MDRE"], [train["MRE"], train["MDRE"]], [test["MRE"], test["MDRE"]], "relative error (%)"
    )
    _grouped_bars(ax_cumulative, ["<1", "<3", "<5", "<10"], train["CE135A"], test["CE135A"], "proportion (%)")
    ax_cumulative.set_xlabel("pred. error (%)")
    fig.savefig(fig_name, dpi=400)
