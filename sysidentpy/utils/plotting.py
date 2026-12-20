"""Plotting methods."""

# Authors:
#           Wilson Rocha Lacerda Junior <wilsonrljr@outlook.com>
# License: BSD 3 clause

from typing import Optional, Sequence, Tuple

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from sysidentpy._lib._array_api import _to_numpy, is_array_api_obj

mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.spines.top"] = False


def plot_results(
    y: np.ndarray,
    *,
    yhat: np.ndarray,
    n: int = 100,
    title: str = "Free run simulation",
    xlabel: str = "Samples",
    ylabel: str = r"y, $\hat{y}$",
    data_color: str = "#1f77b4",
    model_color: str = "#ff7f0e",
    marker: str = "o",
    model_marker: str = "*",
    linewidth: float = 1.5,
    figsize: Tuple[int, int] = (10, 6),
    style: str = "default",
    facecolor: str = "white",
) -> None:
    """Plot the results of a simulation.

    Parameters
    ----------
    y : np.ndarray
        True data values.
    yhat : np.ndarray
        Model predictions.
    n : int
        Number of samples to plot.
    title : str
        Plot title.
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    data_color : str
        Color for the data line.
    model_color : str
        Color for the model line.
    marker : str
        Marker style for the data line.
    model_marker : str
        Marker style for the model line.
    linewidth : float
        Line width for both lines.
    figsize : Tuple[int, int]
        Figure size (width, height).
    style : str
        Matplotlib style.
    facecolor : str
        Figure facecolor.

    """
    if len(y) == 0 or len(yhat) == 0:
        raise ValueError("Arrays must have at least 1 samples.")

    # Set Matplotlib style and figure properties
    plt.style.use(style)
    plt.rcParams["axes.facecolor"] = facecolor

    _, ax = plt.subplots(figsize=figsize, facecolor=facecolor)
    ax.plot(
        y[:n], c=data_color, alpha=1, marker=marker, label="Data", linewidth=linewidth
    )
    ax.plot(
        yhat[:n], c=model_color, marker=model_marker, label="Model", linewidth=linewidth
    )

    # Customize plot properties
    ax.set_title(title, fontsize=18)
    ax.legend()
    ax.tick_params(labelsize=14)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    plt.show()


def plot_residues_correlation(
    data=None,
    *,
    figsize: Tuple[int, int] = (10, 6),
    n: int = 100,
    style: str = "default",
    facecolor: str = "white",
    title: str = "Residual Analysis",
    ylabel: str = "Correlation",
) -> None:
    """Plot the residual validation."""
    plt.style.use(style)
    plt.rcParams["axes.facecolor"] = facecolor
    _, ax = plt.subplots(figsize=figsize, facecolor=facecolor)
    ax.plot(data[0][:n], color="#1f77b4")
    ax.axhspan(data[1], data[2], color="#ccd9ff", alpha=0.5, lw=0)
    ax.set_xlabel("Lag", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.tick_params(labelsize=14)
    ax.set_ylim([-1, 1])
    ax.set_title(title, fontsize=18)
    plt.show()


def _analysis_vector(values, name: str, *, complex_values: bool = False) -> np.ndarray:
    """Copy a one-dimensional numeric series at the Matplotlib CPU boundary."""
    values = _to_numpy(values) if is_array_api_obj(values) else np.asarray(values)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    kinds = "iufc" if complex_values else "iuf"
    if values.ndim != 1 or values.dtype.kind not in kinds:
        raise ValueError(f"{name} must be a one-dimensional numeric series.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values.copy()


def plot_equilibria(
    input_values,
    equilibria,
    *,
    stability: Optional[Sequence[str]] = None,
    connect: bool = False,
    ax: Optional[Axes] = None,
    color=None,
    marker: str = "o",
    label: Optional[str] = None,
    xlabel: str = "Input",
    ylabel: str = "Equilibrium output",
    figsize: Tuple[int, int] = (10, 6),
) -> Axes:
    """Plot supplied equilibria without identifying or connecting branches by default.

    Parameters
    ----------
    input_values, equilibria : array-like of shape (n_points,)
        Matching coordinates already calculated by the caller. Empty arrays are
        allowed. A continuum requires an explicit representation by the caller.
    stability : sequence of str of length n_points, optional
        Status strings from ``classify_stability``. Each status has its own
        marker and color, so an inconclusive point remains distinguishable.
    connect : bool, default=False
        Connect supplied points in their existing order. Enable only when this
        call contains one branch identified explicitly by the researcher.
    ax : matplotlib.axes.Axes, optional
        Existing axes; otherwise a figure is created.
    color : color, optional
        Override point and connecting-line colors.
    marker : str, default="o"
        Marker when no stability labels are supplied.
    label : str, optional
        Series label, prefixed to stability labels when provided.
    xlabel, ylabel : str
        Axis labels.
    figsize : tuple, default=(10, 6)
        Size used only when creating a figure.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Axes for further customization and ``ax.figure.savefig(...)``.

    Raises
    ------
    ValueError
        If shapes, values or stability labels are invalid.

    Notes
    -----
    No model is evaluated, no root is selected and no stability is inferred.
    The function does not call ``show`` or change the Matplotlib style.
    """
    x = _analysis_vector(input_values, "input_values")
    y = _analysis_vector(equilibria, "equilibria")
    if x.shape != y.shape:
        raise ValueError("input_values and equilibria must have matching shapes.")
    styles = {
        "asymptotically_stable": ("#2a9d8f", "o"),
        "unstable": ("#c44e52", "x"),
        "inconclusive": ("#b8860b", "D"),
        "no_output_dynamics": ("#4c72b0", "s"),
    }
    labels = None if stability is None else np.asarray(stability)
    if labels is not None and (
        labels.shape != x.shape
        or any(not isinstance(v, str) or v not in styles for v in labels)
    ):
        raise ValueError("stability must contain one valid status per point.")
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if connect:
        ax.plot(x, y, color="0.65" if color is None else color, linewidth=1, label=None)
    if labels is None:
        ax.scatter(x, y, color=color, marker=marker, label=label)
    else:
        for status, (default_color, status_marker) in styles.items():
            selected = labels == status
            if np.any(selected):
                text = status.replace("_", " ")
                ax.scatter(
                    x[selected],
                    y[selected],
                    color=default_color if color is None else color,
                    marker=status_marker,
                    label=f"{label}: {text}" if label else text,
                )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if label is not None or (labels is not None and len(labels)):
        ax.legend()
    return ax


def plot_poles(
    poles,
    *,
    ax: Optional[Axes] = None,
    color="#4c72b0",
    marker: str = "x",
    label: Optional[str] = "Poles",
    figsize: Tuple[int, int] = (6, 6),
) -> Axes:
    """Plot numerical poles and the unit circle without classifying stability.

    Parameters
    ----------
    poles : array-like of shape (n_poles,)
        Finite real or complex numerical eigenvalues. Empty arrays are allowed.
    ax : matplotlib.axes.Axes, optional
        Existing axes; otherwise a figure is created.
    color : color, default="#4c72b0"
        Pole marker color.
    marker : str, default="x"
        Pole marker.
    label : str, default="Poles"
        Label for the supplied poles.
    figsize : tuple, default=(6, 6)
        Size used only when creating a figure.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Axes with equal aspect ratio and real/imaginary labels.

    Raises
    ------
    ValueError
        If poles are not a finite numeric vector.

    Notes
    -----
    Numerical poles can be inaccurate near repeated eigenvalues. The plot is
    a diagnostic; use ``classify_stability`` for the local stability conclusion.
    """
    values = _analysis_vector(poles, "poles", complex_values=True)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    angle = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(angle), np.sin(angle), color="0.5", linestyle="--", linewidth=1)
    ax.scatter(values.real, values.imag, color=color, marker=marker, label=label)
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    ax.set_aspect("equal", adjustable="datalim")
    if label is not None and len(values):
        ax.legend()
    return ax


def plot_hysteresis(
    x,
    y,
    *,
    ax: Optional[Axes] = None,
    arrows: Sequence[int] = (),
    color="#4c72b0",
    label: Optional[str] = None,
    linewidth: float = 1.5,
    xlabel: str = "Input",
    ylabel: str = "Output",
    figsize: Tuple[int, int] = (10, 6),
) -> Axes:
    """Plot a supplied input-output trajectory in sample order.

    Parameters
    ----------
    x, y : array-like of shape (n_samples,) or (n_samples, 1)
        Matching input and output samples. The caller selects transients,
        histories, cycles and the physical input channel before plotting.
    ax : matplotlib.axes.Axes, optional
        Existing axes for overlays; otherwise a figure is created.
    arrows : sequence of int, default=()
        Sample indices at which to draw arrows from sample i to i+1.
        Repeated consecutive points produce no arrow.
    color : color, default="#4c72b0"
        Trajectory and arrow color.
    label : str, optional
        Legend label for this trajectory.
    linewidth : float, default=1.5
        Trajectory width.
    xlabel, ylabel : str
        Axis labels.
    figsize : tuple, default=(10, 6)
        Size used only when creating a figure.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Axes for overlays, customization and figure export.

    Raises
    ------
    ValueError
        If samples are not finite, shapes differ or arrow indices are invalid.

    Notes
    -----
    The last sample is never connected to the first automatically. The function
    does not simulate, discard transients, infer branches or demonstrate
    rate-independent hysteresis from the appearance of a loop.
    """
    x, y = _analysis_vector(x, "x"), _analysis_vector(y, "y")
    if x.shape != y.shape:
        raise ValueError("x and y must have matching shapes.")
    indices = np.asarray(arrows)
    if indices.ndim != 1 or (
        indices.size
        and (
            indices.dtype.kind not in "iu"
            or np.any(indices < 0)
            or np.any(indices >= len(x) - 1)
        )
    ):
        raise ValueError("arrows must contain indices from 0 to n_samples-2.")
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.plot(x, y, color=color, linewidth=linewidth, label=label)
    for arrow in indices:
        index = int(arrow)
        start, end = (x[index], y[index]), (x[index + 1], y[index + 1])
        if start != end:
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={"arrowstyle": "->", "color": color},
            )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if label is not None:
        ax.legend()
    return ax
