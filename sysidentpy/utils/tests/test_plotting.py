"""Tests for plotting functions."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from sysidentpy.utils import plot_equilibria, plot_hysteresis, plot_poles


@pytest.fixture
def axes():
    figure, ax = plt.subplots()
    yield ax
    plt.close(figure)


def test_equilibria_are_not_connected_implicitly(axes):
    x, y = np.array([0, 0, 1, 1]), np.array([-1, 1, -2, 2])
    before = y.copy()
    result = plot_equilibria(
        x,
        y,
        ax=axes,
        stability=[
            "asymptotically_stable",
            "unstable",
            "inconclusive",
            "no_output_dynamics",
        ],
    )
    assert result is axes
    assert len(axes.lines) == 0
    assert len(axes.collections) == 4
    assert_array_equal(y, before)
    assert len(axes.get_legend().texts) == 4


def test_explicit_branch_preserves_supplied_order(axes):
    plot_equilibria(
        [2, 0, 1],
        [4, 1, 2],
        connect=True,
        ax=axes,
        label="Chosen branch",
        color="black",
    )
    assert_allclose(axes.lines[0].get_xdata(), [2, 0, 1])
    assert_allclose(axes.lines[0].get_ydata(), [4, 1, 2])


def test_poles_keep_complex_parts_and_unit_circle(axes):
    points = np.array([0.5 + 0.25j, 0.5 - 0.25j, 1.2])
    result = plot_poles(points, ax=axes)
    assert result is axes
    assert_allclose(
        axes.collections[0].get_offsets(), np.column_stack([points.real, points.imag])
    )
    assert_allclose(
        axes.lines[0].get_xdata() ** 2 + axes.lines[0].get_ydata() ** 2, 1, atol=1e-15
    )
    assert axes.get_aspect() == 1


def test_hysteresis_preserves_samples_and_does_not_close_loop(axes):
    x, y = np.array([[0], [1], [0.5]]), np.array([[1], [2], [3]])
    result = plot_hysteresis(x, y, ax=axes, arrows=[0], label="Cycle")
    assert result is axes
    assert_allclose(axes.lines[0].get_xdata(), x[:, 0])
    assert_allclose(axes.lines[0].get_ydata(), y[:, 0])
    assert len(axes.lines[0].get_xdata()) == 3
    assert len(axes.texts) == 1
    assert axes.texts[0].xy == (1, 2)


def test_hysteresis_repeated_point_omits_arrow(axes):
    plot_hysteresis([1, 1], [2, 2], arrows=[0], ax=axes)
    assert not axes.texts


def test_hysteresis_accepts_unsigned_arrow_indices(axes):
    plot_hysteresis([0, 1], [2, 3], arrows=np.array([0], dtype=np.uint64), ax=axes)
    assert axes.texts[0].xy == (1, 3)


@pytest.mark.parametrize(
    ("function", "args"),
    [(plot_equilibria, ([], [])), (plot_poles, ([],)), (plot_hysteresis, ([], []))],
)
def test_empty_results_and_created_axes(function, args):
    ax = function(*args)
    assert ax is not None
    plt.close(ax.figure)


@pytest.mark.parametrize("values", [[np.nan], [np.inf], [[1, 2]], ["1"]])
def test_invalid_plot_series(values, axes):
    with pytest.raises(ValueError, match="poles"):
        plot_poles(values, ax=axes)


@pytest.mark.parametrize("arrows", [[-1], [1], [0.5], [True], [[0]], 0])
def test_invalid_arrow_indices(arrows, axes):
    with pytest.raises(ValueError, match="arrows"):
        plot_hysteresis([0, 1], [0, 1], ax=axes, arrows=arrows)


def test_invalid_shapes_and_stability_labels(axes):
    with pytest.raises(ValueError, match="matching"):
        plot_hysteresis([0], [0, 1], ax=axes)
    with pytest.raises(ValueError, match="matching"):
        plot_equilibria([0], [0, 1], ax=axes)
    with pytest.raises(ValueError, match="stability"):
        plot_equilibria([0], [0], ax=axes, stability=["stable"])
    with pytest.raises(ValueError, match="stability"):
        plot_equilibria([0], [0], ax=axes, stability=[])


def test_plot_boundary_accepts_strict_backend_without_mutation(axes):
    xp = pytest.importorskip("array_api_strict")
    values = xp.asarray([0.0, 1.0])
    plot_hysteresis(values, values, ax=axes)
    assert_allclose(axes.lines[0].get_xdata(), [0, 1])
    assert float(values[1]) == 1


def test_equilibria_accept_numpy_rgba_color(axes):
    color = np.array([0.2, 0.4, 0.5, 1.0])
    plot_equilibria(
        [0, 1],
        [1, 2],
        stability=["unstable", "unstable"],
        connect=True,
        color=color,
        ax=axes,
    )
    assert_allclose(axes.collections[0].get_facecolors(), color.reshape(1, 4))
    assert_allclose(axes.lines[0].get_color(), color)


@pytest.mark.parametrize("labels", [[{}], [None], [1]])
def test_invalid_stability_label_types(labels, axes):
    with pytest.raises(ValueError, match="stability"):
        plot_equilibria([0], [0], stability=labels, ax=axes)
    assert not axes.collections
