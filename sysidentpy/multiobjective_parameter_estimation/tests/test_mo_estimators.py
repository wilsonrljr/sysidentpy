"""Tests for AILS methods."""

from decimal import Decimal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal

from sysidentpy.basis_function import Polynomial
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.multiobjective_parameter_estimation import AILS
from sysidentpy.multiobjective_parameter_estimation.estimators import (
    get_term_clustering,
)
from sysidentpy.parameter_estimation import LeastSquares
from sysidentpy.utils.narmax_tools import set_weights

df_train = np.genfromtxt(
    "https://raw.githubusercontent.com/wilsonrljr/sysidentpy-data/refs/heads/main/datasets/buck/buck_id.csv",
    delimiter=",",
    skip_header=True,
)

Vd = 24
Uo = np.linspace(0, 4, 50)
Yo = (4 - Uo) * Vd / 3
Uo = Uo.reshape(-1, 1)
Yo = Yo.reshape(-1, 1)

gain = -8 * np.ones(len(Uo)).reshape(-1, 1)
x_train = df_train[:, 1].reshape(-1, 1)
y_train = df_train[:, 2].reshape(-1, 1)

w = set_weights(static_function=True, static_gain=True)

final_model = np.array(
    [
        [1001, 0],
        [1002, 0],
        [2001, 1001],
        [0, 0],
        [1001, 1001],
        [2001, 0],
        [1002, 1001],
        [1002, 1002],
    ]
)


def test_default_values():
    default = {
        "static_gain": True,
        "static_function": True,
        "final_model": np.zeros((1, 1)),
        "normalize": True,
    }
    model = AILS()
    model_values = [
        model.static_gain,
        model.static_function,
        model.final_model,
        model.normalize,
    ]
    assert list(default.values()) == model_values


def test_get_term_clustering():
    qit = np.array([[0, 0], [1, 0], [2, 0], [1, 1], [2, 1]])

    expected_result = np.array(np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1]]))
    result = get_term_clustering(qit)
    assert_array_equal(result, expected_result)


def test_build_linear_mapping():
    estimator = AILS(final_model=final_model)
    R, qit = estimator.build_linear_mapping()
    expected_result = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1]])
    assert_array_equal(expected_result, qit)
    assert isinstance(R, np.ndarray)
    assert isinstance(qit, np.ndarray)
    assert R.shape == (5, 8)
    assert qit.shape == (5, 2)
    assert R.dtype == int
    assert qit.dtype == int


def test_degree_one_static_mapping_preserves_linear_terms():
    model = np.array([[0], [1001], [1002], [2001]])
    estimator = AILS(final_model=model)
    u_static = np.array([[-2.0], [0.0], [3.0]])
    y_static = np.array([[-4.0], [2.0], [-1.0]])

    mapping, exponents = estimator.build_linear_mapping()
    assert_array_equal(exponents, [[0, 0], [1, 0], [0, 1]])
    assert_array_equal(mapping, [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]])

    qr, _, _ = estimator.build_static_function_information(u_static, y_static)
    assert_array_equal(qr, [[1, -4, -4, -2], [1, 2, 2, 0], [1, -1, -1, 3]])


def test_build_static_function_information():
    mo_estimator = AILS(final_model=final_model)
    QR, static_covariance, static_response = (
        mo_estimator.build_static_function_information(Uo, Yo)
    )
    # those values were taken from matlab implementation to compare
    # with this scenario
    static_covariance_mat = np.array(
        [
            [
                1.72408163e04,
                1.72408163e04,
                1.67183673e04,
                8.00000000e02,
                4.17959184e05,
                1.04489796e03,
                4.17959184e05,
                4.17959184e05,
            ],
            [
                1.72408163e04,
                1.72408163e04,
                1.67183673e04,
                8.00000000e02,
                4.17959184e05,
                1.04489796e03,
                4.17959184e05,
                4.17959184e05,
            ],
            [
                1.67183673e04,
                1.67183673e04,
                2.67605287e04,
                1.04489796e03,
                3.20903526e05,
                2.08979592e03,
                3.20903526e05,
                3.20903526e05,
            ],
            [
                8.00000000e02,
                8.00000000e02,
                1.04489796e03,
                5.00000000e01,
                1.72408163e04,
                1.00000000e02,
                1.72408163e04,
                1.72408163e04,
            ],
            [
                4.17959184e05,
                4.17959184e05,
                3.20903526e05,
                1.72408163e04,
                1.08074657e07,
                1.67183673e04,
                1.08074657e07,
                1.08074657e07,
            ],
            [
                1.04489796e03,
                1.04489796e03,
                2.08979592e03,
                1.00000000e02,
                1.67183673e04,
                2.69387755e02,
                1.67183673e04,
                1.67183673e04,
            ],
            [
                4.17959184e05,
                4.17959184e05,
                3.20903526e05,
                1.72408163e04,
                1.08074657e07,
                1.67183673e04,
                1.08074657e07,
                1.08074657e07,
            ],
            [
                4.17959184e05,
                4.17959184e05,
                3.20903526e05,
                1.72408163e04,
                1.08074657e07,
                1.67183673e04,
                1.08074657e07,
                1.08074657e07,
            ],
        ]
    )
    static_response_mat = np.array(
        [
            [17240.81632653],
            [17240.81632653],
            [16718.36734694],
            [800.0],
            [417959.18367347],
            [1044.89795918],
            [417959.18367347],
            [417959.18367347],
        ]
    )
    assert_allclose(static_covariance_mat, static_covariance)
    assert_allclose(static_response_mat, static_response)
    assert_almost_equal(QR.mean(), 136.2933673469388)
    assert QR.shape == (50, 8)


def test_build_static_gain_information():
    mo_estimator = AILS(final_model=final_model)
    HR, gain_covariance, gain_response = mo_estimator.build_static_gain_information(
        Uo, Yo, gain
    )
    g = gain.ravel()
    u = Uo.ravel()
    y = Yo.ravel()
    expected = np.column_stack(
        (
            g,
            g,
            y + u * g,
            np.zeros_like(g),
            2 * y * g,
            np.ones_like(g),
            2 * y * g,
            2 * y * g,
        )
    )
    assert_allclose(HR, expected)
    assert_allclose(gain_covariance, expected.T @ expected)
    assert_allclose(gain_response, expected.T @ gain)


def test_mixed_gain_without_constant_and_at_zero():
    estimator = AILS(final_model=np.array([[2001, 1001]]))
    hr, _, _ = estimator.build_static_gain_information(
        [2, 0, 2, 0], [3, 3, 0, 0], [4, 4, 4, 4]
    )
    assert_allclose(hr[:, 0], [11, 3, 8, 0])


def test_zero_partial_derivative_avoids_overflow():
    estimator = AILS(final_model=np.array([[1001, 1001], [2001, 0]]))
    with np.errstate(over="raise", invalid="raise"):
        hr, _, _ = estimator.build_static_gain_information(
            x_static=[1], y_static=[1e155], gain=[0]
        )
    assert_allclose(hr, [[0, 1]])


def test_zero_gain_skips_output_derivative_at_each_operating_point():
    estimator = AILS(
        final_model=np.array([[1001, 1001, 1001], [2001, 0, 0], [3001, 0, 0]])
    )
    with np.errstate(over="raise", invalid="raise"):
        hr, _, _ = estimator.build_static_gain_information(
            x_static=[[1, 1], [1, 1]], y_static=[1e155, 2], gain=[[0, 0], [0, -2]]
        )
    assert_allclose(hr, [[0, 1, 0], [0, 0, 1], [0, 1, 0], [-24, 0, 1]])


def test_static_products_with_extreme_factors():
    mixed = [2001, 2001, 1001, 1001]
    estimator = AILS(final_model=np.array([mixed]))
    # (y*u)**2 is exactly 0 or 1 even though y**2 overflows or underflows.
    large, small = 2.0**550, 2.0**-550
    with np.errstate(all="raise"):
        qr, _, _ = estimator.build_static_function_information(
            [0, small, large], [large, large, small]
        )
        gain_model = AILS(final_model=np.array([mixed, [2001, 0, 0, 0]]))
        hr, _, _ = gain_model.build_static_gain_information([0], [large], [0])
    assert_array_equal(qr, [[0], [1], [1]])
    assert_array_equal(hr, [[0, 1]])


def test_static_gain_scales_derivative_before_rounding():
    estimator = AILS(final_model=np.array([[1001, 1001, 1001], [3001, 0, 0]]))
    with np.errstate(all="raise"):
        hr, _, _ = estimator.build_static_gain_information(
            [[0, 1]], [2.0**550], [[0, 2.0**-800]]
        )
    assert_array_equal(hr, [[0, 0], [3 * 2.0**300, 1]])


def test_static_gain_cancels_large_partial_derivatives():
    estimator = AILS(final_model=np.array([[2001, 1001, 1001]]))
    # For y**2*u with u=y and g=-1/2, the total derivative is y**2 - y**2.
    with np.errstate(all="raise"):
        hr, gram, response = estimator.build_static_gain_information(
            [2.0**550], [2.0**550], [-0.5]
        )
    for matrix in (hr, gram, response):
        assert_array_equal(matrix, [[0]])


def test_static_gain_is_independent_of_other_operating_points():
    estimator = AILS(final_model=np.array([[2001, 1001], [3001, 0]]))
    scale, delta, tiny = 2.0**100, 2.0**-27, 2.0**-600
    x = np.array([[(1 + delta) * scale, 1], [tiny, 2], [3, 4]])
    y = np.array([-scale, 0, 1])
    gain = np.array([[1 - delta, 0], [tiny, 1], [2, -1]])
    # Only the second point underflows in u * gain.
    batch, _, _ = estimator.build_static_gain_information(x, y, gain)
    for i in range(len(y)):
        point = slice(i, i + 1)
        single, _, _ = estimator.build_static_gain_information(
            x[point], y[point], gain[point]
        )
        assert_array_equal(batch[2 * i : 2 * (i + 1)], single)


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_static_information_requires_finite_observations(value):
    estimator = AILS(final_model=np.array([[2001]]))
    with pytest.raises(ValueError, match="x_static must contain finite values"):
        estimator.build_static_function_information([value], [0])


@pytest.mark.parametrize("object_array", [False, True])
@pytest.mark.parametrize("name", ["X_static", "y_static", "gain"])
def test_ails_rejects_complex_static_data(name, object_array):
    estimator = AILS(final_model=np.array([[1001, 0], [2001, 0]]))
    data = {"X_static": [1.0], "y_static": [2.0], "gain": [0.5]}
    data[name] = np.array(
        [np.complex128(1 + 2j)], dtype=object if object_array else complex
    )
    x = np.arange(6.0)[:, None]
    with pytest.raises(ValueError, match="real"):
        estimator.estimate(X=x, y=x, weighing_matrix=np.ones((3, 1)), **data)
    with pytest.raises(ValueError, match="real"):
        estimator.build_static_gain_information(
            data["X_static"], data["y_static"], data["gain"]
        )
    if name != "gain":
        with pytest.raises(ValueError, match="real"):
            estimator.build_static_function_information(
                data["X_static"], data["y_static"]
            )


def test_static_partial_gains_for_two_inputs():
    # y*u*v and u**2*v, evaluated at two operating points.
    estimator = AILS(final_model=np.array([[3001, 2001, 1001], [3001, 2002, 2001]]))
    u = [[2, 5], [0, 3]]
    y = [3, 2]
    qr, _, _ = estimator.build_static_function_information(u, y)
    hr, gram, response = estimator.build_static_gain_information(
        u, y, [[4, -1], [2, 1]]
    )
    expected = np.array([[55, 20], [-4, 4], [6, 0], [0, 0]])
    assert_allclose(qr, [[30, 20], [0, 0]])
    assert_allclose(hr, expected)
    assert_allclose(gram, expected.T @ expected)
    assert_allclose(response.ravel(), expected.T @ [4, -1, 2, 1])
    with pytest.raises(ValueError, match="one column per input"):
        estimator.build_static_gain_information([2, 5], y, [4, 2])
    with pytest.raises(ValueError, match="one gain per operating point and input"):
        estimator.build_static_gain_information(u, y, [4, 2])


def test_estimate_with_partial_gains():
    rng = np.random.default_rng(82)
    x = rng.uniform(-1, 1, size=(80, 2))
    y = np.zeros((80, 1))
    for k in range(1, len(x)):
        y[k] = 0.25 * y[k - 1] + x[k - 1, 0] ** 2 * x[k - 1, 1]
    estimator = AILS(
        final_model=np.array([[1001, 0, 0], [3001, 2001, 2001]]), normalize=False
    )
    u, v = x[:6].T
    equilibrium = u**2 * v / 0.75
    gains = np.column_stack((2 * u * v, u**2)) / 0.75
    objectives, _, theta, hr, _, _ = estimator.estimate(
        y=y,
        X=x,
        X_static=x[:6],
        y_static=equilibrium,
        gain=gains,
        weighing_matrix=np.ones((3, 1)),
    )
    assert_allclose(theta[0], [0.25, 1])
    assert_allclose(hr @ theta[0], gains.ravel())
    assert_allclose(objectives, 0, atol=1e-24)


@pytest.mark.parametrize("missing", ["X_static", "y_static", "gain"])
def test_estimate_requires_data_for_enabled_objectives(missing):
    estimator = AILS(final_model=np.array([[2001]]))
    data = {"X_static": [1], "y_static": [2], "gain": [2]}
    del data[missing]
    with pytest.raises(ValueError, match=missing.lower()):
        estimator.estimate(X=[1, 0], y=[0, 2], weighing_matrix=np.ones((3, 1)), **data)


def test_estimate_accepts_explicit_zero_gain():
    estimator = AILS(final_model=np.array([[2001]]))
    _, _, theta, _, _, _ = estimator.estimate(
        X=[1, 0],
        y=[0, 2],
        X_static=[1],
        y_static=[2],
        gain=[0],
        weighing_matrix=np.ones((3, 1)),
    )
    # Minimize (2 - b)**2 + (2 - b)**2 + b**2.
    assert_allclose(theta, [[4 / 3]])


def test_estimate_rejects_empty_static_data():
    estimator = AILS(final_model=np.array([[2001]]))
    with pytest.raises(ValueError, match="operating point"):
        estimator.estimate(
            X=[1, 0],
            y=[0, 2],
            X_static=[],
            y_static=[],
            gain=[],
            weighing_matrix=np.eye(3),
        )


@pytest.mark.parametrize(
    "weights", [None, np.ones((1, 1)), np.ones((3, 1)), np.empty((2, 0)), np.ones(2)]
)
def test_estimate_requires_one_weight_per_objective(weights):
    estimator = AILS(final_model=np.array([[2001]]), static_function=False)
    with pytest.raises(ValueError, match="weighing_matrix"):
        estimator.estimate(
            X=[1, 0],
            y=[0, 2],
            X_static=[1],
            y_static=[2],
            gain=[3],
            weighing_matrix=weights,
        )


@pytest.mark.parametrize("candidate", [[0, 0], [2, -1]])
def test_estimate_rejects_invalid_weight_columns(candidate):
    estimator = AILS(final_model=np.array([[2001]]), static_gain=False)
    weights = np.column_stack((np.eye(2), candidate))
    with pytest.raises(ValueError, match="weighing_matrix"):
        estimator.estimate(
            X=[1, 0], y=[0, 1], X_static=[1], y_static=[-1], weighing_matrix=weights
        )


def test_estimate_dynamic_only():
    estimator = AILS(
        final_model=np.array([[2001]]), static_function=False, static_gain=False
    )
    _, _, theta, _, _, _ = estimator.estimate(X=[1, 0], y=[0, 2])
    assert_allclose(theta, [[2]])


def test_estimate_weight_and_cost_order():
    estimator = AILS(final_model=np.array([[2001]]), normalize=False)
    costs, _, theta, _, _, _ = estimator.estimate(
        X=np.array([[1.0], [0.0]]),
        y=np.array([0.0, 1.0]),
        X_static=[2],
        y_static=[2],
        gain=[5],
        weighing_matrix=np.array([[1], [2], [3]]),
    )
    # Minimize (1 - b)**2 + 2*(2 - 2*b)**2 + 3*(5 - b)**2.
    assert_allclose(theta, [[2]])
    assert_allclose(costs[:, 0], [1, 9, 4])


def test_estimate_accepts_vector_and_column_dynamic_output():
    estimator = AILS(final_model=np.array([[2001]]), normalize=False)
    y = np.array([0.0, 0.0, 2.0, 4.0, 6.0])
    data = {
        "X": np.arange(len(y))[:, None],
        "X_static": [1],
        "y_static": [2],
        "gain": [2],
        "weighing_matrix": np.ones((3, 1)),
    }
    column = estimator.estimate(y=y[:, None], **data)
    vector = estimator.estimate(y=y, **data)
    assert_allclose(vector[2], [[2]])
    for actual, expected in zip(vector, column, strict=True):
        assert_allclose(actual, expected)


def test_build_psi_rejects_missing_input_channel():
    estimator = AILS(final_model=np.array([[3001, 0]]))
    x = np.arange(6.0)[:, None]
    with pytest.raises(ValueError, match="2 input columns"):
        estimator.build_psi(x, 2 * x)


@pytest.mark.parametrize("n_samples", [0, 2])
def test_estimate_requires_samples_after_lagging(n_samples):
    estimator = AILS(
        final_model=np.array([[2002]]), static_function=False, static_gain=False
    )
    x = np.ones((n_samples, 1))
    with pytest.raises(ValueError, match="max_lag"):
        estimator.estimate(X=x, y=x)
    assert estimator.max_lag == 1


def test_estimate_rejects_complex_dynamic_inputs():
    estimator = AILS(final_model=np.array([[2001]]))
    x = np.arange(6.0)[:, None]
    with pytest.raises(ValueError, match="X must contain real values"):
        estimator.estimate(X=x + 1j, y=x)


def test_estimate_rejects_multiple_dynamic_outputs():
    estimator = AILS(final_model=np.array([[2001]]))
    with pytest.raises(ValueError, match="one output per sample"):
        estimator.estimate(X=np.ones((5, 1)), y=np.ones((5, 2)))


def test_estimate_sixth_degree_input_term():
    estimator = AILS(final_model=np.full((1, 6), 2001), normalize=False)
    x = np.linspace(0, 1, 10)[:, None]
    y = np.zeros_like(x)
    y[1:] = 2 * x[:-1] ** 6
    objectives, _, theta, hr, qr, _ = estimator.estimate(
        X=x, y=y, X_static=[1], y_static=[2], gain=[12], weighing_matrix=np.ones((3, 1))
    )
    assert_allclose(theta, [[2]])
    assert_allclose(qr, [[1]])
    assert_allclose(hr, [[6]])
    assert_allclose(objectives, 0, atol=1e-24)


def test_estimate_preserves_frols_terms_with_reversed_input_lags():
    rng = np.random.default_rng(24)
    x = rng.uniform(-1, 1, (200, 1))
    y = np.zeros_like(x)
    y[2:] = 0.5 * x[1:-1] + 2 * x[1:-1] * x[:-2]
    model = FROLS(
        model_type="NFIR",
        xlag=[2, 1],
        basis_function=Polynomial(degree=2),
        estimator=LeastSquares(),
        n_terms=2,
        order_selection=False,
    )
    model.fit(X=x, y=y)
    original = model.final_model.copy()
    assert np.any(np.all(original == [2001, 2002], axis=1))

    estimator = AILS(final_model=model.final_model, normalize=False)
    objectives, _, theta, _, _, _ = estimator.estimate(
        X=x,
        y=y,
        X_static=[0.5],
        y_static=[0.75],
        gain=[2.5],
        weighing_matrix=np.ones((3, 1)),
    )
    assert_array_equal(estimator.final_model, [[2001, 0], [2002, 2001]])
    assert_allclose(theta, [[0.5, 2]])
    assert_allclose(objectives, 0, atol=1e-24)
    assert_array_equal(model.final_model, original)


@pytest.mark.parametrize(
    "codes",
    [[[2002, 0], [2000, 0]], [[2001, 2002], [2002, 2001]]],
    ids=["missing-term", "duplicate-product"],
)
def test_build_psi_preserves_model_if_terms_do_not_match(codes):
    estimator = AILS(final_model=np.array(codes))
    data = np.arange(6.0)[:, None]
    with pytest.raises(ValueError, match="distinct polynomial regressor"):
        estimator.build_psi(data, data)
    assert_array_equal(estimator.final_model, codes)
    assert estimator.max_lag == 1


@pytest.mark.parametrize(
    ("y", "expected"),
    [([0, 1, 2, 3], [1 / 7, 1]), ([0, 0, 0, 0], [0, 0])],
)
def test_normalize_zero_objectives_and_norm(y, expected):
    estimator = AILS(final_model=np.array([[2001, 2001]]), static_function=False)
    # At u=0 the gain of theta*u**2 is zero for every candidate.
    with np.errstate(divide="raise", invalid="raise"):
        objectives, norm, _, _, _, position = estimator.estimate(
            X=np.ones((4, 1)),
            y=np.array(y, dtype=float)[:, None],
            X_static=[0],
            y_static=[0],
            gain=[0],
            weighing_matrix=np.eye(2),
        )
    assert_allclose(objectives[0], expected)
    assert_array_equal(objectives[1], [0, 0])
    assert_allclose(norm, expected)
    assert position == 0


@pytest.mark.parametrize("scale", [2.0**-300, 2.0**300])
def test_estimate_selects_best_candidate_at_extreme_scales(scale):
    estimator = AILS(final_model=np.array([[2001, 2001]]), static_function=False)
    # The gain-only and dynamic-only fits have costs 14*scale**2 and 2*scale**2.
    _, norm, _, _, _, position = estimator.estimate(
        X=np.ones((4, 1)),
        y=scale * np.arange(4)[:, None],
        X_static=[0],
        y_static=[0],
        gain=[0],
        weighing_matrix=np.array([[0, 1], [1, 0]]),
    )
    assert position == 1
    assert_allclose(norm, [1, 1 / 7])


def test_build_psi_expands_lags_for_multiple_inputs():
    final_model_multi = np.array([[3001, 1001]])
    estimator = AILS(final_model=final_model_multi)
    X = np.column_stack([np.arange(6.0), np.arange(6.0) + 1])
    y = np.arange(6.0).reshape(-1, 1)
    psi = estimator.build_psi(X, y)
    expected = y[:-1, 0] * X[:-1, 1]
    assert psi.shape == (X.shape[0] - estimator.max_lag, 1)
    assert_allclose(psi.ravel(), expected)


@pytest.mark.parametrize(
    ("static_function", "static_gain"), [(True, False), (False, True), (True, True)]
)
def test_estimate_uses_same_static_data_for_regressors_and_costs(
    static_function, static_gain
):
    estimator = AILS(
        final_model=np.array([[1001, 0], [2001, 0]]),
        static_function=static_function,
        static_gain=static_gain,
        normalize=False,
    )
    x = np.arange(8.0)[:, None]
    fit_data = {
        "X": x,
        "y": x / 2,
        "weighing_matrix": np.ones((1 + static_function + static_gain, 1)),
    }
    points = [Decimal("0.5"), Decimal("1.25")]
    outputs = [Decimal("0.3"), Decimal("0.75")]
    gains = [Decimal("0.4"), Decimal("0.5")]
    actual = estimator.estimate(
        X_static=points, y_static=outputs, gain=gains, **fit_data
    )
    expected = estimator.estimate(
        X_static=[0.5, 1.25], y_static=[0.3, 0.75], gain=[0.4, 0.5], **fit_data
    )
    for result, reference in zip(actual, expected, strict=True):
        assert_allclose(result, reference)


def test_estimate():
    mo_estimator = AILS(final_model=final_model)
    J, E, theta, _, _, position = mo_estimator.estimate(
        y=y_train, gain=gain, y_static=Yo, X_static=Uo, X=x_train, weighing_matrix=w
    )
    # Solve the weighted problem directly on the stacked regressors.
    u = Uo.ravel()
    y = Yo.ravel()
    g = gain.ravel()
    one = np.ones_like(u)
    # build_psi orders the terms as 1, y1, y2, u1, y1², y2*y1, u1*y1, y2².
    static = np.column_stack((one, y, y, u, y**2, y**2, u * y, y**2))
    slope = np.column_stack(
        (np.zeros_like(g), g, g, one, 2 * y * g, 2 * y * g, y + u * g, 2 * y * g)
    )
    psi = mo_estimator.build_psi(x_train, y_train)
    weights = np.sqrt(w[:, position])
    design = np.vstack((weights[0] * psi, weights[1] * static, weights[2] * slope))
    response = np.vstack((weights[0] * y_train[2:], weights[1] * Yo, weights[2] * gain))
    expected = np.linalg.lstsq(design, response, rcond=None)[0]
    assert_allclose(theta[position], expected.ravel(), rtol=1e-5)
    assert J.shape == (3, 2295)
    assert E.shape == (2295,)
    assert position == 2144


@pytest.mark.parametrize(
    ("static_function", "static_gain", "order"),
    [
        (False, False, [0]),
        (True, False, [0, 2]),
        (False, True, [0, 1]),
        (True, True, [0, 1, 2]),
    ],
)
def test_enabled_objectives_preserve_cost_order(static_function, static_gain, order):
    estimator = AILS(static_function=static_function, static_gain=static_gain)
    data = [np.full((3, 1), i) for i in range(3)]
    expected = [data[i] for i in order]
    assert_array_equal(estimator.build_system_data(*data), expected)
    assert_array_equal(estimator.build_affine_data(*data), expected)
