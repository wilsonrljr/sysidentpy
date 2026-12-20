"""Analytical checks for fixed points and lag-dependent local dynamics."""

from collections import UserList, deque
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from sysidentpy import config_context
from sysidentpy._lib._array_api import device
from sysidentpy.basis_function import Bilinear, Fourier, Polynomial
from sysidentpy.model_analysis import (
    classify_stability,
    equilibrium_polynomial,
    find_equilibria,
    linearize,
)
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.parameter_estimation import LeastSquares
from sysidentpy.tests._array_api_asserts import assert_array_equal as xp_assert_equal


def polynomial_model(codes, coefficients, model_type="NAR", n_inputs=0):
    """Represent a known polynomial with the public fitted-model attributes."""
    return SimpleNamespace(
        basis_function=Polynomial(degree=len(codes[0])),
        final_model=np.array(codes),
        theta=np.asarray(coefficients, dtype=float).reshape(-1, 1),
        model_type=model_type,
        n_inputs=n_inputs,
    )


def test_logistic_equilibria_and_local_stability():
    model = polynomial_model([[1001, 0], [1001, 1001]], [2.8, -2.8])
    roots = find_equilibria(model).values
    assert_allclose(roots, [0, 1 - 1 / 2.8], atol=1e-14)
    origin = linearize(model, equilibrium=roots[0])
    nonzero = linearize(model, equilibrium=roots[1])
    assert_allclose(origin.poles, [2.8])
    assert classify_stability(origin).status == "unstable"
    assert_allclose(nonzero.poles, [-0.8])
    assert classify_stability(nonzero).status == "asymptotically_stable"
    assert nonzero.input_coefficients.shape == (0, 0)


@pytest.mark.parametrize(
    "inputs",
    [
        np.array([2**53 + 1, 2**53], dtype=np.int64),
        [np.uint64(2**53 + 1), float(2**53)],
        [np.array(2**53 + 1), float(2**53)],
        [np.iinfo(np.uint64).max, 0],
        deque([2**53 + 1, float(2**53)]),
        UserList([2**53 + 1, float(2**53)]),
        range(2**63 - 1, 2**63 + 1),
    ],
)
def test_lossy_inputs_cannot_change_the_local_multiplier(inputs):
    model = polynomial_model([[2001, 1001], [3001, 1001]], [2, -2], "NARMAX", 2)
    with pytest.raises(ValueError, match=r"input_value.*exactly representable"):
        linearize(model, equilibrium=0, input_value=inputs)


@pytest.mark.parametrize("container", [list, deque, UserList])
def test_exact_large_integer_inputs_preserve_the_local_multiplier(container):
    model = polynomial_model([[2001, 1001], [3001, 1001]], [2, -2], "NARMAX", 2)
    local = linearize(model, equilibrium=0, input_value=container([2**53 + 2, 2**53]))
    assert_array_equal(local.poles, [4])
    assert classify_stability(local).status == "unstable"


def test_lossy_model_coefficients_are_rejected():
    model = polynomial_model([[1001]], [0])
    model.theta = np.array([[2**53 + 1]], dtype=np.uint64)
    with pytest.raises(ValueError, match=r"theta.*exactly representable"):
        equilibrium_polynomial(model)


def test_constant_input_changes_equilibria_and_stability():
    model = polynomial_model(
        [[1001, 0], [1001, 1001], [2001, 0]],
        [0.5, 0.1, 0.2],
        "NARMAX",
        1,
    )
    roots = find_equilibria(model, input_value=1).values
    expected = np.array([(0.5 - np.sqrt(0.17)) / 0.2, (0.5 + np.sqrt(0.17)) / 0.2])
    assert_allclose(roots, expected)
    for root, status in zip(roots, ["asymptotically_stable", "unstable"], strict=True):
        local = linearize(model, equilibrium=root, input_value=1)
        assert_allclose(local.output_coefficients, [0.5 + 0.2 * root])
        assert_allclose(local.input_coefficients, [[0.2]])
        assert classify_stability(local).status == status
    assert find_equilibria(model, input_value=4).values.size == 0
    # The stored binary values 0.1 and 0.2 do not give an exact fold at 3.125.
    assert find_equilibria(model, input_value=3.125).values.size == 0


def test_delays_require_companion_matrix_not_equilibrium_slope():
    model = polynomial_model([[1001], [1002]], [0.8, -1.4])
    assert_array_equal(find_equilibria(model).values, [0])
    local = linearize(model, equilibrium=0)
    assert_allclose(local.state_matrix, [[0.8, -1.4], [1, 0]])
    assert_allclose(
        np.sort_complex(local.poles), np.sort_complex(np.roots([1, -0.8, 1.4]))
    )
    assert local.spectral_radius == pytest.approx(np.sqrt(1.4))
    assert abs(np.sum(local.output_coefficients)) < 1
    assert classify_stability(local).status == "unstable"


def lagged_polynomial(v):
    """Evaluate the original polynomial for the finite difference check."""
    y1, y2, u11, u12, u21, u23 = v
    return (
        -5.2
        + 0.5 * y1
        + 0.2 * y2
        + 0.1 * y1 * y2
        + 0.3 * u11 * y1
        + 0.4 * u23**2
        + 0.2 * u12 * u21
    )


def test_multivariable_derivatives_keep_each_input_and_lag():
    model = polynomial_model(
        [
            [0, 0],
            [1001, 0],
            [1002, 0],
            [1001, 1002],
            [2001, 1001],
            [3003, 3003],
            [2002, 3001],
        ],
        [-5.2, 0.5, 0.2, 0.1, 0.3, 0.4, 0.2],
        "NARMAX",
        2,
    )
    local = linearize(model, equilibrium=1, input_value=[2, 3])
    assert_allclose(local.output_coefficients, [1.2, 0.3])
    assert_allclose(local.input_coefficients, [[0.3, 0.6, 0], [0.4, 0, 2.4]])

    point = np.array([1, 1, 2, 2, 3, 3], dtype=float)
    gradient = [
        (lagged_polynomial(point + delta) - lagged_polynomial(point - delta)) / 2e-5
        for delta in np.eye(6) * 1e-5
    ]
    assert_allclose(gradient, [1.2, 0.3, 0.3, 0.6, 0.4, 2.4], rtol=1e-9, atol=1e-9)


def test_derivatives_at_zero_do_not_divide_by_operating_point():
    model = polynomial_model(
        [[1001, 1001], [1001, 2001], [2001, 2001], [2002, 0]],
        [3, 4, 5, 2],
        "NARMAX",
        1,
    )
    local = linearize(model, equilibrium=0, input_value=0)
    assert_array_equal(local.output_coefficients, [0])
    assert_array_equal(local.input_coefficients, [[0, 2]])
    assert classify_stability(local).status == "asymptotically_stable"


def test_sparse_lags_and_ninth_input_use_canonical_codes():
    model = polynomial_model([[1003], [10100]], [0.125, 2], "NARMAX", 9)
    inputs = np.zeros(9)
    inputs[8] = 1
    root = find_equilibria(model, input_value=inputs).values[0]
    assert root == pytest.approx(2 / 0.875)
    local = linearize(model, equilibrium=root, input_value=inputs)
    assert_array_equal(local.output_coefficients, [0, 0, 0.125])
    assert local.input_coefficients.shape == (9, 100)
    assert local.input_coefficients[8, 99] == 2
    assert np.count_nonzero(local.input_coefficients) == 1
    assert local.spectral_radius == pytest.approx(0.5)


def test_nfir_has_equilibrium_but_no_output_dynamics():
    model = polynomial_model([[0, 0], [2001, 2001], [3002, 0]], [1, 2, -3], "NFIR", 2)
    assert_allclose(find_equilibria(model, input_value=[2, 1]).values, [6])
    local = linearize(model, equilibrium=6, input_value=[2, 1])
    assert local.state_matrix.shape == (0, 0)
    assert local.poles.size == 0
    assert classify_stability(local).status == "no_output_dynamics"
    assert_allclose(local.input_coefficients, [[8, 0], [0, -3]])


def test_no_equilibria_and_continuum_are_distinct():
    drift = polynomial_model([[1001], [0]], [1, 1e-12])
    assert find_equilibria(drift).values.size == 0
    with pytest.raises(ValueError, match="not an equilibrium"):
        linearize(drift, equilibrium=0)
    identity = polynomial_model([[1001]], [1])
    assert find_equilibria(identity).status == "continuum"
    assert (
        classify_stability(linearize(identity, equilibrium=5)).status == "inconclusive"
    )


@pytest.mark.parametrize("pole", [1.0, -1.0, 1 - 1e-10, 1 + 1e-10])
def test_unit_circle_is_inconclusive(pole):
    model = polynomial_model([[1001]], [pole])
    assert classify_stability(linearize(model, equilibrium=0)).status == "inconclusive"


def test_exterior_pole_overrides_unit_circle_pole():
    model = polynomial_model([[1001], [1002]], [3, -2])
    assert classify_stability(linearize(model, equilibrium=0)).status == "unstable"


def test_small_leading_coefficient_is_not_trimmed():
    model = polynomial_model([[1001, 1001]], [1e-12])
    assert_allclose(find_equilibria(model).values, [0, 1e12])


def test_bilinear_model_and_zero_coefficients():
    model = polynomial_model(
        [[1001, 0], [2001, 1001], [2001, 0], [1002, 0]], [0.2, 0.1, 0.5, 0], "NARMAX", 1
    )
    model.basis_function = Bilinear()
    root = find_equilibria(model, input_value=2).values[0]
    assert root == pytest.approx(1 / 0.6)
    local = linearize(model, equilibrium=root, input_value=2)
    assert_allclose(local.output_coefficients, [0.4, 0])
    assert_allclose(local.input_coefficients, [[0.5 + 0.1 * root]])


def test_row_and_factor_permutations_preserve_analysis():
    model = polynomial_model(
        [[1001, 0], [1001, 1001], [2001, 1001], [2002, 0]],
        [0.2, 0.1, 0.1, 0.5],
        "NARMAX",
        1,
    )
    roots = find_equilibria(model, input_value=1).values
    before = linearize(model, equilibrium=roots[0], input_value=1)
    permutation = [3, 1, 0, 2]
    model.final_model = model.final_model[permutation, ::-1]
    model.theta = model.theta[permutation]
    assert_allclose(find_equilibria(model, input_value=1).values, roots)
    after = linearize(model, equilibrium=roots[0], input_value=1)
    assert_allclose(after.output_coefficients, before.output_coefficients)
    assert_allclose(after.input_coefficients, before.input_coefficients)


@pytest.mark.parametrize(
    "backend", ["numpy", "array_api_strict", "torch", "torch_cuda"]
)
def test_fitted_model_backends_are_preserved(backend):
    xp = pytest.importorskip("torch" if backend == "torch_cuda" else backend)
    target = None
    if backend == "torch_cuda":
        if not xp.cuda.is_available():
            pytest.skip("CUDA not available")
        target = "cuda"
    y = np.zeros((100, 1))
    y[0] = 0.2
    for k in range(1, len(y)):
        y[k] = 2.8 * y[k - 1] * (1 - y[k - 1])
    # NumPy 1.x does not have the device keyword.
    options = {} if backend == "numpy" else {"device": target}
    values = xp.asarray(y, dtype=xp.float64, **options)
    with config_context(array_api_dispatch=True):
        model = FROLS(
            model_type="NAR",
            ylag=1,
            n_terms=2,
            order_selection=False,
            estimator=LeastSquares(),
            basis_function=Polynomial(degree=2, include_bias=False),
        ).fit(y=values)
        theta_before = (
            xp.asarray(model.theta, copy=True)
            if backend != "numpy"
            else model.theta.copy()
        )
        codes_before = model.final_model.copy()
        roots = find_equilibria(model).values
        local = linearize(model, equilibrium=roots[-1])
    assert_allclose(roots, [0, 1 - 1 / 2.8], atol=1e-10)
    assert_allclose(local.poles, [-0.8], atol=1e-10)
    assert isinstance(local.state_matrix, np.ndarray)
    xp_assert_equal(model.theta, theta_before)
    assert_array_equal(model.final_model, codes_before)
    assert device(model.theta) == device(values)


@pytest.mark.parametrize("tol", [0, -1, 1, np.inf, np.nan, True, [1e-8]])
def test_invalid_tolerances(tol):
    model = polynomial_model([[1001]], [0.5])
    with pytest.raises(ValueError, match="tol"):
        linearize(model, equilibrium=0, equilibrium_tol=tol)


def test_unsupported_basis_function():
    model = polynomial_model([[1001]], [0.5])
    model.basis_function = Fourier()
    with pytest.raises(NotImplementedError, match="Polynomial or Bilinear"):
        find_equilibria(model)


@pytest.mark.parametrize("codes", [[1001], [[1001.0]], [[1000]], [[-1001]]])
def test_invalid_regressor_codes(codes):
    model = polynomial_model([[1001]], [0.5])
    model.final_model = np.array(codes)
    with pytest.raises(ValueError, match=r"final_model|lag"):
        find_equilibria(model)


@pytest.mark.parametrize("theta", [None, [np.nan], np.ones((1, 2))])
def test_invalid_model_coefficients(theta):
    model = polynomial_model([[1001]], [0.5])
    model.theta = theta
    with pytest.raises(ValueError, match="theta"):
        find_equilibria(model)


@pytest.mark.parametrize("model_type", ["NAR", "NFIR"])
def test_regressors_incompatible_with_model_type(model_type):
    model = polynomial_model([[1001], [2001]], [0.5, 0.2], model_type, 1)
    with pytest.raises(ValueError, match=model_type):
        find_equilibria(model, input_value=1)


@pytest.mark.parametrize(
    ("n_inputs", "value"), [(0, 1), (1, [1, 2]), (1, 1j), (1, None)]
)
def test_invalid_operating_inputs(n_inputs, value):
    model = polynomial_model([[1001], [2001]], [0.5, 0.2], "NARMAX", n_inputs)
    with pytest.raises(ValueError, match="input"):
        find_equilibria(model, input_value=value)


@pytest.mark.parametrize("value", [1, [0], np.nan, 1j])
def test_linearize_requires_scalar_finite_equilibrium(value):
    model = polynomial_model([[1001]], [0.5])
    with pytest.raises(ValueError, match="equilibrium"):
        linearize(model, equilibrium=value)


def test_almost_real_complex_roots_are_not_equilibria():
    model = polynomial_model([[1001, 1001], [1001, 0], [0, 0]], [1, 1, 1e-20])
    assert find_equilibria(model).values.size == 0
    with pytest.raises(ValueError, match="not an equilibrium"):
        linearize(model, equilibrium=0)


def test_close_distinct_roots_are_not_merged():
    model = polynomial_model([[1001, 1001], [1001, 0], [0, 0]], [1, 1, -1e-20])
    roots = find_equilibria(model).values
    assert_allclose(roots, [-1e-10, 1e-10], rtol=1e-15, atol=0)
    assert (
        classify_stability(linearize(model, equilibrium=roots[0]), tol=1e-12).status
        == "asymptotically_stable"
    )
    assert (
        classify_stability(linearize(model, equilibrium=roots[1]), tol=1e-12).status
        == "unstable"
    )
    with pytest.raises(ValueError, match="Multiple equilibria"):
        linearize(model, equilibrium=0)


def test_overlapping_tolerances_require_a_branch_choice():
    # The two roots have multipliers 0.5 and 1.5.
    model = polynomial_model([[1001, 0], [1001, 1001]], [0.5, 2**24])
    distance = 2.0**-25
    estimate = 3 * distance / 8
    with pytest.raises(ValueError, match="Multiple equilibria"):
        linearize(model, equilibrium=estimate)
    local = linearize(model, equilibrium=estimate, equilibrium_tol=distance / 2)
    assert local.equilibrium == 0
    assert classify_stability(local).status == "asymptotically_stable"
    other = linearize(model, equilibrium=distance)
    assert classify_stability(other).status == "unstable"


def test_exact_local_root_with_another_root_outside_float64():
    model = polynomial_model([[1001, 0], [1001, 1001]], [0.5, np.nextafter(0.0, 1.0)])
    with pytest.raises(ValueError, match="outside the float64 range"):
        find_equilibria(model)
    local = linearize(model, equilibrium=0)
    assert_array_equal(local.poles, [0.5])
    assert classify_stability(local).status == "asymptotically_stable"


@pytest.mark.parametrize("power", [2, 3, 7, 12])
def test_multiple_roots_are_returned_once(power):
    from math import comb

    # f(y) = y + (y - 1)**power, with exactly representable coefficients.
    coefficients = [comb(power, i) * (-1) ** (power - i) for i in range(power + 1)]
    coefficients[1] += 1
    codes = [[1001] * i + [0] * (power - i) for i in range(power + 1)]
    model = polynomial_model(codes, coefficients)
    assert_allclose(find_equilibria(model).values, [1], rtol=0, atol=1e-15)
    assert classify_stability(linearize(model, equilibrium=1)).status == "inconclusive"


def test_repeated_roots_at_both_sides_of_subdivision():
    # f(y) = y + (y**2 - 1)**2.
    model = polynomial_model(
        [[1001, 1001, 1001, 1001], [1001, 1001, 0, 0], [1001, 0, 0, 0], [0, 0, 0, 0]],
        [1, -2, 1, 1],
    )
    assert_allclose(find_equilibria(model).values, [-1, 1], rtol=0, atol=1e-15)


def test_exact_fold_and_neighboring_inputs():
    # y = y/2 + y**2/8 + u/4: an exact double root y=2 at u=2.
    model = polynomial_model(
        [[1001, 0], [1001, 1001], [2001, 0]], [0.5, 0.125, 0.25], "NARMAX", 1
    )
    assert_allclose(find_equilibria(model, input_value=2).values, [2], atol=1e-15)
    assert (
        classify_stability(linearize(model, equilibrium=2, input_value=2)).status
        == "inconclusive"
    )
    assert (
        find_equilibria(model, input_value=np.nextafter(2.0, np.inf)).values.size == 0
    )
    below = np.nextafter(2.0, 0.0)
    roots = find_equilibria(model, input_value=below).values
    assert roots.size == 2
    assert_allclose(
        roots, [2 - np.sqrt(4 - 2 * below), 2 + np.sqrt(4 - 2 * below)], atol=1e-15
    )
    assert (
        classify_stability(
            linearize(model, equilibrium=roots[0], input_value=below), tol=1e-10
        ).status
        == "asymptotically_stable"
    )
    assert (
        classify_stability(
            linearize(model, equilibrium=roots[1], input_value=below), tol=1e-10
        ).status
        == "unstable"
    )


def test_cluster_cancellation_preserves_small_terms_and_row_order():
    for coefficients in ([1e16, 1, -1e16], [1e16, -1e16, 1]):
        model = polynomial_model([[0], [0], [0]], coefficients, "NFIR")
        assert_allclose(find_equilibria(model).values, [1])
    model = polynomial_model([[1001], [1002], [1001]], [1e16, 0.5, -1e16])
    local = linearize(model, equilibrium=0)
    assert_allclose(local.output_coefficients, [0, 0.5])
    assert classify_stability(local).status == "asymptotically_stable"


@pytest.mark.parametrize(
    "coefficients", [[4, -6, 4, -1], [-4, -6, -4, -1], [0, -2, 0, -1]]
)
def test_repeated_unit_poles_are_inconclusive_by_linear_disk_test(coefficients):
    # These linear maps have unbounded Jordan growth. The general nonlinear
    # disk criterion intentionally makes no conclusion for unit-circle poles.
    model = polynomial_model([[1001], [1002], [1003], [1004]], coefficients)
    assert classify_stability(linearize(model, equilibrium=0)).status == "inconclusive"


@pytest.mark.parametrize(
    ("pole", "status"), [(0.5, "asymptotically_stable"), (1.25, "unstable")]
)
def test_repeated_poles_away_from_unit_circle(pole, status):
    coefficients = [4 * pole, -6 * pole**2, 4 * pole**3, -(pole**4)]
    model = polynomial_model([[1001], [1002], [1003], [1004]], coefficients)
    assert classify_stability(linearize(model, equilibrium=0)).status == status


@pytest.mark.parametrize("sign", [-1, 1])
def test_unit_multiplier_does_not_decide_nonlinear_stability(sign):
    # y - y**3 is locally attracting; y + y**3 is repelling. Both have pole 1.
    model = polynomial_model([[1001, 0, 0], [1001, 1001, 1001]], [1, sign])
    assert classify_stability(linearize(model, equilibrium=0)).status == "inconclusive"


def test_linearization_uses_refined_root_not_residual_only():
    model = polynomial_model([[1001, 0], [1001, 1001]], [2.8, -2.8])
    expected = find_equilibria(model).values[1]
    local = linearize(model, equilibrium=expected + 1e-8)
    assert_allclose(local.equilibrium, expected, atol=1e-15)
    assert_allclose(local.output_coefficients, [-0.8], atol=1e-14)


@pytest.mark.parametrize("direction", [-1, 1])
def test_dissertation_hysteresis_model_with_two_fixed_points(direction):
    # Figure 5.3: y = 0.3*x*y**2 + 0.1*y - 0.5*phi, at x=1, phi=+/-1.
    model = polynomial_model(
        [[1001, 1001, 2001], [1001, 0, 0], [3001, 0, 0]],
        [0.3, 0.1, -0.5],
        "NARMAX",
        2,
    )
    discriminant = 0.81 + 0.6 * direction
    roots = find_equilibria(model, input_value=[1, direction]).values
    assert_allclose(
        roots,
        [(0.9 - np.sqrt(discriminant)) / 0.6, (0.9 + np.sqrt(discriminant)) / 0.6],
    )
    for root, pole, status in zip(
        roots,
        [1 - np.sqrt(discriminant), 1 + np.sqrt(discriminant)],
        ["asymptotically_stable", "unstable"],
        strict=True,
    ):
        local = linearize(model, equilibrium=root, input_value=[1, direction])
        assert_allclose(local.poles, [pole])
        assert classify_stability(local).status == status


def test_input_dependent_continuum_has_no_isolated_points():
    model = polynomial_model([[1001, 0], [1001, 2001]], [1, 1], "NARMAX", 1)
    assert find_equilibria(model, input_value=0).status == "continuum"
    assert (
        classify_stability(linearize(model, equilibrium=3, input_value=0)).status
        == "inconclusive"
    )
    assert_allclose(find_equilibria(model, input_value=-0.5).values, [0])


def test_unrepresentable_roots_raise_instead_of_being_merged():
    # Equilibria 1 +/- 2**-55 cannot be represented as distinct float64 values.
    model = polynomial_model(
        [[1001, 1001], [1001, 0], [0, 0], [0, 0]], [1, -1, 1, -(2.0**-110)]
    )
    with pytest.raises(ValueError, match="represented separately"):
        find_equilibria(model)


@pytest.mark.parametrize(
    ("x", "direction", "expected"), [(1, 1, 15), (1, -1, 5), (-1, 1, 10), (-1, -1, 0)]
)
def test_martins_aguirre_hysteresis_example(x, direction, expected):
    # Martins and Aguirre (2016), Example 3.2 / Eq. (18).
    model = polynomial_model(
        [[1001, 0, 0], [3001, 0, 0], [2001, 2001, 2001], [0, 0, 0]],
        [0.9, 0.5, 0.25, 0.75],
        "NARMAX",
        2,
    )
    roots = find_equilibria(model, input_value=[x, direction]).values
    assert_allclose(roots, [expected], atol=1e-14)
    local = linearize(model, equilibrium=roots[0], input_value=[x, direction])
    assert_allclose(local.poles, [0.9])
    assert_allclose(local.input_coefficients, [[0.75 * x * x], [0.5]])
    assert classify_stability(local).status == "asymptotically_stable"


def test_zero_quadratic_coefficient_reduces_degree():
    model = polynomial_model(
        [[1001, 1001, 2001], [1001, 0, 0], [3001, 0, 0]],
        [0.3, 0.1, -0.5],
        "NARMAX",
        2,
    )
    roots = find_equilibria(model, input_value=[0, 1]).values
    assert_allclose(roots, [-5 / 9])
    assert_allclose(
        linearize(model, equilibrium=roots[0], input_value=[0, 1]).poles, [0.1]
    )


@pytest.mark.parametrize(
    ("radius", "status"),
    [(0.5, "asymptotically_stable"), (1, "inconclusive"), (2, "unstable")],
)
def test_complex_conjugate_poles_across_unit_circle(radius, status):
    model = polynomial_model([[1002]], [-(radius**2)])
    local = linearize(model, equilibrium=0)
    assert_allclose(np.abs(local.poles), [radius, radius])
    assert classify_stability(local).status == status


def test_finite_root_despite_large_intermediate_input_products():
    model = polynomial_model([[2001, 3001]], [1e200], "NFIR", 2)
    roots = find_equilibria(model, input_value=[1e200, 1e-200]).values
    assert_allclose(roots, [1e200])
    with pytest.raises(ValueError, match="overflows"):
        linearize(model, equilibrium=roots[0], input_value=[1e200, 1e-200])


@pytest.mark.parametrize(
    ("coefficient", "input_value", "message"),
    [(1e308, 1e308, "outside"), (1e-300, 1e-300, "underflows")],
)
def test_unrepresentable_equilibrium_magnitudes(coefficient, input_value, message):
    model = polynomial_model([[2001]], [coefficient], "NFIR", 1)
    with pytest.raises(ValueError, match=message):
        find_equilibria(model, input_value=input_value)


def test_nonzero_root_underflow_alongside_exact_zero():
    smallest = np.nextafter(0.0, 1.0)
    model = polynomial_model([[1001, 1001], [1001, 0], [1001, 0]], [2, 1, -smallest])
    with pytest.raises(ValueError, match="underflows"):
        find_equilibria(model)


def test_nonzero_derivative_underflow_is_explicit():
    model = polynomial_model([[1001, 2001]], [1e-300], "NARMAX", 1)
    with pytest.raises(ValueError, match="underflows"):
        linearize(model, equilibrium=0, input_value=1e-300)


def test_derivative_accuracy_refinement_limit():
    # At u = 0, y² = 1 + 2**-220 and dF/du = 2**200 * (y - 1).
    model = polynomial_model(
        [[1001, 1001], [1001, 0], [0, 0], [0, 0], [2001, 1001], [2001, 0]],
        [1, 1, -1, -(2.0**-220), 2.0**200, -(2.0**200)],
        "NARMAX",
        1,
    )
    with pytest.raises(RuntimeError, match="root-refinement limit"):
        linearize(model, equilibrium=1, input_value=0)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [2.0**-56, 2.0**-250])
def test_derivative_straddling_float64_underflow_at_irrational_root(sign, offset):
    # r² = 1/4 + offset, so r > 1/2 even though r rounds to 0.5.
    smallest = np.nextafter(0.0, 1.0)
    codes = [[1001, 1001], [1001, 0], [0, 0], [3001, 0], [2001, 1001], [2001, 0]]
    base = [1, 1, -0.25, -offset]
    model = polynomial_model(codes, [*base, sign * smallest, 0], "NARMAX", 2)
    local = linearize(model, equilibrium=0.5, input_value=[0, 1])
    assert_array_equal(local.input_coefficients[0], [sign * smallest])

    # The complementary derivative has magnitude (1-r)*smallest < smallest/2.
    model = polynomial_model(
        codes, [*base, -sign * smallest, sign * smallest], "NARMAX", 2
    )
    with pytest.raises(ValueError, match="underflows"):
        linearize(model, equilibrium=0.5, input_value=[0, 1])


@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_underflow_tie_at_only_some_equilibria(sign):
    # At u=0, F-y=(y²-2)(y-1). At sqrt(2), dF/du=s*(y²-2 + sign/2).
    s = np.nextafter(0.0, 1.0)
    model = polynomial_model(
        [
            [1001] * 3,
            [1001, 1001, 0],
            [1001, 0, 0],
            [0] * 3,
            [2001, 1001, 1001],
            [2001, 0, 0],
            [3001, 2001, 0],
        ],
        [1, -1, -1, 2, s, -2 * s, sign * s],
        "NARMAX",
        2,
    )
    with pytest.raises(ValueError, match="underflows"):
        linearize(model, equilibrium=np.sqrt(2), input_value=[0, 0.5])


@pytest.mark.parametrize("scale", [1.0, np.nextafter(0.0, 1.0)])
def test_derivative_vanishes_at_only_some_equilibria(scale):
    # F-y = (y²-2)(y-1) at u=0, with input derivative scale*(y²-2).
    model = polynomial_model(
        [
            [1001] * 3,
            [1001, 1001, 0],
            [1001, 0, 0],
            [0] * 3,
            [2001, 1001, 1001],
            [2001, 0, 0],
        ],
        [1, -1, -1, 2, scale, -2 * scale],
        "NARMAX",
        1,
    )
    for root in [-np.sqrt(2), np.sqrt(2)]:
        local = linearize(model, equilibrium=root, input_value=0)
        assert_array_equal(local.input_coefficients, [[0]])
        assert classify_stability(local).status == "unstable"
    local = linearize(model, equilibrium=1, input_value=0)
    assert_array_equal(local.input_coefficients, [[-scale]])


def test_subnormal_equilibrium_is_retained():
    smallest = np.nextafter(0.0, 1.0)
    model = polynomial_model([[0]], [smallest], "NFIR")
    assert_allclose(find_equilibria(model).values, [smallest], rtol=0, atol=0)


def test_stability_preserves_equilibrium_beyond_float64_precision():
    from fractions import Fraction

    # F-y = 2**54 * (y-(1+2**-54)) * (y-(1+23*2**-57)).
    # Stored terms are exact float64; summing them in float64 loses the model.
    model = polynomial_model(
        [[1001, 1001], [1001, 0], [1001, 0], [0, 0], [0, 0], [0, 0]],
        [2**54, -(2**55), -23 / 8, 2**54, 31 / 8, 23 * 2**-57],
    )
    points = find_equilibria(model)
    true_roots = [1 + Fraction(1, 2**54), 1 + Fraction(23, 2**57)]
    assert_allclose(points.values, [1, np.nextafter(1.0, np.inf)], rtol=0, atol=0)
    assert_array_equal(points.multiplicities, [1, 1])
    for value, interval, root, pole, status in zip(
        points.values,
        points.intervals,
        true_roots,
        [-7 / 8, 23 / 8],
        ["asymptotically_stable", "unstable"],
        strict=True,
    ):
        assert interval[0] <= root <= interval[1]
        local = linearize(model, equilibrium=value)
        assert_allclose(local.output_coefficients, [pole], rtol=1e-13)
        assert classify_stability(local).status == status


def test_public_equation_and_solution_kinds():
    from fractions import Fraction

    constant = polynomial_model([[0]], [2], "NFIR")
    assert equilibrium_polynomial(constant) == (Fraction(2), Fraction(-1))
    assert find_equilibria(constant).status == "finite"
    identity = polynomial_model([[1001]], [1])
    assert equilibrium_polynomial(identity) == ()
    points = find_equilibria(identity)
    assert points.status == "continuum"
    assert points.values.size == points.multiplicities.size == 0
    assert points.intervals == ()
    drift = polynomial_model([[1001], [0]], [1, 2])
    assert find_equilibria(drift).status == "empty"


def test_distinct_multiplicities_are_preserved():
    # F-y = (y+2)**3 * (y-1)**2 = y**5+4*y**4+y**3-10*y**2-4*y+8.
    model = polynomial_model(
        [[1001] * i + [0] * (5 - i) for i in range(6)], [8, -3, -10, 1, 4, 1]
    )
    points = find_equilibria(model)
    assert_allclose(points.values, [-2, 1])
    assert_array_equal(points.multiplicities, [3, 2])


def test_duffing_equilibria_and_multipliers_from_aguirre_billings():
    # Eq. (29), report 506; printed coefficients are rounded.
    model = polynomial_model(
        [
            [1001, 0, 0],
            [1002, 0, 0],
            [1001] * 3,
            [2001, 0, 0],
            [2002, 0, 0],
            [1002] * 3,
        ],
        [2.0122, -0.96973, -0.042851, 0.044832, -0.0020161, 0.00031973],
        "NARMAX",
        1,
    )
    points = find_equilibria(model, input_value=0)
    assert_allclose(
        points.values, [-0.9992794468387406, 0, 0.9992794468387406], atol=1e-12
    )
    for root in points.values:
        local = linearize(model, equilibrium=root, input_value=0)
        if abs(root) < 1e-12:
            assert_allclose(np.sort(local.poles), [0.79992723, 1.21227277], atol=5e-9)
            assert classify_stability(local).status == "unstable"
        else:
            assert_allclose(
                np.sort_complex(local.poles),
                [0.94191610 - 0.28559807j, 0.94191610 + 0.28559807j],
                atol=5e-9,
            )
            assert classify_stability(local).status == "asymptotically_stable"


def test_hysteresis_rest_continuum_and_directional_limits():
    # y_next = y + c*v - d*v*phi*y. phi is supplied as its own input channel.
    model = polynomial_model(
        [[1001, 0, 0], [2001, 0, 0], [1001, 2001, 3001]],
        [1, 0.5, -0.25],
        "NARMAX",
        2,
    )
    assert find_equilibria(model, input_value=[0, 0]).status == "continuum"
    rest = linearize(model, equilibrium=7, input_value=[0, 0])
    assert classify_stability(rest).status == "inconclusive"
    for velocity in [-1, -1e-4, 1e-4, 1]:
        inputs = [velocity, np.sign(velocity)]
        points = find_equilibria(model, input_value=inputs)
        assert_allclose(points.values, [2 * np.sign(velocity)])
        local = linearize(model, equilibrium=points.values[0], input_value=inputs)
        assert_allclose(local.poles, [1 - 0.25 * abs(velocity)])
        assert classify_stability(local).status == "asymptotically_stable"


def test_thesis_hysteresis_model_and_singular_denominator():
    # Martins thesis Eq. (4.2): voltage, velocity and sign of displacement change.
    model = polynomial_model(
        [[1001, 0, 0], [3001, 4001, 1001], [4001, 0, 0], [3001, 2001, 0]],
        [0.8536, -0.4407, 0.0388, 0.6143],
        "NARMAX",
        3,
    )
    inputs = [1.5, 0.2, -1]
    expected = (0.0388 * inputs[2] + 0.6143 * inputs[1] * inputs[0]) / (
        1 - 0.8536 + 0.4407 * inputs[2] * inputs[1]
    )
    assert_allclose(find_equilibria(model, input_value=inputs).values, [expected])
    local = linearize(model, equilibrium=expected, input_value=inputs)
    assert_allclose(local.poles, [0.8536 - 0.4407 * inputs[2] * inputs[1]])
    # Binary-exact coefficients exercise the same structure at a singular input.
    model.theta = np.array([0.5, -0.5, 0.25, 0.5]).reshape(-1, 1)
    assert find_equilibria(model, input_value=[0.5, 1, -1]).status == "continuum"
    assert find_equilibria(model, input_value=[1, 1, -1]).status == "empty"


@pytest.mark.parametrize("tol", [0, -1, 1, np.inf, np.nan, True, [1e-8]])
def test_invalid_classification_tolerance(tol):
    local = linearize(polynomial_model([[1001]], [0.5]), equilibrium=0)
    with pytest.raises(ValueError, match="tol"):
        classify_stability(local, tol=tol)


@pytest.mark.parametrize("limit", [-1, 0.5, True])
def test_invalid_refinement_limit(limit):
    local = linearize(polynomial_model([[1001]], [0.5]), equilibrium=0)
    with pytest.raises(ValueError, match="max_refinements"):
        classify_stability(local, max_refinements=limit)


def test_classification_uses_exact_data_not_mutated_diagnostics():
    local = linearize(polynomial_model([[1001]], [0.5]), equilibrium=0)
    local.state_matrix[:] = 10
    local.output_coefficients[:] = 10
    local.poles[:] = 10
    assert (
        classify_stability(local, max_refinements=0).status == "asymptotically_stable"
    )
    with pytest.raises(TypeError, match="Linearization"):
        classify_stability(np.array([[0.5]]))


def test_refinement_limit_returns_reason_instead_of_guessing():
    from dataclasses import replace
    from fractions import Fraction

    model = polynomial_model([[1001, 1001], [1001, 0], [0, 0]], [-0.25, 1, 0.5])
    local = linearize(model, equilibrium=np.sqrt(2))
    # A wider but valid enclosure tests the bounded certification path.
    broad = replace(local, _interval=(Fraction(0), Fraction(2)))
    result = classify_stability(broad, max_refinements=0)
    assert result.status == "inconclusive"
    assert "limit" in result.reason
    assert classify_stability(broad).status == "asymptotically_stable"


def test_linear_equilibrium_preserves_exact_root_and_zero_derivative():
    from fractions import Fraction

    # At u = 0, F - y = 1 - 6y and dF/du = 6y - 1.
    model = polynomial_model(
        [[0, 0], [1001, 0], [2001, 1001], [2001, 0]], [1, -5, 6, -1], "NARMAX", 1
    )
    points = find_equilibria(model, input_value=0)
    assert points.intervals == ((Fraction(1, 6), Fraction(1, 6)),)
    assert_array_equal(points.values, [1 / 6])
    assert_array_equal(points.multiplicities, [1])
    local = linearize(model, equilibrium=points.values[0], input_value=0)
    assert local.equilibrium == 1 / 6
    assert_array_equal(local.output_coefficients, [-5])
    assert_array_equal(local.input_coefficients, [[0]])


def test_linearization_preserves_the_correctly_rounded_root_value():
    # The midpoint of the isolating interval rounds one float above sqrt(13).
    model = polynomial_model([[1001, 1001], [1001, 0], [0, 0]], [1, 1, -13])
    root = find_equilibria(model).values[-1]
    local = linearize(model, equilibrium=root)
    assert local.equilibrium == np.sqrt(13)
    assert_allclose(local.output_coefficients, [1 + 2 * np.sqrt(13)])


@pytest.mark.parametrize("sign", [-1, 1])
def test_equilibrium_at_float64_range_boundary(sign):
    value = sign * np.finfo(float).max
    model = polynomial_model([[0]], [value], "NFIR")
    points = find_equilibria(model)
    assert_allclose(points.values, [value], rtol=0, atol=0)
    assert_array_equal(points.multiplicities, [1])
    local = linearize(model, equilibrium=value)
    assert_allclose(local.equilibrium, value, rtol=0, atol=0)
    assert classify_stability(local).status == "no_output_dynamics"


@pytest.mark.parametrize("sign", [-1, 1])
def test_equilibrium_just_outside_float64_range_is_rejected(sign):
    # The exact root exceeds the range even though float addition rounds it back.
    model = polynomial_model([[0], [0]], [sign * np.finfo(float).max, sign], "NFIR")
    with pytest.raises(ValueError, match="outside the float64 range"):
        find_equilibria(model)


def test_equilibria_at_both_float64_endpoints_are_preserved():
    model = polynomial_model(
        [[1001, 1001], [1001, 0], [2001, 2001]], [1, 1, -1], "NARMAX", 1
    )
    limit = np.finfo(float).max
    points = find_equilibria(model, input_value=limit)
    assert_allclose(points.values, [-limit, limit], rtol=0, atol=0)
    assert_array_equal(points.multiplicities, [1, 1])


def test_interval_classification_with_sixteen_output_lags():
    # The positive root is sqrt(2); its derivative modifies the first lag only.
    lags = 16
    model = polynomial_model(
        [[1000 + lag, 0] for lag in range(1, lags + 1)] + [[1001, 1001], [0, 0]],
        [1 / lags] * lags + [-0.125, 0.25],
    )
    local = linearize(model, equilibrium=np.sqrt(2))
    assert_allclose(local.output_coefficients[0], 1 / lags - np.sqrt(2) / 4)
    assert_allclose(local.output_coefficients[1:], 1 / lags)
    assert np.max(np.abs(local.poles)) < 0.97
    assert classify_stability(local).status == "asymptotically_stable"


def test_stable_linear_model_with_twenty_four_output_lags():
    lags = 24
    model = polynomial_model(
        [[1000 + lag] for lag in range(1, lags + 1)], [0.5 / lags] * lags
    )
    local = linearize(model, equilibrium=0)
    assert (
        classify_stability(local, max_refinements=0).status == "asymptotically_stable"
    )
