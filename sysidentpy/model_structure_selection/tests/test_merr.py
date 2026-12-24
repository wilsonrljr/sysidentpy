import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal

from sysidentpy.basis_function import Polynomial
from sysidentpy.model_analysis import find_equilibria
from sysidentpy.model_structure_selection import FROLS, MERR
from sysidentpy.multiobjective_parameter_estimation import AILS
from sysidentpy.parameter_estimation.estimators import LeastSquares
from sysidentpy.tests.test_narmax_base import create_test_data
from sysidentpy.utils.information_matrix import build_lagged_matrix


def _data():
    x, y, _ = create_test_data()
    return x[:500], y[:500]


def _static_data(n=500):
    u_static = np.linspace(0.1, 1.0, n).reshape(-1, 1)
    y_static = 0.5 * u_static + 0.2
    return u_static, y_static


def _model(**kwargs):
    params = {
        "weights": (0.5, 0.5),
        "ylag": 2,
        "xlag": 2,
        "order_selection": False,
        "n_terms": 4,
        "estimator": LeastSquares(),
        "basis_function": Polynomial(degree=2),
    }
    params.update(kwargs)
    return MERR(**params)


@pytest.mark.parametrize("weights", [(-0.1, 1.1), (0.5, 0.6), (1.0,), (0.3, 0.3, 0.4)])
def test_weights_must_be_two_nonnegative_values_summing_to_one(weights):
    with pytest.raises(ValueError, match="weights"):
        _model(weights=weights)


@pytest.mark.parametrize("name", ["X", "y", "X_static", "y_static"])
def test_fit_requires_single_column_signals(name):
    x, y = _data()
    u_static, y_static = _static_data()
    data = {"X": x, "y": y, "X_static": u_static, "y_static": y_static}
    if name in ("X_static", "y_static"):
        data[name] = data[name].reshape(-1, 2)
    else:
        data[name] = np.column_stack((data[name], data[name]))
    with pytest.raises(ValueError, match=f"{name} must have one column"):
        _model().fit(**data)


def test_vector_signals_match_column_signals():
    x, y = _data()
    u, v = _static_data()
    columns = _model().fit(X=x, y=y, X_static=u, y_static=v)
    vectors = _model().fit(
        X=x.ravel(), y=y.ravel(), X_static=u.ravel(), y_static=v.ravel()
    )
    assert_array_equal(vectors.final_model, columns.final_model)
    assert_allclose(vectors.err, columns.err)
    assert_allclose(vectors.theta, columns.theta)


def test_static_rows_must_match_dynamic_samples():
    x, y = _data()
    u_static, y_static = _static_data(n=498)
    with pytest.raises(ValueError, match="same number of samples"):
        _model().fit(X=x, y=y, X_static=u_static, y_static=y_static)


def test_fit_requires_samples_after_lagging():
    x, y = _static_data(n=2)
    with pytest.raises(ValueError, match="max_lag"):
        _model().fit(X=x, y=y, X_static=x, y_static=y)


@pytest.mark.parametrize("value", [np.nan, np.inf, 1j])
def test_invalid_static_output_is_rejected(value):
    x, y = _data()
    u, v = _static_data()
    with pytest.raises(ValueError, match="y_static"):
        _model().fit(X=x, y=y, X_static=u, y_static=v + value)


def test_static_constraint_and_equilibrium_of_linear_merr():
    x = np.random.default_rng(42).normal(size=(100, 1))
    y = np.zeros_like(x)
    for k in range(1, len(y)):
        y[k] = 0.5 * y[k - 1] + 0.25 * x[k - 1]

    u = np.linspace(-2, 2, len(x)).reshape(-1, 1)
    model = _model(ylag=1, xlag=1, n_terms=2, basis_function=Polynomial(degree=1))
    model.fit(X=x, y=y, X_static=u, y_static=0.5 * u)

    ails = AILS(final_model=model.final_model)
    qr, _, _ = ails.build_static_function_information([2.0], [0.0])
    assert_allclose(qr @ model.theta, [[0.5]])
    assert_allclose(find_equilibria(model, input_value=2.0).values, [1.0])


def _frols_and_merr(weights, **kwargs):
    x, y = _data()
    u_static, y_static = _static_data()
    common = {
        "ylag": 2,
        "xlag": 2,
        "estimator": LeastSquares(),
        "basis_function": Polynomial(degree=2),
    }
    common.update(kwargs)
    frols = FROLS(**common).fit(X=x, y=y)
    merr = MERR(weights=weights, **common).fit(
        X=x, y=y, X_static=u_static, y_static=y_static
    )
    return frols, merr


@pytest.mark.parametrize("degree", [2, 3])
def test_dynamic_weight_one_matches_frols(degree):
    frols, merr = _frols_and_merr(
        (1.0, 0.0),
        order_selection=False,
        n_terms=6,
        basis_function=Polynomial(degree=degree),
    )
    assert_array_equal(merr.final_model, frols.final_model)
    assert_almost_equal(merr.err, frols.err, decimal=10)
    assert_almost_equal(merr.theta, frols.theta, decimal=10)


def test_dynamic_weight_one_gives_same_information_criterion_as_frols():
    frols, merr = _frols_and_merr((1.0, 0.0), order_selection=True, n_info_values=8)
    assert_almost_equal(merr.info_values, frols.info_values, decimal=10)
    assert_array_equal(merr.final_model, frols.final_model)
    assert_almost_equal(merr.theta, frols.theta, decimal=10)


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("weights", [(0.35, 0.65), (0.7, 0.3), (0.1, 0.9)])
def test_selection_matches_frols_on_combined_signals(weights, degree):
    x, y = _data()
    u_static, _ = _static_data()
    y_static = 0.5 * u_static**3 + 0.2
    model = _model(weights=weights, basis_function=Polynomial(degree=degree))
    model.fit(X=x, y=y, X_static=u_static, y_static=y_static)

    wd, ws = weights
    frols = FROLS(
        order_selection=False,
        n_terms=4,
        estimator=LeastSquares(),
        basis_function=Polynomial(degree=degree),
    ).fit(X=wd * x + ws * u_static, y=wd * y + ws * y_static)
    assert_array_equal(model.final_model, frols.final_model)
    assert_array_equal(model.err, frols.err)
    assert np.all(np.isfinite(model.theta))


@pytest.mark.parametrize("order_selection", [False, True])
def test_error_tolerance_keeps_the_regressor_that_reaches_threshold(order_selection):
    x, y = _data()
    u_static, y_static = _static_data()
    common = {
        "weights": (0.7, 0.3),
        "order_selection": order_selection,
        "n_info_values": 3,
        "n_terms": 10,
    }
    data = {"X": x, "y": y, "X_static": u_static, "y_static": y_static}
    full = _model(**common).fit(**data)
    threshold = full.err[0] + full.err[1] / 2
    model = _model(**common, err_tol=threshold).fit(**data)
    assert model.n_terms == 2
    assert_array_equal(model.final_model, full.final_model[:2])
    if order_selection:
        assert_allclose(model.info_values, full.info_values[:2])


@pytest.mark.parametrize("include_initial_samples", [False, True])
def test_theta_is_least_squares_on_dynamic_data_of_selected_terms(
    include_initial_samples,
):
    x, y = _data()
    u_static, y_static = _static_data()
    model = _model(weights=(0.35, 0.65), order_selection=False, n_terms=4)
    model.fit(
        X=x,
        y=y,
        X_static=u_static,
        y_static=y_static,
        include_initial_samples=include_initial_samples,
    )

    start = 0 if include_initial_samples else model.max_lag
    lagged = build_lagged_matrix(x, y, 2, 2, "NARMAX")
    psi = Polynomial(degree=2).fit(lagged, start, 2, 2, "NARMAX")
    assert_array_equal(model.regressor_code[model.pivv], model.final_model)
    theta_ref = np.linalg.lstsq(psi[:, model.pivv], y[start:], rcond=None)[0]
    assert_almost_equal(model.theta, theta_ref, decimal=8)


@pytest.mark.parametrize("include_initial_samples", [False, True])
def test_extended_least_squares_matches_dynamic_residuals(
    include_initial_samples,
):
    x, y = _data()
    # Skip the two zero initial outputs so including the first rows affects the fit.
    x, y = x[2:], y[2:]
    u_static, y_static = _static_data(n=len(y))
    ls = _model(weights=(0.7, 0.3), order_selection=False, n_terms=4).fit(
        X=x,
        y=y,
        X_static=u_static,
        y_static=y_static,
        include_initial_samples=include_initial_samples,
    )
    els = _model(
        weights=(0.7, 0.3),
        order_selection=False,
        n_terms=4,
        elag=[1, 3],
        estimator=LeastSquares(unbiased=True, uiter=10),
    ).fit(
        X=x,
        y=y,
        X_static=u_static,
        y_static=y_static,
        include_initial_samples=include_initial_samples,
    )
    assert_array_equal(ls.final_model, els.final_model)
    assert not np.allclose(ls.theta, els.theta)
    start = 0 if include_initial_samples else els.max_lag
    lagged = build_lagged_matrix(x, y, 2, 2, "NARMAX")
    psi = Polynomial(degree=2).fit(lagged, start)[:, els.pivv]
    target = y[start:]
    residual = target - psi @ ls.theta
    for _ in range(10):
        e1 = np.r_[0.0, residual[:-1, 0]]
        e3 = np.r_[0.0, 0.0, 0.0, residual[:-3, 0]]
        extended = np.column_stack((psi, e1, e3, e1**2, e1 * e3, e3**2))
        params = np.linalg.lstsq(extended, target, rcond=None)[0]
        residual = target - extended @ params
    assert_allclose(els.theta, params[: els.n_terms], rtol=1e-9, atol=1e-11)


def test_fit_releases_mixed_data_and_keeps_information_criteria():
    x, y = _data()
    u, v = _static_data()
    model = _model(order_selection=True, n_terms=None, n_info_values=5)
    model.fit(X=x, y=y, X_static=u, y_static=v)

    assert model._mixed_data is None
    assert model.info_values.shape == (5,)
    assert np.all(np.isfinite(model.info_values))


def test_failed_fit_releases_mixed_data():
    x, y = _data()
    u, v = _static_data()
    model = _model(order_selection=False, n_terms=None)
    with pytest.raises(ValueError, match="n_terms"):
        model.fit(X=x, y=y, X_static=u, y_static=v)

    assert model._mixed_data is None


def test_predict_one_step_and_free_run_return_finite_values():
    x, y = _data()
    u_static, y_static = _static_data()
    model = _model(weights=(0.7, 0.3), order_selection=False, n_terms=4).fit(
        X=x, y=y, X_static=u_static, y_static=y_static
    )
    yhat = model.predict(X=x, y=y, steps_ahead=1)
    assert yhat.shape == y.shape
    assert np.all(np.isfinite(yhat[model.max_lag :]))
    free_run = model.predict(X=x, y=y[: model.max_lag])
    assert free_run.shape == y.shape
    assert np.all(np.isfinite(free_run))


def test_array_api_dispatch_is_rejected_with_clear_error():
    from sysidentpy import config_context

    xp = pytest.importorskip("array_api_strict")
    x, y = _data()
    u_static, y_static = _static_data()
    model = _model(weights=(0.7, 0.3), order_selection=False, n_terms=4)
    with config_context(array_api_dispatch=True):
        with pytest.raises(NotImplementedError, match=r"MERR.*requires NumPy"):
            model.fit(
                X=xp.asarray(x),
                y=xp.asarray(y),
                X_static=xp.asarray(u_static),
                y_static=xp.asarray(y_static),
            )


def test_fit_requires_output_data():
    u_static, y_static = _static_data()
    with pytest.raises(ValueError, match="y is required"):
        _model().fit(X=_data()[0], y=None, X_static=u_static, y_static=y_static)


def test_only_polynomial_basis_function_is_supported():
    from sysidentpy.basis_function import Fourier

    x, y = _data()
    u_static, y_static = _static_data()
    with pytest.raises(ValueError, match="only the Polynomial"):
        _model(basis_function=Fourier()).fit(
            X=x, y=y, X_static=u_static, y_static=y_static
        )


def test_initial_samples_do_not_change_selection_or_information_criterion():
    x, y = _data()
    u_static, y_static = _static_data()
    data = {"X": x, "y": y, "X_static": u_static, "y_static": y_static}
    options = {"order_selection": True, "n_terms": None, "n_info_values": 8}
    trimmed = _model(**options).fit(**data)
    full = _model(**options).fit(**data, include_initial_samples=True)
    assert_array_equal(full.final_model, trimmed.final_model)
    assert_array_equal(full.err, trimmed.err)
    assert_array_equal(full.info_values, trimmed.info_values)
