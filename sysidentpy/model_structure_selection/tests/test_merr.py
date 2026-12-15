import numpy as np
import pytest
from numpy.testing import assert_almost_equal, assert_array_equal

from sysidentpy.basis_function import Polynomial
from sysidentpy.model_structure_selection import FROLS, MERR
from sysidentpy.parameter_estimation.estimators import LeastSquares
from sysidentpy.tests.test_narmax_base import create_test_data


def _data():
    x, y, _ = create_test_data()
    return x[:500], y[:500]


def _static_data(n=500):
    u_static = np.linspace(0.1, 1.0, n).reshape(-1, 1)
    y_static = (0.5 * u_static + 0.2).reshape(-1, 1)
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


@pytest.mark.parametrize("missing", ["X", "y", "X_static", "y_static"])
def test_fit_requires_all_data(missing):
    x, y = _data()
    u_static, y_static = _static_data()
    data = {"X": x, "y": y, "X_static": u_static, "y_static": y_static}
    del data[missing]
    with pytest.raises(TypeError, match=missing):
        _model().fit(**data)


def test_static_input_and_output_must_have_same_length():
    x, y = _data()
    u_static, y_static = _static_data()
    with pytest.raises(ValueError, match="same number of samples"):
        _model().fit(X=x, y=y, X_static=u_static, y_static=y_static[:-1])


def test_model_type_is_narmax():
    assert _model().model_type == "NARMAX"


def test_degree_three_selection_matches_frols_for_dynamic_weight_one():
    x, y = _data()
    u_static, y_static = _static_data()
    data = {"X": x, "y": y, "X_static": u_static, "y_static": y_static}
    common = {"basis_function": Polynomial(degree=3), "n_terms": 5}
    frols = FROLS(
        ylag=2, xlag=2, order_selection=False, estimator=LeastSquares(), **common
    ).fit(X=x, y=y)
    merr = _model(weights=(1.0, 0.0), **common).fit(**data)
    assert_array_equal(merr.final_model, frols.final_model)
    assert_almost_equal(merr.theta, frols.theta, decimal=10)
    mixed = _model(weights=(0.5, 0.5), **common).fit(**data)
    assert np.all(np.isfinite(mixed.theta))
    assert mixed.err[:5].sum() <= 1.0


def test_multiple_inputs_are_rejected():
    x, y = _data()
    x2 = np.hstack([x, x])
    u_static, y_static = _static_data()
    u_static2 = np.hstack([u_static, u_static])
    with pytest.raises(ValueError, match="single input"):
        _model().fit(X=x2, y=y, X_static=u_static2, y_static=y_static)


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


def test_dynamic_weight_one_gives_same_structure_and_err_as_frols():
    frols, merr = _frols_and_merr((1.0, 0.0), order_selection=False, n_terms=6)
    assert_array_equal(merr.final_model, frols.final_model)
    assert_almost_equal(merr.err, frols.err, decimal=10)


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


@pytest.mark.parametrize("n_static", [20, 498])
def test_static_rows_must_match_dynamic_samples(n_static):
    x, y = _data()
    u_static, y_static = _static_data(n=n_static)
    with pytest.raises(ValueError, match="same number of samples"):
        _model().fit(X=x, y=y, X_static=u_static, y_static=y_static)


def test_error_tolerance_keeps_the_regressor_that_reaches_threshold():
    x, y = _data()
    u_static, y_static = _static_data()
    common = {
        "weights": (0.7, 0.3),
        "order_selection": False,
        "n_terms": 10,
    }
    data = {"X": x, "y": y, "X_static": u_static, "y_static": y_static}
    full = _model(**common).fit(**data)
    threshold = full.err[0] + full.err[1] / 2
    model = _model(**common, err_tol=threshold).fit(**data)
    assert_array_equal(model.final_model, full.final_model[:2])


@pytest.mark.parametrize("include_initial_samples", [False, True])
def test_theta_is_least_squares_on_dynamic_data_of_selected_terms(
    include_initial_samples,
):
    from sysidentpy.utils.information_matrix import build_lagged_matrix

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

    start = 0 if include_initial_samples else 2
    lagged = build_lagged_matrix(x, y, 2, 2, "NARMAX")
    psi = Polynomial(degree=2).fit(
        lagged, start, 2, 2, "NARMAX", predefined_regressors=None
    )
    # theta follows the selection order stored in final_model
    selected = np.array(
        [
            np.where(np.all(model.regressor_code == row, axis=1))[0][0]
            for row in model.final_model
        ]
    )
    theta_ref = LeastSquares().optimize(psi[:, selected], y[start:, :])
    assert_almost_equal(model.theta, theta_ref, decimal=8)


@pytest.mark.parametrize("include_initial_samples", [False, True])
def test_extended_least_squares_estimation_runs_and_changes_parameters(
    include_initial_samples,
):
    x, y = _data()
    u_static, y_static = _static_data()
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
        estimator=LeastSquares(unbiased=True, uiter=10),
    ).fit(
        X=x,
        y=y,
        X_static=u_static,
        y_static=y_static,
        include_initial_samples=include_initial_samples,
    )
    assert_array_equal(ls.final_model, els.final_model)
    assert np.all(np.isfinite(els.theta))
    assert not np.allclose(ls.theta, els.theta)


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
    with pytest.raises(ValueError, match="y cannot be None"):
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
