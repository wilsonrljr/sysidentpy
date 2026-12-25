# pyright: reportPrivateUsage=false
# pylint: disable=protected-access,redefined-outer-name
import numpy as np
import pytest
from numpy.testing import assert_almost_equal, assert_allclose, assert_array_equal
from numpy.testing import assert_raises
from sysidentpy import config_context
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.basis_function import Bilinear, Polynomial
from sysidentpy.parameter_estimation.estimators import (
    LeastSquares,
    RecursiveLeastSquares,
)
from sysidentpy.tests._array_api_asserts import (
    assert_allclose as xp_assert_allclose,
    assert_array_equal as xp_assert_array_equal,
)
from sysidentpy.tests.test_narmax_base import create_test_data
from sysidentpy.utils.generate_data import get_siso_data
from sysidentpy.utils.save_load import load_model, save_model

x, y, _ = create_test_data()
train_percentage = 90
split_data = int(len(x) * (train_percentage / 100))
X_train = x[0:split_data, 0]
X_test = x[split_data::, 0]
y1 = y[0:split_data, 0]
y_test = y[split_data::, 0]
y_train = y1.copy()
y_train = np.reshape(y_train, (len(y_train), 1))
X_train = np.reshape(X_train, (len(X_train), 1))
y_test = np.reshape(y_test, (len(y_test), 1))
X_test = np.reshape(X_test, (len(X_test), 1))


def _build_order_selection_model(info_criteria="aic"):
    return FROLS(
        ylag=[1, 2],
        xlag=2,
        n_info_values=5,
        info_criteria=info_criteria,
        estimator=LeastSquares(),
        basis_function=Polynomial(degree=2),
    )


def _fit_predict_with_dispatch(
    model, x_train_data, y_train_data, x_test_data, y_test_data
):
    with config_context(array_api_dispatch=True):
        model.fit(X=x_train_data, y=y_train_data)
        return model.predict(X=x_test_data, y=y_test_data)


def _fit_numpy_order_selection_baseline(info_criteria="aic"):
    model = _build_order_selection_model(info_criteria=info_criteria)
    model.fit(X=X_train, y=y_train)
    yhat = model.predict(X=X_test, y=y_test)
    return model, yhat


def _assert_order_selection_matches_numpy(
    model, yhat, baseline_model, baseline_yhat, expected_y
):
    assert model.n_terms == baseline_model.n_terms
    xp_assert_array_equal(model.pivv, baseline_model.pivv)
    assert_array_equal(model.final_model, baseline_model.final_model)
    xp_assert_array_equal(yhat[: model.max_lag, :], expected_y[: model.max_lag, :])
    xp_assert_allclose(yhat, baseline_yhat, rtol=1e-10, atol=1e-12)


def test_error_reduction_ratio():
    # piv = np.array([4, 2, 7, 11, 5])
    model_code = np.array(
        [[2002, 0], [1002, 0], [2001, 1001], [2002, 1002], [1001, 1001]]
    )
    basis_function = Polynomial(degree=2)
    x_data, y_data, _ = create_test_data()
    model = FROLS(
        n_terms=5,
        order_selection=True,
        n_info_values=5,
        info_criteria="aic",
        err_tol=None,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=basis_function,
    )
    model.fit(X=x_data, y=y_data)
    assert_array_equal(model.final_model, model_code)


@pytest.mark.parametrize("backend_name", ["numpy", "array_api_strict", "torch"])
@pytest.mark.parametrize("dtype", ["uint8", "int64"])
def test_frols_preserves_error_reduction_with_integer_targets(backend_name, dtype):
    xp = pytest.importorskip(backend_name)
    x_data = np.tile([1.0, -1.0], 5).reshape(-1, 1)
    y_data = np.roll(64 + 32 * x_data, 1, axis=0).astype(dtype)
    model = FROLS(
        model_type="NFIR",
        xlag=1,
        n_terms=2,
        order_selection=False,
        err_tol=0.95,
        basis_function=Polynomial(degree=1),
        estimator=LeastSquares(),
    )
    with config_context(array_api_dispatch=True):
        model.fit(X=xp.asarray(x_data), y=xp.asarray(y_data))

    assert_array_equal(model.final_model, [[0], [2001]])
    xp_assert_allclose(model.theta, xp.asarray([[64.0], [32.0]], dtype=xp.float64))
    assert float(xp.sum(model.err)) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("backend_name", ["numpy", "array_api_strict", "torch"])
def test_err_and_information_criterion_with_integer_targets(backend_name):
    xp = pytest.importorskip(backend_name)
    psi = xp.asarray([[1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=xp.float64)
    y = xp.asarray([[0], [0], [12], [24], [0], [0]], dtype=xp.uint8)
    model = FROLS(
        xlag=2,
        ylag=1,
        err_tol=0.98,
        info_criteria="apress",
        n_info_values=3,
        estimator=LeastSquares(),
    )
    with config_context(array_api_dispatch=True):
        err, piv, _ = model.error_reduction_ratio(psi, y, 3)
        info = model.information_criterion(psi, y)

    # The first projection reduces the residual energy from 720 to 72.
    xp_assert_allclose(err, np.array([0.9, 0.1, 0.0]))
    xp_assert_array_equal(piv, [0, 1])
    xp_assert_allclose(info, np.array([32.0, 0.0]), atol=1e-12)


@pytest.mark.parametrize("backend_name", ["array_api_strict", "torch"])
def test_frols_one_step_prediction_promotes_integer_targets(backend_name):
    xp = pytest.importorskip(backend_name)
    y = xp.asarray([[200], [100]] * 3, dtype=xp.int16)
    model = FROLS(
        model_type="NAR",
        ylag=1,
        n_terms=2,
        order_selection=False,
        basis_function=Polynomial(degree=2, include_bias=False),
        estimator=LeastSquares(),
    )
    with config_context(array_api_dispatch=True):
        model.fit(y=y)
        yhat = model.predict(y=y, steps_ahead=1)

    xp_assert_allclose(yhat, xp.asarray(y, dtype=yhat.dtype), rtol=1e-5)


def test_frols_selects_correct_terms_from_zero_initial_conditions():
    rng = np.random.default_rng(42)
    x_data = rng.normal(size=(500, 1))
    x_data[0] = 0
    y_data = np.zeros_like(x_data)
    for k in range(1, len(x_data)):
        y_data[k] = 0.85 * y_data[k - 1] + 0.5 * x_data[k - 1]

    model = FROLS(
        ylag=2,
        xlag=1,
        n_terms=2,
        order_selection=False,
        basis_function=Polynomial(degree=1),
        estimator=LeastSquares(),
    )
    model.fit(X=x_data, y=y_data)

    assert_array_equal(model.final_model, [[1001], [2001]])
    assert_allclose(model.err[:2].sum(), 1.0, rtol=1e-12)
    assert_allclose(model.theta, [[0.85], [0.5]], rtol=1e-12)
    assert_allclose(model.predict(X=x_data, y=y_data), y_data, atol=1e-12)


@pytest.mark.parametrize(
    ("model_type", "xlag", "ylag", "expected"),
    [("NAR", 2, 1, 7 / 8), ("NFIR", 1, 2, 6 / 5)],
)
def test_frols_uses_all_samples_after_active_lag(model_type, xlag, ylag, expected):
    y_data = np.array([1, 2, 1, 1, 1, 1], dtype=float).reshape(-1, 1)
    x_data = np.ones_like(y_data) if model_type == "NFIR" else None
    model = FROLS(
        model_type=model_type,
        xlag=xlag,
        ylag=ylag,
        n_terms=1,
        order_selection=False,
        basis_function=Polynomial(degree=1, include_bias=False),
        estimator=LeastSquares(),
    )
    model.fit(X=x_data, y=y_data)

    assert model.max_lag == 1
    assert_allclose(model.theta, [[expected]], rtol=1e-12)


def test_nar_prediction_preserves_saved_max_lag(tmp_path):
    model = FROLS(
        model_type="NAR",
        ylag=1,
        xlag=2,
        n_terms=1,
        order_selection=False,
        basis_function=Polynomial(degree=1, include_bias=False),
        estimator=LeastSquares(),
    )
    model.fit(y=np.ones((6, 1)))
    model.max_lag = 2  # Earlier versions also used xlag for NAR models.
    file_name = str(tmp_path / "model.syspy")
    save_model(model=model, file_name=file_name)
    restored = load_model(file_name=file_name)

    yhat = restored.predict(y=np.array([[1.0], [2.0]]), forecast_horizon=2)
    assert_allclose(yhat, [[1], [2], [2], [2]], rtol=1e-12)


def test_frols_recovers_bilinear_model_with_sparse_output_lags():
    x_data = np.random.default_rng(42).uniform(-1, 1, (500, 1))
    y_data = np.zeros_like(x_data)
    for k in range(3, len(x_data)):
        y_data[k] = 0.7 * x_data[k - 1] + 0.5 * y_data[k - 3] * x_data[k - 1]

    model = FROLS(
        ylag=[1, 3],
        xlag=1,
        n_terms=2,
        order_selection=False,
        basis_function=Bilinear(),
        estimator=LeastSquares(),
    )
    model.fit(X=x_data[:400], y=y_data[:400])

    assert_array_equal(model.final_model, [[2001, 0], [2001, 1003]])
    assert_allclose(model.theta, [[0.7], [0.5]], atol=1e-12, rtol=0)
    assert_allclose(model.err[:2].sum(), 1.0, atol=1e-12, rtol=0)
    for steps_ahead in (1, 5, None):
        y_initial = y_data[397:400] if steps_ahead is None else y_data[397:]
        yhat = model.predict(X=x_data[397:], y=y_initial, steps_ahead=steps_ahead)
        assert_allclose(yhat[3:], y_data[400:], atol=1e-12, rtol=0)


def test_frols_predicts_with_unequal_input_lag_lists():
    rng = np.random.default_rng(42)
    x_data = rng.normal(size=(360, 2))
    y_data = np.zeros((360, 1))
    for k in range(5, len(x_data)):
        y_data[k, 0] = (
            0.4 * y_data[k - 1, 0] + 0.8 * x_data[k - 5, 0] - 0.3 * x_data[k - 2, 1]
        )

    model = FROLS(
        ylag=1,
        xlag=[[1, 5], [2]],
        n_terms=3,
        order_selection=False,
        basis_function=Polynomial(degree=1),
        estimator=LeastSquares(),
    )
    model.fit(X=x_data[:240], y=y_data[:240])

    assert model.max_lag == 5
    assert_array_equal(model.final_model, [[2005], [1001], [3002]])
    assert_allclose(model.theta, [[0.8], [0.4], [-0.3]], rtol=1e-12)

    x_valid, y_valid = x_data[240:], y_data[240:]
    for steps_ahead in (1, 3, None):
        y_initial = y_valid[:5] if steps_ahead is None else y_valid
        yhat = model.predict(X=x_valid, y=y_initial, steps_ahead=steps_ahead)
        assert_array_equal(yhat[:5], y_valid[:5])
        assert_allclose(yhat[5:], y_valid[5:], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_frols_predicts_last_partial_block_with_unsigned_lags(dtype):
    x_data = np.random.default_rng(42).normal(size=(30, 1))
    y_data = np.zeros_like(x_data)
    y_data[5:] = 0.8 * x_data[:-5]
    model = FROLS(
        ylag=1,
        xlag=[dtype(1), dtype(5)],
        n_terms=1,
        order_selection=False,
        basis_function=Polynomial(degree=1),
        estimator=LeastSquares(),
    )
    model.fit(X=x_data, y=y_data)

    yhat = model.predict(X=x_data, y=y_data, steps_ahead=3)
    assert_allclose(yhat, y_data, rtol=1e-12, atol=1e-12)


def test_fit_with_information_criteria():
    basis_function = Polynomial(degree=2)
    model = FROLS(
        n_terms=15,
        order_selection=True,
        basis_function=basis_function,
    )
    model.fit(X=x, y=y)
    assert "info_values" in dir(model)


def test_fit_without_information_criteria():
    basis_function = Polynomial(degree=2)
    model = FROLS(n_terms=15, basis_function=basis_function, order_selection=False)
    model.fit(X=x, y=y)
    assert model.info_values is None


def test_default_values():
    default = {
        "ylag": 2,
        "xlag": 2,
        "order_selection": True,
        "info_criteria": "aic",
        "n_terms": None,
        "n_info_values": 15,
        "eps": np.finfo(np.float64).eps,
        "alpha": 0,
        "model_type": "NARMAX",
        "err_tol": None,
    }
    model = FROLS(basis_function=Polynomial(degree=2))
    model_values = [
        model.ylag,
        model.xlag,
        model.order_selection,
        model.info_criteria,
        model.n_terms,
        model.n_info_values,
        model.eps,
        model.alpha,
        model.model_type,
        model.err_tol,
    ]
    assert list(default.values()) == model_values
    assert isinstance(model.estimator, RecursiveLeastSquares)
    assert isinstance(model.basis_function, Polynomial)


def test_validate_ylag():
    assert_raises(ValueError, FROLS, ylag=-1, basis_function=Polynomial(degree=2))
    assert_raises(ValueError, FROLS, ylag=1.3, basis_function=Polynomial(degree=2))


def test_validate_xlag():
    assert_raises(ValueError, FROLS, xlag=-1, basis_function=Polynomial(degree=2))
    assert_raises(ValueError, FROLS, xlag=1.3, basis_function=Polynomial(degree=2))


def test_model_order_selection():
    assert_raises(
        TypeError, FROLS, order_selection=1, basis_function=Polynomial(degree=2)
    )
    assert_raises(
        TypeError, FROLS, order_selection="True", basis_function=Polynomial(degree=2)
    )
    assert_raises(
        TypeError, FROLS, order_selection=None, basis_function=Polynomial(degree=2)
    )


def test_n_terms():
    assert_raises(ValueError, FROLS, n_terms=1.2, basis_function=Polynomial(degree=2))
    assert_raises(ValueError, FROLS, n_terms=-1, basis_function=Polynomial(degree=2))


def test_n_info_values():
    assert_raises(
        ValueError, FROLS, n_info_values=1.2, basis_function=Polynomial(degree=2)
    )
    assert_raises(
        ValueError, FROLS, n_info_values=-1, basis_function=Polynomial(degree=2)
    )


def test_info_criteria():
    assert_raises(
        ValueError, FROLS, info_criteria="AIC", basis_function=Polynomial(degree=2)
    )


def test_predict():
    basis_function = Polynomial(degree=2)
    model = FROLS(
        n_terms=5,
        err_tol=None,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=basis_function,
    )
    model.fit(X=X_train, y=y_train)
    yhat = model.predict(X=X_test, y=y_test)
    assert_almost_equal(yhat, y_test, decimal=10)


def test_model_prediction():
    basis_function = Polynomial(degree=2)
    model = FROLS(
        n_terms=5,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=basis_function,
    )
    model.fit(X=X_train, y=y_train)
    assert_raises(Exception, model.predict, X=X_test, y=y_test[:1])


def test_information_criteria_bic():
    basis_function = Polynomial(degree=2)
    model = FROLS(
        n_terms=5,
        order_selection=True,
        info_criteria="bic",
        n_info_values=5,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=basis_function,
    )
    model.fit(X=x, y=y)
    info_values = np.array([-1764.885, -2320.101, -2976.391, -4461.908, -72845.768])
    assert_almost_equal(model.info_values[:4], info_values[:4], decimal=3)


def test_information_criteria_aicc():
    basis_function = Polynomial(degree=2)
    model = FROLS(
        n_terms=5,
        order_selection=True,
        info_criteria="aicc",
        n_info_values=5,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=basis_function,
    )
    model.fit(X=x, y=y)
    info_values = np.array([-1769.787, -2329.901, -2991.084, -4481.490])
    assert_almost_equal(model.info_values[:4], info_values[:4], decimal=3)


def test_information_criteria_fpe():
    basis_function = Polynomial(degree=2)
    model = FROLS(
        n_terms=5,
        order_selection=True,
        info_criteria="fpe",
        n_info_values=5,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=basis_function,
    )
    model.fit(X=x, y=y)
    info_values = np.array(
        [-1769.7907932, -2329.9129013, -2991.1078281, -4481.5306067, -72870.296884]
    )
    assert_almost_equal(model.info_values[:4], info_values[:4], decimal=3)


def test_information_criteria_lilc():
    basis_function = Polynomial(degree=2)
    model = FROLS(
        n_terms=5,
        order_selection=True,
        info_criteria="lilc",
        n_info_values=5,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=basis_function,
    )
    model.fit(X=x, y=y)
    info_values = np.array([-1767.926, -2326.183, -2985.514, -4474.072, -72860.973])
    assert_almost_equal(model.info_values[:4], info_values[:4], decimal=3)


@pytest.mark.parametrize("info_criteria", ["aic", "apress"])
def test_fit_with_order_selection_preserves_array_api_dispatch(info_criteria):
    xp = pytest.importorskip("array_api_strict")
    baseline_model, baseline_yhat = _fit_numpy_order_selection_baseline(
        info_criteria=info_criteria
    )

    model = _build_order_selection_model(info_criteria=info_criteria)
    x_train_xp = xp.asarray(X_train)
    y_train_xp = xp.asarray(y_train)
    x_test_xp = xp.asarray(X_test)
    y_test_xp = xp.asarray(y_test)

    yhat = _fit_predict_with_dispatch(
        model, x_train_xp, y_train_xp, x_test_xp, y_test_xp
    )

    assert yhat.__array_namespace__().__name__ == xp.__name__
    assert model.n_terms is not None
    _assert_order_selection_matches_numpy(
        model, yhat, baseline_model, baseline_yhat, y_test
    )


@pytest.mark.parametrize("info_criteria", ["aic", "apress"])
def test_fit_with_order_selection_accepts_torch_tensors_under_array_api_dispatch(
    info_criteria,
):
    torch = pytest.importorskip("torch")
    baseline_model, baseline_yhat = _fit_numpy_order_selection_baseline(
        info_criteria=info_criteria
    )

    model = _build_order_selection_model(info_criteria=info_criteria)
    x_train_t = torch.tensor(X_train, dtype=torch.float64)
    y_train_t = torch.tensor(y_train, dtype=torch.float64)
    x_test_t = torch.tensor(X_test, dtype=torch.float64)
    y_test_t = torch.tensor(y_test, dtype=torch.float64)

    yhat = _fit_predict_with_dispatch(model, x_train_t, y_train_t, x_test_t, y_test_t)

    assert model.n_terms is not None
    assert isinstance(model.info_values, torch.Tensor)
    assert model.info_values.device.type == "cpu"
    assert isinstance(yhat, torch.Tensor)
    _assert_order_selection_matches_numpy(
        model, yhat, baseline_model, baseline_yhat, y_test
    )


def test_fit_predict_accepts_torch_cuda_tensors_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    model = FROLS(
        ylag=[1, 2],
        xlag=2,
        n_terms=5,
        estimator=LeastSquares(),
        basis_function=Polynomial(degree=2),
    )
    x_train_t = torch.tensor(X_train, dtype=torch.float64, device="cuda")
    y_train_t = torch.tensor(y_train, dtype=torch.float64, device="cuda")
    x_test_t = torch.tensor(X_test, dtype=torch.float64, device="cuda")
    y_test_t = torch.tensor(y_test, dtype=torch.float64, device="cuda")

    with config_context(array_api_dispatch=True):
        model.fit(X=x_train_t, y=y_train_t)
        yhat = model.predict(X=x_test_t, y=y_test_t)

    assert isinstance(yhat, torch.Tensor)
    assert yhat.device.type == "cuda"
    assert yhat.shape == y_test_t.shape
    xp_assert_allclose(yhat[: model.max_lag, :], y_test[: model.max_lag, :])


def test_predict_repeated_calls_are_stable_under_array_api_dispatch_for_frols():
    torch = pytest.importorskip("torch")
    model = FROLS(
        n_terms=5,
        ylag=[1, 2],
        xlag=2,
        estimator=LeastSquares(),
        basis_function=Polynomial(degree=2),
    )
    x_train_t = torch.tensor(X_train, dtype=torch.float64)
    y_train_t = torch.tensor(y_train, dtype=torch.float64)
    x_test_t = torch.tensor(X_test, dtype=torch.float64)
    y_test_t = torch.tensor(y_test, dtype=torch.float64)

    with config_context(array_api_dispatch=True):
        model.fit(X=x_train_t, y=y_train_t)
        yhat_first = model.predict(X=x_test_t, y=y_test_t)
        final_model_first = model.final_model.copy()
        yhat_second = model.predict(X=x_test_t, y=y_test_t)

    xp_assert_allclose(yhat_first, yhat_second, rtol=1e-10, atol=1e-12)
    assert_array_equal(model.final_model, final_model_first)


def test_fit_with_order_selection_accepts_torch_cuda_tensors_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    baseline_model, baseline_yhat = _fit_numpy_order_selection_baseline()

    model = _build_order_selection_model()
    x_train_t = torch.tensor(X_train, dtype=torch.float64, device="cuda")
    y_train_t = torch.tensor(y_train, dtype=torch.float64, device="cuda")
    x_test_t = torch.tensor(X_test, dtype=torch.float64, device="cuda")
    y_test_t = torch.tensor(y_test, dtype=torch.float64, device="cuda")

    yhat = _fit_predict_with_dispatch(model, x_train_t, y_train_t, x_test_t, y_test_t)

    assert model.n_terms is not None
    assert isinstance(model.info_values, torch.Tensor)
    assert model.info_values.device.type == "cuda"
    assert isinstance(yhat, torch.Tensor)
    assert yhat.device.type == "cuda"
    assert yhat.shape == y_test_t.shape
    _assert_order_selection_matches_numpy(
        model, yhat, baseline_model, baseline_yhat, y_test
    )


def test_notebook_order_selection_matches_numpy_for_torch_tensors():
    torch = pytest.importorskip("torch")
    x_train_np, x_valid_np, y_train_np, y_valid_np = get_siso_data(
        n=5_000, colored_noise=False, sigma=0.001, train_percentage=80
    )

    baseline_model = FROLS(
        ylag=2,
        xlag=2,
        order_selection=True,
        n_info_values=10,
        estimator=LeastSquares(),
        basis_function=Polynomial(degree=2),
    )
    baseline_model.fit(X=x_train_np, y=y_train_np)
    baseline_yhat = baseline_model.predict(X=x_valid_np, y=y_valid_np)

    model = FROLS(
        ylag=2,
        xlag=2,
        order_selection=True,
        n_info_values=10,
        estimator=LeastSquares(),
        basis_function=Polynomial(degree=2),
    )
    x_train_t = torch.tensor(x_train_np, dtype=torch.float64)
    y_train_t = torch.tensor(y_train_np, dtype=torch.float64)
    x_valid_t = torch.tensor(x_valid_np, dtype=torch.float64)
    y_valid_t = torch.tensor(y_valid_np, dtype=torch.float64)

    yhat = _fit_predict_with_dispatch(model, x_train_t, y_train_t, x_valid_t, y_valid_t)

    _assert_order_selection_matches_numpy(
        model, yhat, baseline_model, baseline_yhat, y_valid_np
    )
