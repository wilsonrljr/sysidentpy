import numpy as np
import pytest
from numpy.testing import (
    assert_almost_equal,
    assert_equal,
)

from sysidentpy import config_context
from sysidentpy.basis_function import Polynomial
from sysidentpy.tests._array_api_asserts import (
    assert_allclose as xp_assert_allclose,
)
from sysidentpy.utils.information_matrix import (
    shift_column,
    _build_sliding_windows,
    _create_lagged_x,
    _create_lagged_y,
    _normalize_lag_input,
    count_model_regressors,
    initial_lagged_matrix,
    build_input_matrix,
    build_input_output_matrix,
    build_output_matrix,
    get_build_io_method,
    build_lagged_matrix,
)


class _RecordingBasis:
    def __init__(self):
        self.fit_args = None

    def fit(
        self,
        data,
        max_lag,
        ylag,
        xlag,
        model_type,
        predefined_regressors,
    ):
        self.fit_args = (
            data.shape[0],
            max_lag,
            ylag,
            xlag,
            model_type,
            predefined_regressors,
        )
        return np.ones((1, 4))


def test_create_lagged_y():
    """Test lagged matrix creation for output variable."""
    y = np.array([[1], [2], [3], [4], [5]])
    ylag = [1, 2]

    y_lagged = _create_lagged_y(y, ylag)

    expected = np.array([[0, 0], [1, 0], [2, 1], [3, 2], [4, 3]])
    np.testing.assert_array_equal(y_lagged, expected)


def test_initial_lagged_matrix():
    """Test initial lagged matrix construction."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([[10], [20], [30], [40]])
    xlag = [[1], [1]]
    ylag = [1]

    result = initial_lagged_matrix(X, y, xlag, ylag)

    expected = np.array([[0, 0, 0], [10, 1, 2], [20, 3, 4], [30, 5, 6]])
    np.testing.assert_array_equal(result, expected)


def test_build_output_matrix():
    """Test output matrix construction."""
    y = np.array([[1], [2], [3], [4]])
    ylag = [1]
    result = build_output_matrix(y, ylag)

    expected = np.array([[1, 0], [1, 1], [1, 2], [1, 3]])
    np.testing.assert_array_equal(result, expected)


def test_build_input_matrix():
    """Test input matrix construction."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    xlag = [[1], [1]]

    result = build_input_matrix(X, xlag)

    expected = np.array([[1, 0, 0], [1, 1, 2], [1, 3, 4], [1, 5, 6]])
    np.testing.assert_array_equal(result, expected)


def test_build_input_output_matrix():
    """Test input-output information matrix construction."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([[10], [20], [30], [40]])
    xlag = [[1], [1]]
    ylag = [1]

    result = build_input_output_matrix(X, y, xlag, ylag)

    expected = np.array([[1, 0, 0, 0], [1, 10, 1, 2], [1, 20, 3, 4], [1, 30, 5, 6]])
    np.testing.assert_array_equal(result, expected)


def test_get_build_io_method():
    """Test method retrieval based on model type."""
    assert get_build_io_method("NARMAX") is build_input_output_matrix
    assert get_build_io_method("NFIR") is build_input_matrix
    assert get_build_io_method("NAR") is build_output_matrix
    assert get_build_io_method("UNKNOWN") is None


def test_prepare_data_narmax():
    """Test data preparation for NARMAX models."""
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([[10], [20], [30]])
    xlag = [[1], [1]]
    ylag = [1]
    result = build_lagged_matrix(X, y, xlag, ylag, "NARMAX")
    expected = np.array([[1, 0, 0, 0], [1, 10, 1, 2], [1, 20, 3, 4]])
    np.testing.assert_array_equal(result, expected)


def test_prepare_data_nfir():
    """Test data preparation for NFIR models."""
    X = np.array([[1, 2], [3, 4], [5, 6]])
    xlag = [[1], [1]]
    result = build_lagged_matrix(X, None, xlag, None, "NFIR")
    expected = np.array([[1, 0, 0], [1, 1, 2], [1, 3, 4]])
    np.testing.assert_array_equal(result, expected)


def test_prepare_data_nar():
    """Test data preparation for NAR models."""
    y = np.array([[10], [20], [30]])
    ylag = [1]
    result = build_lagged_matrix(None, y, None, ylag, "NAR")
    expected = np.array([[1, 0], [1, 10], [1, 20]])
    np.testing.assert_array_equal(result, expected)


def test_shift_column():
    a = np.array(
        [
            0.42544384,
            0.39365905,
            0.22209413,
            0.69760074,
            0.88183369,
            0.24818225,
            0.78482346,
            0.26967285,
            0.53987842,
            0.17367185,
        ]
    ).reshape(-1, 1)

    output = np.array(
        [
            [0.0],
            [0.0],
            [0.42544384],
            [0.39365905],
            [0.22209413],
            [0.69760074],
            [0.88183369],
            [0.24818225],
            [0.78482346],
            [0.26967285],
        ]
    )
    r = shift_column(a, 2)
    assert_almost_equal(output, r)


def test_shift_column_rejects_negative_lag():
    data = np.arange(5.0).reshape(-1, 1)
    with pytest.raises(ValueError, match="lag must be non-negative"):
        shift_column(data, -1)


def test_create_lagged_x():
    X = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
    r = _create_lagged_x(x=X, n_inputs=1, xlag=[1, 2])
    assert_equal(
        r,
        np.array(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 2.0], [4.0, 3.0], [5.0, 4.0]]
        ),
    )


def test_create_lagged_x_accepts_one_dimensional_input():
    X = np.array([1.0, 2.0, 3.0, 4.0])
    result = _create_lagged_x(x=X, n_inputs=1, xlag=[1])
    assert_equal(result[:, 0], np.array([0.0, 1.0, 2.0, 3.0]))


def test_create_lagged_x_miso():
    X = np.array(range(1, 13)).reshape(-1, 2)
    r = _create_lagged_x(x=X, n_inputs=2, xlag=[[1, 2], [1, 2]])
    assert_equal(
        r,
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 2.0, 0.0],
                [3.0, 1.0, 4.0, 2.0],
                [5.0, 3.0, 6.0, 4.0],
                [7.0, 5.0, 8.0, 6.0],
                [9.0, 7.0, 10.0, 8.0],
            ]
        ),
    )


def test_normalize_lag_input_handles_iterables():
    lag_array = _normalize_lag_input([3, 1, 4])
    assert_equal(lag_array, np.array([3, 1, 4]))


def test_normalize_lag_input_scalar():
    lag_array = _normalize_lag_input(2)
    assert_equal(lag_array, np.array([2]))


def test_normalize_lag_input_accepts_numpy_integers():
    lag_array = _normalize_lag_input([np.int64(3), np.int32(1)])

    assert_equal(lag_array, np.array([3, 1]))


@pytest.mark.parametrize(
    "lag_value",
    [
        [1.0],
        [1, 2.0],
        [True],
        [np.bool_(True)],
        ["2"],
        [1 + 0j],
        [np.float64(3.0)],
    ],
)
def test_normalize_lag_input_rejects_non_integer_lags(lag_value):
    with pytest.raises(ValueError, match="integer or list of integers"):
        _normalize_lag_input(lag_value)


def test_normalize_lag_input_rejects_a_float_that_frols_would_fail_on():
    """A float lag used to pass here and raise a TypeError further in."""

    with pytest.raises(ValueError, match="integer or list of integers"):
        _normalize_lag_input(np.array([1.0]))


def test_normalize_lag_input_rejects_repeated_lags():
    with pytest.raises(ValueError, match="must not contain repeated lags"):
        _normalize_lag_input([1, 1], name="ylag")


def test_normalize_lag_input_rejects_negative_lag():
    with pytest.raises(ValueError, match="must be integer or list and > zero"):
        _normalize_lag_input([-1, 1], name="ylag")


def test_normalize_lag_input_rejects_non_integer_lag():
    with pytest.raises(ValueError, match="must be integer or list of integers"):
        _normalize_lag_input([1.5], name="xlag")


def test_create_lagged_y_rejects_repeated_lags():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="must not contain repeated lags"):
        _create_lagged_y(y, ylag=[1, 1])


def test_create_lagged_y_rejects_negative_lag_with_a_clear_error():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="must be integer or list and > zero"):
        _create_lagged_y(y, ylag=[-1, 1])


def test_create_lagged_x_rejects_repeated_lags():
    X = np.array([1.0, 2.0, 3.0, 4.0]).reshape(-1, 1)
    with pytest.raises(ValueError, match="must not contain repeated lags"):
        _create_lagged_x(x=X, n_inputs=1, xlag=[1, 1])


def test_create_lagged_y_accepts_one_dimensional_input():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    result = _create_lagged_y(y, ylag=[1])
    assert_equal(result[:, 0], np.array([0.0, 1.0, 2.0, 3.0]))


def test_build_sliding_windows_requires_positive_lag():
    data = np.ones((3, 1))
    with pytest.raises(ValueError, match="max_lag must be >= 1"):
        _build_sliding_windows(data, 0)


def test_build_sliding_windows_shapes_and_values():
    data = np.arange(6.0).reshape(-1, 1)
    windows = _build_sliding_windows(data, 2)
    assert windows.shape == (6, 3, 1)
    # Third row should reference the last three padded values (0,1,2)
    assert_almost_equal(windows[2, :, 0], np.array([0.0, 1.0, 2.0]))


def test_shift_column_zero_lag_returns_copy():
    column = np.arange(5.0).reshape(-1, 1)
    shifted = shift_column(column, 0)
    assert_almost_equal(column, shifted)
    assert shifted is not column


def test_count_model_regressors_neural_adjustment():
    x = np.arange(12.0).reshape(-1, 1)
    y = np.arange(12.0).reshape(-1, 1)
    poly_features = count_model_regressors(
        x=x,
        y=y,
        xlag=2,
        ylag=2,
        model_type="NARMAX",
        basis_function=Polynomial(degree=2),
        is_neural_narx=True,
    )
    total_features = count_model_regressors(
        x=x,
        y=y,
        xlag=2,
        ylag=2,
        model_type="NARMAX",
        basis_function=Polynomial(degree=2),
    )
    assert poly_features == total_features - 1


def test_count_model_regressors_neural_polynomial_without_bias_is_not_decremented():
    x = np.arange(12.0).reshape(-1, 1)
    y = np.arange(12.0).reshape(-1, 1)
    basis_function = Polynomial(degree=2, include_bias=False)

    neural_features = count_model_regressors(
        x=x,
        y=y,
        xlag=2,
        ylag=2,
        model_type="NARMAX",
        basis_function=basis_function,
        is_neural_narx=True,
    )
    total_features = count_model_regressors(
        x=x,
        y=y,
        xlag=2,
        ylag=2,
        model_type="NARMAX",
        basis_function=basis_function,
    )

    assert neural_features == total_features


@pytest.mark.parametrize(
    ("model_type", "xlag", "ylag", "max_lag"),
    [("NARMAX", 4, 2, 4), ("NAR", 4, 2, 2), ("NFIR", 2, 4, 2)],
)
def test_count_model_regressors_passes_model_configuration_to_basis(
    model_type, xlag, ylag, max_lag
):
    basis_function = _RecordingBasis()
    n_features = count_model_regressors(
        x=np.arange(20.0).reshape(-1, 1),
        y=np.arange(20.0).reshape(-1, 1),
        xlag=xlag,
        ylag=ylag,
        model_type=model_type,
        basis_function=basis_function,
    )

    expected = (max_lag + 1, max_lag, ylag, xlag, model_type, None)
    assert n_features == 4
    assert basis_function.fit_args == expected
    assert isinstance(basis_function.fit_args[1], int)


def test_create_lagged_x_handles_lag_larger_than_series():
    X = np.arange(5.0).reshape(-1, 1)
    lagged = _create_lagged_x(x=X, n_inputs=1, xlag=[4])
    # First four entries must be zeros due to insufficient history
    assert_equal(lagged[:4, 0], np.zeros(4))


def test_build_sliding_windows_preserves_array_api_namespace():
    xp = pytest.importorskip("array_api_strict")
    data = xp.asarray(np.arange(6.0).reshape(-1, 1))

    with config_context(array_api_dispatch=True):
        windows = _build_sliding_windows(data, 2)

    assert windows.shape == (6, 3, 1)
    assert windows.__array_namespace__().__name__ == xp.__name__
    xp_assert_allclose(windows[2, :, 0], np.array([0.0, 1.0, 2.0]))


def test_build_input_output_matrix_preserves_array_api_namespace():
    xp = pytest.importorskip("array_api_strict")
    x_data = xp.asarray(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]))
    y_data = xp.asarray(np.array([[10.0], [20.0], [30.0], [40.0]]))

    with config_context(array_api_dispatch=True):
        result = build_input_output_matrix(x_data, y_data, [[1], [1]], [1])

    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 10.0, 1.0, 2.0],
            [1.0, 20.0, 3.0, 4.0],
            [1.0, 30.0, 5.0, 6.0],
        ]
    )
    assert result.__array_namespace__().__name__ == xp.__name__
    xp_assert_allclose(result, expected)


def test_build_input_output_matrix_rejects_mixed_array_api_namespaces():
    xp = pytest.importorskip("array_api_strict")
    torch = pytest.importorskip("torch")

    x_data = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float64
    )
    y_data = xp.asarray(np.array([[10.0], [20.0], [30.0], [40.0]]), dtype=xp.float64)

    with config_context(array_api_dispatch=True):
        with pytest.raises(ValueError, match="same Array API namespace"):
            build_input_output_matrix(x_data, y_data, [[1], [1]], [1])


def test_build_input_output_matrix_rejects_mixed_torch_devices_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    x_data = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
        dtype=torch.float64,
        device="cpu",
    )
    y_data = torch.tensor(
        [[10.0], [20.0], [30.0], [40.0]], dtype=torch.float64, device="cuda"
    )

    with config_context(array_api_dispatch=True):
        with pytest.raises(ValueError, match="same device"):
            build_input_output_matrix(x_data, y_data, [[1], [1]], [1])


def test_build_input_output_matrix_preserves_torch_cuda_device_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    x_data = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
        dtype=torch.float64,
        device="cuda",
    )
    y_data = torch.tensor(
        [[10.0], [20.0], [30.0], [40.0]], dtype=torch.float64, device="cuda"
    )

    with config_context(array_api_dispatch=True):
        result = build_input_output_matrix(x_data, y_data, [[1], [1]], [1])

    assert isinstance(result, torch.Tensor)
    assert result.device.type == "cuda"
