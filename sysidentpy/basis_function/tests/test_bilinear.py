import numpy as np
import pytest

from sysidentpy.basis_function import Bilinear
from sysidentpy.utils.save_load import load_model, save_model


def test_bilinear_init():
    """Test that Bilinear class initializes correctly with the specified degree."""
    b = Bilinear(degree=3)
    assert b.degree == 3

    b_default = Bilinear()
    assert b_default.degree == 2  # Default degree is 2


def test_bilinear_fit():
    """Test that fit correctly generates the information matrix."""
    b = Bilinear(degree=2)
    data = np.random.rand(10, 3)  # 10 samples, 3 features
    max_lag = 2

    transformed = b.fit(data, max_lag=max_lag)

    assert transformed.shape[0] == data.shape[0] - max_lag
    assert transformed.shape[1] > 0  # Ensure non-empty feature matrix


@pytest.mark.parametrize(
    ("model_type", "ylag", "xlag", "expected"),
    [
        ("NARMAX", [1, 3], 1, [1, 2, 3, 5, 10, 15]),
        ("NARMAX", 1, [1, 2], [1, 2, 3, 5, 6, 10]),
        ("NARMAX", 1, [2, 1], [1, 2, 3, 5, 6, 10]),
        ("NARMAX", 1, [1, 1], [1, 2, 3, 5, 6, 10, 15]),
        ("NAR", [3, 1, 5], 1, [1, 2, 3, 5]),
        ("NFIR", 1, 3, [1, 2, 3, 5]),
        ("NFIR", 1, [[1, 2], [1]], [1, 2, 3, 5, 10, 15]),
    ],
)
def test_bilinear_products_between_signals(model_type, ylag, xlag, expected):
    data = np.array([[1.0, 2.0, 3.0, 5.0]])
    basis = Bilinear()
    features = basis.fit(data, 0, ylag, xlag, model_type)
    np.testing.assert_array_equal(np.sort(features[0]), expected)

    selected = basis.transform(data, 0, ylag, xlag, model_type, [2, 0, 2])
    np.testing.assert_array_equal(selected, features[:, [2, 0, 2]])


@pytest.mark.parametrize(("ylag", "xlag"), [(1.5, 1), (1, 1.5), (1, "1")])
def test_bilinear_rejects_non_integer_lag_counts(ylag, xlag):
    with pytest.raises(TypeError):
        Bilinear().fit(np.ones((2, 3)), ylag=ylag, xlag=xlag)


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_bilinear_explicit_input_lags_preserve_column_order(degree):
    basis = Bilinear(degree=degree, include_bias=False)
    data = np.array([[1.0, 2.0, 3.0, 5.0]])
    expected = basis.fit(data, max_lag=0, xlag=2)
    actual = basis.fit(data, max_lag=0, xlag=[np.int64(1), np.int64(2)])
    np.testing.assert_array_equal(actual, expected)


def test_bilinear_saved_basis_preserves_lag_layout(tmp_path):
    data = np.array([[1.0, 2.0, 3.0, 5.0]])
    basis = Bilinear()
    legacy = Bilinear()
    del legacy._use_lag_counts

    file_name = str(tmp_path / "bilinear.syspy")
    save_model(model=(basis, legacy), file_name=file_name)
    restored, restored_legacy = load_model(file_name=file_name)

    expected = basis.fit(data, max_lag=0, ylag=[1, 3])
    actual = restored.transform(data, max_lag=0, ylag=[1, 3])
    np.testing.assert_array_equal(actual, expected)
    old = restored_legacy.transform(data, max_lag=0, ylag=[1, 3])
    np.testing.assert_array_equal(old, [[2, 3, 5, 1]])


def test_bilinear_transform():
    """Test that transform behaves identically to fit."""
    b = Bilinear(degree=2)
    data = np.random.rand(10, 3)

    transformed_fit = b.fit(data)
    transformed_transform = b.transform(data)

    np.testing.assert_array_equal(transformed_fit, transformed_transform)


def test_bilinear_fit_predefined_regressors():
    """Test fit with predefined regressors filtering output features correctly."""
    b = Bilinear(degree=2)
    data = np.random.rand(10, 3)
    predefined_regressors = [0, 2]  # Selecting only certain regressors

    transformed = b.fit(data, predefined_regressors=predefined_regressors)

    assert transformed.shape[1] == len(
        predefined_regressors
    )  # Ensure correct feature selection


def test_bilinear_include_bias_removes_only_the_constant_combination():
    data = np.array(
        [
            [1.0, 1.0, 2.0],
            [1.0, 3.0, 4.0],
            [1.0, 5.0, 6.0],
        ]
    )
    default_basis = Bilinear(degree=2)
    explicit_basis = Bilinear(degree=2, include_bias=True)
    without_bias_basis = Bilinear(degree=2, include_bias=False)

    default = default_basis.fit(data, max_lag=1)
    explicit = explicit_basis.fit(data, max_lag=1)
    without_bias = without_bias_basis.fit(data, max_lag=1)
    bias_columns = np.flatnonzero(np.all(explicit == 1, axis=0))

    np.testing.assert_array_equal(default, explicit)
    assert bias_columns.size == 1
    np.testing.assert_array_equal(
        without_bias,
        np.delete(explicit, bias_columns, axis=1),
    )
    assert without_bias.shape[1] == 3

    selected = without_bias_basis.fit(
        data,
        max_lag=1,
        predefined_regressors=np.array([0, 2]),
    )
    np.testing.assert_array_equal(selected, without_bias[:, [0, 2]])


def test_bilinear_degree_one_without_bias_rejects_empty_feature_space():
    with pytest.raises(ValueError, match="generates no regressors"):
        Bilinear(degree=1, include_bias=False)


def test_bilinear_degree_warning():
    """Test that a warning is raised when degree=1 is chosen."""
    b = Bilinear(degree=1)
    data = np.random.rand(10, 3)
    with pytest.warns(UserWarning, match="linear polynomial model"):
        b.fit(data)
