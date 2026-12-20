"""Affine Information Least Squares for NARMAX models."""

from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np

from sysidentpy._lib._array_api import get_namespace, _require_numpy_namespace
from sysidentpy.basis_function import Polynomial
from sysidentpy.narmax_base import RegressorDictionary
from sysidentpy.utils.check_arrays import check_length
from sysidentpy.utils.information_matrix import (
    _ensure_2d_array,
    build_input_output_matrix,
)
from sysidentpy.utils.lags import get_lag_from_regressor_code
from sysidentpy.utils.simulation import (
    get_index_from_regressor_code,
    list_input_regressor_code,
    list_output_regressor_code,
)


def get_term_clustering(qit: np.ndarray) -> np.ndarray:
    """Get the term clustering of the model.

    This function takes a matrix `qit` and compute the term clustering based
    on their values. It calculates the number of occurrences of each value
    for each row in the matrix.

    Parameters
    ----------
    qit : ndarray
        Input matrix containing terms clustering to be sorted.

    Returns
    -------
    N_aux : ndarray
        A new matrix with rows representing the number of occurrences of each value
        for each row in the input matrix `qit`. The columns correspond to different
        values.

    Examples
    --------
    >>> qit = np.array([[1, 2, 2],
    ...                 [1, 3, 1],
    ...                 [2, 2, 3]])
    >>> result = get_term_clustering(qit)
    >>> print(result)
    [[1 2 0]
     [2 0 1]
     [0 2 1]]

    Notes
    -----
    The function calculates the number of occurrences of each value (from 1 to
    the maximum value in the input matrix `qit`) for each row and returns a matrix
    where rows represent rows of the input matrix `qit`, and columns represent
    different values.

    """
    max_value = int(np.max(qit))
    counts_matrix = np.zeros((qit.shape[0], max_value), dtype=int)

    for k in range(1, max_value + 1):
        counts_matrix[:, k - 1] = np.sum(qit == k, axis=1)

    return counts_matrix


def _real_matrix(data, name: str) -> np.ndarray:
    """Convert real observations to a float matrix without dropping imaginary parts."""
    if data is None:
        raise ValueError(f"{name} is required.")
    array = np.asarray(data)
    if np.iscomplexobj(array) or (
        array.dtype.kind == "O" and any(np.iscomplexobj(value) for value in array.flat)
    ):
        raise ValueError(f"{name} must contain real values.")
    matrix = _ensure_2d_array(array, np)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain finite values.")
    return matrix


def _validate_weights(weights, n_objectives):
    """Check that each candidate assigns one weight to each active objective."""
    if weights is None and n_objectives == 1:
        return np.ones((1, 1))

    weights = np.asarray(weights)
    if weights.ndim != 2 or weights.shape[0] != n_objectives or weights.shape[1] == 0:
        raise ValueError(
            f"weighing_matrix must have one row per objective ({n_objectives}) "
            "and at least one column."
        )
    weights = _real_matrix(weights, "weighing_matrix")
    if np.any(weights < 0) or np.any(np.all(weights == 0, axis=0)):
        raise ValueError(
            "weighing_matrix must contain non-negative weights with at least "
            "one positive weight per column."
        )
    return weights


def _static_points(x, y, n_inputs):
    """Collect the output and inputs at each operating point."""
    x = _real_matrix(x, "x_static")
    y = _real_matrix(y, "y_static")
    if y.size == 0:
        raise ValueError("At least one operating point is required.")
    if y.ndim != 2 or y.shape[1] != 1 or x.shape != (len(y), n_inputs):
        raise ValueError("Expected one output and one column per input at each point.")
    return np.column_stack((y, x))


def _monomial(points, powers):
    """Evaluate one term cluster at all operating points."""
    values = np.ones(len(points), dtype=points.dtype)
    for variable in np.flatnonzero(powers):
        values *= points[:, variable] ** int(powers[variable])
    return values


def _static_column(points, powers, gain):
    """Evaluate a monomial or its total derivatives along the input channels."""
    if gain is None:
        return _monomial(points, powers)

    derivatives = np.zeros_like(gain)
    for variable in np.flatnonzero(powers):
        reduced = powers.copy()
        reduced[variable] -= 1
        partial = int(powers[variable]) * _monomial(points, reduced)
        if variable == 0:
            derivatives += partial[:, None] * gain
        else:
            derivatives[:, variable - 1] += partial
    return derivatives.ravel()


def _evaluate_static_column(points, powers, gain):
    """Split a failing batch until exact arithmetic is needed for a single point."""
    try:
        return _static_column(points, powers, gain)
    except FloatingPointError:
        if len(points) == 1:
            exact = np.vectorize(Fraction, otypes=[object])
            exact_gain = None if gain is None else exact(gain)
            return _static_column(exact(points), powers, exact_gain).astype(float)

    middle = len(points) // 2
    halves = (slice(None, middle), slice(middle, None))
    return np.concatenate(
        [
            _evaluate_static_column(
                points[part], powers, None if gain is None else gain[part]
            )
            for part in halves
        ]
    )


def _static_information(points, mapping, gain=None):
    """Build the static or gain regressors and their least-squares products."""
    R, powers = mapping
    if gain is not None and gain.shape != points[:, 1:].shape:
        raise ValueError("Expected one gain per operating point and input.")

    rows = len(points) if gain is None else gain.size
    columns = np.empty((len(powers), rows))
    with np.errstate(over="raise", under="raise", invalid="raise"):
        for column, exponents in zip(columns, powers, strict=True):
            column[:] = _evaluate_static_column(points, exponents, gain)
    regressors = columns.T @ R
    target = points[:, :1] if gain is None else gain.reshape(-1, 1)
    return regressors, regressors.T @ regressors, regressors.T @ target


def get_cost_function(y: np.ndarray, psi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Calculate the cost function based on residuals.

    Parameters
    ----------
    y : ndarray of floats
        The target data used in the identification process.
    psi : ndarray of floats, shape (n_samples, n_parameters)
        The matrix of regressors.
    theta : ndarray of floats
        The parameter vector.

    Returns
    -------
    cost_function : float
        The calculated cost function value.

    Notes
    -----
    This method computes the cost function value based on the residuals between
    the target data (y) and the predicted values using the regressors (dynamic
    and static) and parameter vector (theta). It quantifies the error in the
    model's predictions.

    """
    residuals = y - psi.dot(theta)
    return residuals.T.dot(residuals)


class AILS:
    """Affine Information Least Squares (AILS) for NARMAX Parameter Estimation.

    AILS is a non-iterative multiobjective Least Squares technique used for finding
    Pareto-set solutions in NARMAX (Nonlinear AutoRegressive Moving Average with
    eXogenous inputs) model parameter estimation. This method is suitable for
    linear-in-the-parameter model structures.

    Two types of auxiliary information can be incorporated: static function and
    steady-state gain.

    Parameters
    ----------
    static_gain : bool, default=True
        Flag indicating the presence of data related to steady-state gain.
    static_function : bool, default=True
        Flag indicating the presence of data concerning static function.
    final_model : ndarray, default=[[0]]
        Model code representation.
    normalize : bool, default=True
        Scale each objective and the Euclidean norm by their respective maxima.
        An all-zero objective or norm remains zero.

    References
    ----------
    1. Nepomuceno, E. G., Takahashi, R. H. C., & Aguirre, L. A. (2007).
    "Multiobjective parameter estimation for nonlinear systems: Affine information and
    least-squares formulation."
    International Journal of Control, 80, 863-871.
    """

    def __init__(
        self,
        static_gain: bool = True,
        static_function: bool = True,
        final_model: np.ndarray = np.zeros((1, 1)),
        normalize: bool = True,
    ):
        self.n_inputs = np.max(final_model // 1000) - 1
        self.degree = np.shape(final_model)[1]
        self.max_lag = 1
        self.final_model = final_model
        self.static_gain = static_gain
        self.static_function = static_function
        self.normalize = normalize

    def build_linear_mapping(self) -> Tuple[np.ndarray, np.ndarray]:
        """Group regressors that become the same monomial at equilibrium.

        Returns
        -------
        R : ndarray of shape (n_clusters, n_parameters)
            Indicator matrix mapping model parameters to cluster coefficients.
        qit : ndarray of shape (n_clusters, n_inputs + 1)
            Monomial exponents for the output followed by each input.
        """
        factors = np.sort(self.final_model // 1000, axis=1)
        clusters, indices = np.unique(factors, axis=0, return_inverse=True)
        R = (np.arange(len(clusters))[:, None] == indices.reshape(-1)).astype(int)
        return R, get_term_clustering(clusters)

    def build_static_function_information(
        self, x_static: np.ndarray, y_static: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the static regressors at supplied operating points.

        Parameters
        ----------
        x_static : array-like, shape (n_points, n_inputs)
            Constant inputs. A vector is accepted for a single input.
        y_static : array-like, shape (n_points,) or (n_points, 1)
            Output at each operating point.

        Returns
        -------
        QR : ndarray of shape (n_points, n_parameters)
            Values of the model regressors at the supplied points.
        static_covariance : ndarray of shape (n_parameters, n_parameters)
            Gram matrix of the static regressors.
        static_response : ndarray of shape (n_parameters, 1)
            Product of the transposed regressors and the static output.
        """
        points = _static_points(x_static, y_static, self.n_inputs)
        return _static_information(points, self.build_linear_mapping())

    def build_static_gain_information(
        self, x_static: np.ndarray, y_static: np.ndarray, gain: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build affine constraints on the incremental gain at supplied points.

        Parameters
        ----------
        x_static : array-like, shape (n_points, n_inputs)
            Constant inputs at each operating point.
        y_static : array-like, shape (n_points,) or (n_points, 1)
            Output at each operating point.
        gain : array-like, shape (n_points, n_inputs)
            Reference partial derivative of the output with respect to each input,
            holding the other inputs fixed. A vector is accepted for a single input.

        Returns
        -------
        HR : ndarray of shape (n_points * n_inputs, n_parameters)
            Affine regressors ordered by point, then input. Each row represents
            the total derivative along that input using the supplied reference gain.
        gain_covariance : ndarray of shape (n_parameters, n_parameters)
            Gram matrix of the affine regressors.
        gain_response : ndarray of shape (n_parameters, 1)
            Product of the transposed regressors and the reference gains.
        """
        points = _static_points(x_static, y_static, self.n_inputs)
        gain = _real_matrix(gain, "gain")
        return _static_information(points, self.build_linear_mapping(), gain)

    def build_system_data(
        self,
        y: np.ndarray,
        static_gain: np.ndarray,
        static_function: np.ndarray,
    ) -> List[np.ndarray]:
        """Construct a list of output data components for the NARMAX system.

        Parameters
        ----------
        y : ndarray of floats
            The target data used in the identification process.
        static_gain : ndarray of floats
            Static gain output data.
        static_function : ndarray of floats
            Static function output data.

        Returns
        -------
        system_data : list of ndarrays
            A list containing data components, including the target data (y),
            static gain data (if present), and static function data (if present).

        """
        data = [y]
        if self.static_gain:
            data.append(static_gain)
        if self.static_function:
            data.append(static_function)
        return data

    def build_affine_data(
        self, psi: np.ndarray, HR: np.ndarray, QR: np.ndarray
    ) -> List[np.ndarray]:
        """Construct a list of affine data components for NARMAX modeling.

        Parameters
        ----------
        psi : ndarray of shape (n_samples - max_lag, n_parameters)
            The matrix of dynamic regressors.
        HR : ndarray of floats, shape (n_samples_static_gain, n_parameters)
            The matrix of static gain regressors.
        QR : ndarray of floats, shape (n_samples_static_function, n_parameters)
            The matrix of static function regressors.

        Returns
        -------
        affine_data : list of ndarrays
            A list containing affine data components, including the matrix of static
            regressors (psi), static gain regressors (if present), and static function
            regressors (if present).

        """
        data = [psi]
        if self.static_gain:
            data.append(HR)
        if self.static_function:
            data.append(QR)
        return data

    def build_psi(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Build dynamic regressors and align `final_model` with their columns.

        Parameters
        ----------
        X : ndarray of floats
            The input data to be used in the training process.
        y : ndarray of floats
            The output data to be used in the training process.

        Returns
        -------
        psi : ndarray of shape (n_samples - max_lag, n_parameters)
            The matrix of dynamic regressors.

        Raises
        ------
        ValueError
            If inputs or outputs are invalid, no samples remain after lagging,
            or a requested term is missing or duplicated.

        """
        psi, _ = self._build_dynamic_data(X, y)
        return psi

    def _build_dynamic_data(self, X, y) -> Tuple[np.ndarray, np.ndarray]:
        """Build the regressors and align the response with the lagged samples."""
        xp = get_namespace(X, y)
        _require_numpy_namespace(xp, feature="AILS", dependency="SciPy")
        X = _real_matrix(X, "X")
        y = _real_matrix(y, "y")
        if X.ndim != 2 or X.shape[1] != self.n_inputs:
            raise ValueError(f"Expected {self.n_inputs} input columns in X.")
        if y.ndim != 2 or y.shape[1] != 1:
            raise ValueError("Expected one output per sample in y.")
        check_length(X, y)

        xlag_code = list_input_regressor_code(self.final_model)
        ylag_code = list_output_regressor_code(self.final_model)
        xlag = get_lag_from_regressor_code(xlag_code)
        ylag = get_lag_from_regressor_code(ylag_code)
        max_lag = max(xlag, ylag)
        if len(y) <= max_lag:
            raise ValueError(f"The number of samples must exceed max_lag ({max_lag}).")
        if self.n_inputs != 1:
            xlag = self.n_inputs * [list(range(1, max_lag + 1))]

        basis_function = Polynomial(degree=self.degree)
        regressor_code = RegressorDictionary(
            xlag=xlag, ylag=ylag, basis_function=basis_function
        ).regressor_space(self.n_inputs)
        # The expanded lag space lists each monomial's factors in descending order.
        model_code = np.sort(self.final_model, axis=1)[:, ::-1]
        pivv = get_index_from_regressor_code(regressor_code, model_code)
        if pivv.size != len(model_code):
            raise ValueError(
                "Each row of final_model must match a distinct polynomial regressor."
            )

        lagged_data = build_input_output_matrix(x=X, y=y, xlag=xlag, ylag=ylag)

        psi = basis_function.fit(
            lagged_data,
            max_lag=max_lag,
            ylag=ylag,
            xlag=xlag,
            predefined_regressors=pivv,
        )
        self.final_model = regressor_code[pivv]
        self.max_lag = max_lag
        return psi, y[max_lag:]

    def estimate(
        self,
        y_static: Optional[np.ndarray] = None,
        X_static: Optional[np.ndarray] = None,
        gain: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        weighing_matrix: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int64]:
        """Estimate the parameters via multi-objective techniques.

        Parameters
        ----------
        y_static : array-like of shape (n_points,) or (n_points, 1)
            Output at each operating point. Both ``y_static`` and ``X_static`` are
            required when either static objective is enabled.
        X_static : array-like of shape (n_points, n_inputs)
            Constant inputs. A vector is accepted for a single input.
        gain : array-like of shape (n_points, n_inputs)
            Reference partial gains, required when ``static_gain=True``.
        y : array-like of shape (n_samples,) or (n_samples, 1)
            The target data used in the identification process.
        X : ndarray of shape (n_samples, n_inputs)
            Dynamic input data.
        weighing_matrix : ndarray of shape (n_objectives, n_candidates)
            Each column must contain non-negative weights with at least one
            positive weight. Rows correspond to dynamic data, static function
            and static gain, omitting disabled objectives.
            For dynamic data alone, the default is a single unit weight.

        Returns
        -------
        J : ndarray of shape (n_objectives, n_candidates)
            Costs in the order dynamic data, static gain and static function,
            omitting disabled objectives. With both static objectives enabled,
            the last two rows are reversed relative to ``weighing_matrix``.
        euclidean_norm : ndarray of shape (n_candidates,)
            Euclidean norm of each cost vector, computed before normalization.
        theta : ndarray of shape (n_candidates, n_parameters)
            Estimated parameters for each set of weights.
        HR : ndarray
            Gain regressors evaluated with the supplied reference gains.
        QR : ndarray
            Static regressors evaluated at the supplied operating points.
        position : int
            Index of the candidate with the smallest Euclidean norm.

        Raises
        ------
        ValueError
            If required data are missing, complex or non-finite, the input channels
            do not match the model, no observations remain after lagging, or the
            weights do not match the enabled objectives.

        """
        psi, y = self._build_dynamic_data(X, y)
        HR, QR = np.zeros((1, 1)), np.zeros((1, 1))
        dynamic_covariance = psi.T @ psi
        dynamic_response = psi.T @ y

        if self.static_function or self.static_gain:
            points = _static_points(X_static, y_static, self.n_inputs)
            mapping = self.build_linear_mapping()
            y_static = points[:, :1]
        if self.static_function:
            QR, static_covariance, static_response = _static_information(
                points, mapping
            )
        if self.static_gain:
            gain = _real_matrix(gain, "gain")
            HR, gain_covariance, gain_response = _static_information(
                points, mapping, gain
            )
            gain = gain.reshape(-1, 1)

        targets = self.build_system_data(y, gain, y_static)
        regressors = self.build_affine_data(psi, HR, QR)
        weighing_matrix = _validate_weights(weighing_matrix, len(targets))
        n_candidates = weighing_matrix.shape[1]
        J = np.empty((len(targets), n_candidates))
        theta = np.empty((n_candidates, psi.shape[1]))
        for i, weights in enumerate(weighing_matrix.T):
            covariance = weights[0] * dynamic_covariance
            response = weights[0] * dynamic_response
            if self.static_function:
                covariance += weights[1] * static_covariance
                response += weights[1] * static_response
            if self.static_gain:
                covariance += weights[-1] * gain_covariance
                response += weights[-1] * gain_response

            parameters = np.linalg.lstsq(covariance, response, rcond=None)[0]
            theta[i] = parameters.ravel()
            for j, (target, matrix) in enumerate(zip(targets, regressors, strict=True)):
                J[j, i] = get_cost_function(target, matrix, parameters).item()

        euclidean_norm = np.hypot.reduce(J, axis=0)
        if self.normalize is True:
            maxima = np.max(J, axis=1, keepdims=True)
            np.divide(J, maxima, out=J, where=maxima != 0)
            max_norm = np.max(euclidean_norm)
            if max_norm != 0:
                euclidean_norm /= max_norm

        position = np.argmin(euclidean_norm)
        return (
            J,
            euclidean_norm,
            theta,
            HR,
            QR,
            position,
        )
