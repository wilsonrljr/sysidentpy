"""Build Polynomial NARMAX Models using the Multiobjective Error Reduction Ratio."""

# Author:
#           Samir Angelo Milani Martins <milani.martins@gmail.com>
# License: BSD 3 clause

import numpy as np

from .._lib._array_api import _require_numpy_namespace, get_namespace
from ..basis_function import Polynomial
from ..parameter_estimation.estimators import LeastSquares
from ..utils.information_matrix import _real_matrix, build_lagged_matrix
from .ofr_base import OFRBase


def _signal_column(data: np.ndarray, name: str) -> np.ndarray:
    """Return a single input or output signal as a column."""
    _require_numpy_namespace(
        get_namespace(data),
        feature="MERR",
        dependency="NumPy operations for signal combination and orthogonalization",
    )
    signal = _real_matrix(data, name)
    if signal.ndim != 2 or signal.shape[1] != 1:
        raise ValueError(f"{name} must have one column for a SISO model.")
    return signal


class MERR(OFRBase):
    """Multiobjective Error Reduction Ratio for NARMAX structure selection.

    Combine dynamic and static signals before constructing the polynomial
    regressors, then apply ERR. Parameter estimation and information criteria evaluation
    use dynamic data only. Both sources must have the same number of samples. Only
    single-input NARMAX models are supported.

    Parameters
    ----------
    weights : tuple of floats, default=(0.5, 0.5)
        Non-negative dynamic and static weights summing to one.
        With weights=(1, 0) and include_initial_samples=False, MERR is
        equivalent to FROLS with the same model and estimator settings.
    estimator : estimator object, default=LeastSquares()
        Estimator used on dynamic data.
    basis_function : Polynomial, default=Polynomial()
        Only polynomial basis functions are supported.

    Notes
    -----
    Other parameters follow FROLS.

    With a positive static weight, ``fit`` releases the combined regressor
    matrix to save memory. Subsequent calls to ``run_mss_algorithm`` or
    ``information_criterion`` raise ``ValueError``. Use ``model.info_values``
    when ``order_selection=True`` or call ``fit`` again to repeat selection.

    Examples
    --------
    >>> import numpy as np
    >>> from sysidentpy.model_structure_selection import MERR
    >>> from sysidentpy.utils.generate_data import get_siso_data
    >>> x, _, y, _ = get_siso_data(n=1000, train_percentage=90)
    >>> u = np.linspace(-1, 1, len(y)).reshape(-1, 1)
    >>> y_static = 0.9 * u / (0.8 - 0.1 * u)
    >>> model = MERR(weights=(0.5, 0.5), order_selection=False, n_terms=3)
    >>> model = model.fit(X=x, y=y, X_static=u, y_static=y_static)

    References
    ----------
    Martins, S. A. M. (2012). Application of multi-objective optimization to
    polynomial NARMAX model structure detection (English translation of title).
    Federal University of São João del-Rei.
    https://www.ufsj.edu.br/portal2-repositorio/File/ppgel/018-2012-03-09-DissertacaoSamir.pdf
    """

    def __init__(
        self,
        *,
        weights: tuple[float, float] = (0.5, 0.5),
        ylag: int | list = 2,
        xlag: int | list = 2,
        elag: int | list = 2,
        order_selection: bool = True,
        info_criteria: str = "aic",
        n_terms: int | None = None,
        n_info_values: int = 15,
        estimator=LeastSquares(),
        basis_function: Polynomial = Polynomial(),
        eps: np.float64 = np.finfo(np.float64).eps,
        alpha: float = 0,
        err_tol: float | None = None,
        apress_lambda: float = 1.0,
    ):
        values = _real_matrix(weights, "weights").ravel()
        if values.shape != (2,):
            raise ValueError(
                "weights must contain exactly two values (dynamic, static). "
                f"Got {len(values)} values."
            )
        if np.any(values < 0):
            raise ValueError(f"weights must be finite and non-negative. Got {weights}.")
        if not np.isclose(values.sum(), 1.0):
            raise ValueError(f"weights must sum to one. Got {weights}.")
        self.weights = tuple(values.tolist())
        super().__init__(
            ylag=ylag,
            xlag=xlag,
            elag=elag,
            order_selection=order_selection,
            info_criteria=info_criteria,
            n_terms=n_terms,
            n_info_values=n_info_values,
            estimator=estimator,
            basis_function=basis_function,
            model_type="NARMAX",
            eps=eps,
            alpha=alpha,
            err_tol=err_tol,
            apress_lambda=apress_lambda,
        )
        self._mixed_data = None

    def run_mss_algorithm(
        self, psi: np.ndarray, y: np.ndarray, process_term_number: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select terms from the combined signals and return dynamic regressors."""
        if self.weights[1] == 0:
            return self.error_reduction_ratio(psi, y, process_term_number)

        if self._mixed_data is None:
            raise ValueError("Use fit with dynamic and static data for MERR selection.")
        psi_m, y_m = self._mixed_data
        err, piv, _ = self.error_reduction_ratio(psi_m, y_m, process_term_number)
        return err, piv, psi[:, piv]

    def fit(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        X_static: np.ndarray,
        y_static: np.ndarray,
        include_initial_samples: bool = False,
    ):
        """Fit MERR using dynamic and static data.

        Static sample order matters because the signals are combined elementwise.

        Parameters
        ----------
        X, y : ndarray of shape (n_samples,) or (n_samples, 1)
            Dynamic input and output. Pass both as column vectors to ``predict``.
        X_static, y_static : ndarray of shape (n_samples,) or (n_samples, 1)
            Input and output on the static curve.
        include_initial_samples : bool, default=False
            Include zero-padded initial rows in the final parameter estimation.
            Selection and information criteria always exclude these rows.

        Returns
        -------
        self : MERR
            Fitted model.
        """
        if not isinstance(self.basis_function, Polynomial):
            raise ValueError("MERR supports only the Polynomial basis function.")

        X = _signal_column(X, "X")
        y = _signal_column(y, "y")
        X_static = _signal_column(X_static, "X_static")
        y_static = _signal_column(y_static, "y_static")
        if not len(X) == len(y) == len(X_static) == len(y_static):
            raise ValueError("All signals must have the same number of samples.")
        max_lag = self._get_max_lag()
        if len(y) <= max_lag:
            raise ValueError("The number of samples must exceed max_lag.")

        wd, ws = self.weights
        if ws != 0:
            X_m, y_m = wd * X + ws * X_static, wd * y + ws * y_static
            lagged = build_lagged_matrix(
                X_m, y_m, self.xlag, self.ylag, self.model_type
            )
            psi_m = self.basis_function.fit(
                lagged, max_lag, self.ylag, self.xlag, self.model_type
            )
            self._mixed_data = (psi_m, y_m)

        try:
            return self._fit(X, y, include_initial_samples=include_initial_samples)
        finally:
            self._mixed_data = None
