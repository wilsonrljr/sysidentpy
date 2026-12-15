"""Build Polynomial NARMAX Models using the Multiobjective Error Reduction Ratio."""

# Author:
#           Samir Angelo Milani Martins <milani.martins@gmail.com>
# License: BSD 3 clause

import numpy as np
from .._lib._array_api import _require_numpy_namespace, get_namespace
from ..basis_function import Polynomial
from ..parameter_estimation.estimators import LeastSquares
from ..utils.check_arrays import num_features
from ..utils.information_matrix import build_lagged_matrix
from .ofr_base import OFRBase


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
        With weights=(1, 0), MERR is equivalent to FROLS when using the same model and estimator settings.
    estimator : estimator object, default=LeastSquares()
        Estimator used on dynamic data.
    basis_function : Polynomial, default=Polynomial()
        Only polynomial basis functions are supported.

    Other parameters follow FROLS.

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
        weights: tuple = (0.5, 0.5),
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
        values = np.asarray(weights, dtype=np.float64).ravel()
        if values.shape != (2,):
            raise ValueError(
                "weights must contain exactly two values (dynamic, static). "
                f"Got {len(values)} values."
            )
        if not np.all(np.isfinite(values)) or np.any(values < 0):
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

        All four signals must have the same number of samples. Static sample
        order matters because the signals are combined elementwise.

        Set include_initial_samples=True to retain the zero-padded initial
        rows in the final parameter estimation. Selection and information
        criteria still exclude the first max_lag samples.
        """
        _require_numpy_namespace(
            get_namespace(X, y),
            feature="MERR",
            dependency="NumPy operations for signal combination and orthogonalization",
        )
        if y is None:
            raise ValueError("y cannot be None")
        if X_static is None or y_static is None:
            raise ValueError(
                "MERR requires X_static and y_static, the static curve data."
            )
        if X is None or num_features(X) != 1:
            raise ValueError("MERR supports a single input (SISO) only.")
        if not isinstance(self.basis_function, Polynomial):
            raise ValueError("MERR supports only the Polynomial basis function.")
        X_static = np.asarray(X_static, dtype=np.float64).reshape(-1, 1)
        y_static = np.asarray(y_static, dtype=np.float64).reshape(-1, 1)
        if not len(X) == len(y) == len(X_static) == len(y_static):
            raise ValueError(
                "Dynamic and static data must have the same number of samples."
            )

        wd, ws = self.weights
        self._mixed_data = None
        if ws != 0:
            X_m, y_m = wd * X + ws * X_static, wd * y + ws * y_static
            lagged = build_lagged_matrix(X_m, y_m, self.xlag, self.ylag, self.model_type)
            psi_m = self.basis_function.fit(
                lagged, self._get_max_lag(), self.ylag, self.xlag, self.model_type
            )
            self._mixed_data = (psi_m, y_m)

        super().fit(X=X, y=y)
        if include_initial_samples:
            lagged = build_lagged_matrix(X, y, self.xlag, self.ylag, self.model_type)
            psi = self.basis_function.fit(
                lagged, 0, self.ylag, self.xlag, self.model_type
            )[:, self.pivv]
            self.theta = self.estimator.optimize(psi, y)
            if self.estimator.unbiased:
                self.theta = self.estimator.unbiased_estimator(
                    psi,
                    y,
                    self.theta,
                    self.elag,
                    0,
                    self.estimator,
                    self.basis_function,
                    self.estimator.uiter,
                )
        return self
