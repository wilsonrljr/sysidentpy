import numpy as np


def get_index_from_regressor_code(
    regressor_code: np.ndarray, model_code: np.ndarray
) -> np.ndarray:
    """Find rows of the regressor space that occur in the model code.

    Parameters
    ----------
    regressor_code : ndarray of int
        Matrix codification of all possible regressors.
    model_code : ndarray of int
        Model defined by the user to simulate.

    Returns
    -------
    model_index : ndarray of int
        Matching indices in regressor-space order.

    """
    regressor_code = np.asarray(regressor_code)
    model_code = np.atleast_2d(model_code)
    if regressor_code.ndim != 2 or model_code.shape[1:] != regressor_code.shape[1:]:
        raise ValueError(
            "Regressor and model codes must have the same number of columns."
        )
    if regressor_code.dtype.kind not in "biu" or model_code.dtype.kind not in "biu":
        raise TypeError("Regressor and model codes must be integers.")
    if (
        np.any(regressor_code < 0)
        or np.any(model_code < 0)
        or np.any(model_code > regressor_code.max(axis=0))
    ):
        raise ValueError("Regressor code outside the bounds of the regressor space.")

    terms = {tuple(row) for row in model_code}
    return np.fromiter(
        (i for i, row in enumerate(regressor_code) if tuple(row) in terms),
        dtype=np.intp,
    )


def list_output_regressor_code(model_code: np.ndarray) -> np.ndarray:
    """Create a flattened array of output regressors.

    Parameters
    ----------
    model_code : ndarray of int
        Model defined by the user to simulate.

    Returns
    -------
    regressor_code : ndarray of int
        Flattened list of output regressors.

    """
    regressor_code = [code for code in model_code.ravel() if code // 1000 == 1]

    return np.asarray(regressor_code)


def list_input_regressor_code(model_code: np.ndarray) -> np.ndarray:
    """Create a flattened array of input regressors.

    Parameters
    ----------
    model_code : ndarray of int
        Model defined by the user to simulate.

    Returns
    -------
    regressor_code : ndarray of int
        Flattened list of output regressors.

    """
    regressor_code = [code for code in model_code.ravel() if code // 1000 >= 2]
    return np.asarray(regressor_code)
