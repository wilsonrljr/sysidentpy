"""Fixed points and local linearization of discrete polynomial models."""

# License: BSD 3 clause

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from sysidentpy._lib._array_api import _to_numpy, is_array_api_obj
from sysidentpy.basis_function import Bilinear, Polynomial

from ._polynomial import (
    Interval,
    RationalPolynomial,
    SturmSequence,
    _evaluate,
    _interval_disk,
    _interval_evaluate,
    _isolate_roots,
    _multiplicities,
    _reduce_at_root,
    _refine_interval,
    _sturm_sequence,
    _trim_trailing_zeros,
)

# Binary64 rounds half its smallest subnormal to zero (ties to even).
_HALF_MIN_SUBNORMAL = Fraction(1, 2**1075)


@dataclass(frozen=True)
class Equilibria:
    """Real fixed points at specified constant inputs.

    Attributes
    ----------
    values : ndarray of shape (n_equilibria,)
        Sorted float64 approximations of distinct real roots.
    multiplicities : ndarray of shape (n_equilibria,)
        Algebraic multiplicity of each root, not the number of branches visited.
    intervals : tuple of pairs of Fraction
        Exact rational enclosures (left, right], or exact singleton roots.
        These retain information lost by rounding ``values``.
    status : str
        ``'finite'``, ``'empty'`` or ``'continuum'``. The latter means all real
        outputs are fixed points. Both empty and continuum have empty arrays.
    """

    values: np.ndarray
    multiplicities: np.ndarray
    intervals: tuple[Interval, ...]
    status: str


@dataclass(frozen=True)
class Linearization:
    r"""Local difference equation at a fixed point with constant inputs.

    Perturbations satisfy ``dy[k] = sum(a[j-1]*dy[k-j]) +
    sum(b[i,j-1]*du[i,k-j])``. Derivatives retain each individual lag.

    Attributes
    ----------
    equilibrium : float
        Approximation of the selected equilibrium. Internal rational enclosures
        preserve its identity for subsequent stability classification.
    input_value : ndarray of shape (n_inputs,)
        Constant inputs, empty for NAR models.
    output_coefficients : ndarray of shape (n_output_lags,)
        Derivatives by output lag starting at lag 1, with zeros for missing lags.
    input_coefficients : ndarray of shape (n_inputs, n_input_lags)
        Derivatives by input and lag starting at input 1 and lag 1.
    state_matrix : ndarray of shape (n_output_lags, n_output_lags)
        Output companion matrix. Input delay states are not included.
    poles : ndarray of shape (n_output_lags,)
        Numerical eigenvalues, potentially inaccurate at repeated poles.
    spectral_radius : float
        Largest numerical pole modulus, zero without output recursion.
        Use ``classify_stability`` for a conclusion at the true equilibrium.

    Notes
    -----
    Returned arrays are NumPy CPU diagnostics, not certification inputs.
    Changing them does not change the stored exact model used for classification.
    """

    equilibrium: float
    input_value: np.ndarray
    output_coefficients: np.ndarray
    input_coefficients: np.ndarray
    state_matrix: np.ndarray
    poles: np.ndarray
    spectral_radius: float
    _equation: tuple[Fraction, ...] = field(repr=False)
    _interval: Interval = field(repr=False)
    _output_polynomials: tuple[tuple[Fraction, ...], ...] = field(repr=False)


@dataclass(frozen=True)
class Stability:
    """Local deterministic stability result for fixed exogenous inputs.

    Attributes
    ----------
    status : str
        ``'asymptotically_stable'``, ``'unstable'``, ``'inconclusive'`` or
        ``'no_output_dynamics'``. Stability of an entire continuum, a forced
        orbit or the physical system is not inferred.
    reason : str
        Explanation of the disk test or the reason for an inconclusive result.
    tol : float
        Width of the conservative band around the unit circle.
    """

    status: str
    reason: str
    tol: float


def _real_array(value: ArrayLike, name: str) -> np.ndarray:
    """Copy finite real values to NumPy for polynomial and eigenvalue analysis."""
    if is_array_api_obj(value):
        value = _to_numpy(value)
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values.")
    if not isinstance(value, np.ndarray) and not np.isscalar(value):
        # Preserve sequence elements before NumPy promotes them to a common dtype.
        array = np.asarray(value, dtype=object)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        converted = array.astype(np.float64, copy=True)
    if not np.all(np.isfinite(converted)):
        raise ValueError(f"{name} must contain finite float64 values.")
    if array.dtype.kind == "f" and array.dtype.itemsize <= converted.dtype.itemsize:
        return converted
    for source, result in zip(array.flat, converted.flat, strict=True):
        if np.asarray(source).item() != float(result):
            raise ValueError(f"{name} must be exactly representable in float64.")
    return converted


def _validate_tolerance(tol: float) -> float:
    """Return a scalar tolerance smaller than the unit-circle radius."""
    value = _real_array(tol, "tol")
    if value.ndim != 0 or not 0 < float(value) < 1:
        raise ValueError("tol must be a scalar strictly between 0 and 1.")
    return float(value)


def _model_terms(
    model: Any, input_value: ArrayLike | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read canonical monomial codes and their paired coefficients."""
    if type(getattr(model, "basis_function", None)) not in (Polynomial, Bilinear):
        raise NotImplementedError(
            "Model analysis requires a Polynomial or Bilinear basis with canonical "
            "monomial codes. Other bases and custom subclasses are not supported."
        )
    model_type = getattr(model, "model_type", None)
    if model_type not in ("NARMAX", "NAR", "NFIR"):
        raise ValueError("model_type must be NARMAX, NAR or NFIR.")
    if (
        getattr(model, "theta", None) is None
        or getattr(model, "final_model", None) is None
    ):
        raise ValueError("The model must have fitted theta and final_model attributes.")

    codes = (
        _to_numpy(model.final_model)
        if is_array_api_obj(model.final_model)
        else np.asarray(model.final_model)
    )
    if (
        codes.ndim != 2
        or 0 in codes.shape
        or codes.dtype.kind not in "iu"
        or np.any(codes < 0)
        or np.any(codes > np.iinfo(np.int64).max)
    ):
        raise ValueError(
            "final_model must be a nonempty matrix of non-negative integer codes."
        )
    codes = codes.astype(np.int64, copy=True)
    groups, lags = codes // 1000, codes % 1000
    if np.any((codes != 0) & ((groups == 0) | (lags == 0))):
        raise ValueError("Regressor codes must use positive lags from 1 to 999.")
    if model_type == "NAR" and np.any(groups > 1):
        raise ValueError("A NAR model cannot contain input regressors.")
    if model_type == "NFIR" and np.any(groups == 1):
        raise ValueError("An NFIR model cannot contain output regressors.")
    coefficients = _real_array(model.theta, "theta")
    if coefficients.shape not in ((len(codes),), (len(codes), 1)):
        raise ValueError("theta must have one coefficient per row of final_model.")

    inputs = _constant_inputs(model, max(0, int(np.max(groups)) - 1), input_value)
    return codes, coefficients.reshape(-1), inputs


def _constant_inputs(
    model: Any, required_inputs: int, input_value: ArrayLike | None
) -> np.ndarray:
    """Validate the constant operating inputs in model channel order."""
    n_inputs = 0 if model.model_type == "NAR" else getattr(model, "n_inputs", None)
    if n_inputs is None:
        n_inputs = required_inputs
    if (
        isinstance(n_inputs, (bool, np.bool_))
        or not isinstance(n_inputs, Integral)
        or n_inputs < required_inputs
    ):
        raise ValueError("model.n_inputs must cover all input codes in final_model.")
    if input_value is None:
        if n_inputs:
            raise ValueError(
                "input_value must specify the constant value of each input."
            )
        return np.empty(0)
    inputs = _real_array(input_value, "input_value")
    if inputs.ndim == 0 and n_inputs == 1:
        inputs = inputs.reshape(1)
    if inputs.shape != (n_inputs,):
        raise ValueError(f"input_value must have shape ({n_inputs},).")
    return inputs


def _equilibrium_polynomial(
    codes: np.ndarray, coefficients: np.ndarray, inputs: np.ndarray
) -> RationalPolynomial:
    """Form f(y, u) - y exactly for the stored float64 model and input values."""
    output_powers = np.sum(codes // 1000 == 1, axis=1)
    equation = [Fraction(0)] * max(2, int(np.max(output_powers)) + 1)
    for row, coefficient, power in zip(codes, coefficients, output_powers, strict=True):
        term = Fraction(float(coefficient))
        for code in row[row >= 2000]:
            term *= Fraction(float(inputs[code // 1000 - 2]))
        equation[power] += term
    equation[1] -= 1
    _trim_trailing_zeros(equation)
    return equation


def equilibrium_polynomial(
    model: Any, *, input_value: ArrayLike | None = None
) -> tuple[Fraction, ...]:
    r"""Return the exact ascending coefficients of F(y, u) - y.

    Parameters
    ----------
    model : fitted SysIdentPy model
        Polynomial or Bilinear prediction equation with ``theta`` and
        ``final_model``. NAR, NARMAX and NFIR representations are supported.
        The deterministic equation is analyzed, with noise set to zero.
    input_value : float or array-like of shape (n_inputs,), optional
        Constant inputs in model order; a scalar is accepted for one input.
        Omit for NAR. Derived input channels must be supplied explicitly.

    Returns
    -------
    coefficients : tuple of Fraction
        Exact binary rational coefficients in ascending powers of y.
        Trailing exact zeros are removed. An empty tuple denotes a continuum;
        a nonzero constant denotes no equilibrium. No small terms are trimmed.

    Raises
    ------
    ValueError
        If the model, its coefficients or its input values are invalid.
    NotImplementedError
        If the basis does not use supported canonical monomial codes.

    Notes
    -----
    Arrays are copied to CPU float64 without changing the fitted model.
    Values that lose precision in this conversion raise ValueError. Exact
    arithmetic describes stored values, not statistical parameter uncertainty.
    """
    codes, coefficients, inputs = _model_terms(model, input_value)
    return tuple(_equilibrium_polynomial(codes, coefficients, inputs))


def find_equilibria(model: Any, *, input_value: ArrayLike | None = None) -> Equilibria:
    r"""Isolate every real equilibrium of the stored polynomial model.

    Parameters
    ----------
    model : fitted SysIdentPy model
        Polynomial or Bilinear deterministic model, as in
        ``equilibrium_polynomial``. Each output lag is replaced by y.
    input_value : float or array-like of shape (n_inputs,), optional
        Constant values for all input channels, including derived channels.

    Returns
    -------
    result : Equilibria
        Root values, exact enclosures, multiplicities and the kind of solution
        set. Repeated roots appear once. A continuum is an explicit result.

    Raises
    ------
    ValueError
        If inputs are invalid, a root overflows or underflows float64, or
        distinct roots cannot be represented separately as float64 values.
    NotImplementedError
        If the basis is unsupported.
    RuntimeError
        If exact root isolation exceeds 20,000 subdivisions.

    Notes
    -----
    Linear equations are solved exactly by rational division. For higher degrees,
    Sturm counts isolate real roots without merging nearby values.
    Rational arithmetic may be expensive for large degrees or
    ill-scaled equations. Roots outside the identification domain are possible.
    A constant-input equilibrium is not a periodically forced trajectory.

    References
    ----------
    .. [1] Aguirre, L. A. and Mendes, E. M. A. M. (1996). Global nonlinear
       polynomial models: Structure, term clusters and fixed points.
       https://doi.org/10.1142/S0218127496000059
    .. [2] Reitwiesner, G. W. (1974). Integer arithmetic determination of
       polynomial real roots. Journal of Research of the NBS, 78B, 39-43.
       https://nvlpubs.nist.gov/nistpubs/jres/78B/jresv78Bn1p39_A1b.pdf

    """
    equation = equilibrium_polynomial(model, input_value=input_value)
    values, intervals, _ = _isolate_roots(equation)
    multiplicities = _multiplicities(equation, intervals)
    status = "continuum" if not equation else ("finite" if len(values) else "empty")
    return Equilibria(values, multiplicities, intervals, status)


def _derivative_polynomials(
    codes: np.ndarray, coefficients: np.ndarray, inputs: np.ndarray
) -> tuple[list[RationalPolynomial], list[list[RationalPolynomial]]]:
    """Differentiate individual lags, then substitute the equilibrium variable."""
    groups, lags = codes // 1000, codes % 1000
    output_lag = int(np.max(lags[groups == 1], initial=0))
    input_lag = int(np.max(lags[groups > 1], initial=0))
    width = codes.shape[1] + 1
    output = [[Fraction(0)] * width for _ in range(output_lag)]
    exogenous = [[[Fraction(0)] * width for _ in range(input_lag)] for _ in inputs]
    for row, coefficient in zip(codes, coefficients, strict=True):
        factors = row[row != 0]
        for index, code in enumerate(factors):
            term, power = Fraction(float(coefficient)), 0
            for other, factor in enumerate(factors):
                if other == index:
                    continue
                if factor // 1000 == 1:
                    power += 1
                else:
                    term *= Fraction(float(inputs[factor // 1000 - 2]))
            group, lag = divmod(int(code), 1000)
            target = output[lag - 1] if group == 1 else exogenous[group - 2][lag - 1]
            target[power] += term
    for polynomial in output + [p for channel in exogenous for p in channel]:
        _trim_trailing_zeros(polynomial)
    return output, exogenous


def _select_interval(
    equation: Sequence[Fraction], value: float, equilibrium_tol: float
) -> tuple[Interval, SturmSequence, float]:
    """Accept an exact root, a returned float, or a unique nearby candidate."""
    supplied = Fraction(value)
    if _evaluate(equation, supplied) == 0:
        return (supplied, supplied), (), value
    roots, intervals, sequence = _isolate_roots(equation)
    matches = [i for i, root in enumerate(roots) if root == value]
    if not matches:
        tolerance = Fraction(equilibrium_tol) * (1 + abs(supplied))
        matches = [
            i
            for i, root in enumerate(roots)
            if abs(Fraction(float(root)) - supplied) <= tolerance
        ]
    if not matches:
        raise ValueError(
            "The supplied output is not an equilibrium at these input values."
        )
    if len(matches) > 1:
        raise ValueError(
            "Multiple equilibria match equilibrium_tol. Select an output from "
            "find_equilibria or reduce equilibrium_tol."
        )
    index = matches[0]
    return intervals[index], sequence, float(roots[index])


def _underflow_resolved(low: Fraction, high: Fraction) -> bool:
    """Decide whether an enclosure excludes underflow or needs refinement."""
    if low == high:
        # Singleton values are converted exactly by _float_coefficients.
        return True
    if -_HALF_MIN_SUBNORMAL <= low and high <= _HALF_MIN_SUBNORMAL:
        # Exact zeros at the selected root have already been reduced to constants.
        raise ValueError("A nonzero linearization coefficient underflows float64.")
    return high < -_HALF_MIN_SUBNORMAL or low > _HALF_MIN_SUBNORMAL


def _refine_derivatives(
    polynomials: Sequence[RationalPolynomial],
    interval: Interval,
    sequence: SturmSequence,
) -> Interval:
    """Refine until each derivative enclosure resolves accuracy and underflow."""
    refinements = 0
    while interval[0] != interval[1]:
        bounds = [_interval_evaluate(p, interval) for p in polynomials]
        accurate = all(
            (b - a) * 10**14 <= max(Fraction(1), abs((a + b) / 2)) for a, b in bounds
        )
        # Only the accuracy check is bounded. Resolving underflow may take longer.
        if accurate and all(_underflow_resolved(a, b) for a, b in bounds):
            break
        if not accurate and refinements >= 128:
            raise RuntimeError(
                "Derivative evaluation exceeded its root-refinement limit."
            )
        interval = _refine_interval(sequence, interval)
        refinements += 1
    return interval


def _float_coefficients(values: Sequence[Fraction]) -> np.ndarray:
    """Convert exact derivatives without silently losing nonzero coefficients."""
    try:
        array = np.asarray(values, dtype=float)
    except OverflowError as exc:
        raise ValueError("Linearization overflows float64 arithmetic.") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError("Linearization overflows float64 arithmetic.")
    exact = np.asarray(values, dtype=object)
    if np.any((array == 0) & (exact != 0)):
        raise ValueError("A nonzero linearization coefficient underflows float64.")
    return array


def linearize(
    model: Any,
    *,
    equilibrium: float,
    input_value: ArrayLike | None = None,
    equilibrium_tol: float = 1e-7,
) -> Linearization:
    """Linearize at a true equilibrium while retaining individual delays.

    Parameters
    ----------
    model : fitted SysIdentPy model
        Polynomial or Bilinear deterministic prediction equation.
    equilibrium : float
        Exact output fixed point or a rounded value from ``find_equilibria``.
        Any other approximation must match exactly one root within tolerance.
        For a continuum, any finite supplied point is used directly.
    input_value : float or array-like of shape (n_inputs,), optional
        Constant values for all inputs, as in ``equilibrium_polynomial``.
    equilibrium_tol : float, default=1e-7
        Selection tolerance, strictly between 0 and 1. Distance to the rounded
        root must not exceed ``equilibrium_tol * (1 + abs(equilibrium))``.
        This does not control the stability band or merge nearby roots.

    Returns
    -------
    result : Linearization
        Numerical coefficients, companion matrix and poles, together with the
        exact root enclosure and derivative polynomials used by
        ``classify_stability``. Numerical arrays use NumPy on the CPU.

    Raises
    ------
    ValueError
        If the model or operating point is invalid or numerical diagnostics
        overflow or lose a nonzero coefficient through underflow.
    NotImplementedError
        If the basis is unsupported.
    RuntimeError
        If root isolation or derivative refinement reaches its limit.

    Notes
    -----
    Derivatives are evaluated at a rational point within a refined enclosure,
    not at the rounded float64 root. Each derivative enclosure has width at
    most ``1e-14 * max(1, abs(midpoint))`` before conversion to float64.
    Underflow is determined at the true root, including ties that round to zero.
    Eigenvalues remain numerical diagnostics. Classification is a separate
    operation and uses exact interval bounds at the actual root.

    References
    ----------
    .. [1] Lacerda Junior, W. R. (2020). Meta Model Structure Selection:
       An Algorithm For Building Polynomial NARX Models For Regression And
       Classification. Master's dissertation, UFSJ/CEFET-MG, Section 2.2.1.
    """
    equilibrium_tol = _validate_tolerance(equilibrium_tol)
    supplied = _real_array(equilibrium, "equilibrium")
    if supplied.ndim != 0:
        raise ValueError("equilibrium must be a scalar output value.")
    codes, coefficients, inputs = _model_terms(model, input_value)
    equation = _equilibrium_polynomial(codes, coefficients, inputs)
    interval, sequence, value = _select_interval(
        equation, float(supplied), equilibrium_tol
    )
    output_polynomials, input_polynomials = _derivative_polynomials(
        codes, coefficients, inputs
    )
    polynomials = output_polynomials + [
        p for channel in input_polynomials for p in channel
    ]
    if sequence:
        boundaries = (Fraction(0), -_HALF_MIN_SUBNORMAL, _HALF_MIN_SUBNORMAL)
        polynomials = [
            _reduce_at_root(p, sequence[0], interval, boundaries) for p in polynomials
        ]
        interval = _refine_derivatives(polynomials, interval, sequence)
    output_polynomials = polynomials[: len(output_polynomials)]
    midpoint = (interval[0] + interval[1]) / 2
    exact_values = [_evaluate(p, midpoint) for p in polynomials]
    output = _float_coefficients(exact_values[: len(output_polynomials)])
    n_input_lags = len(input_polynomials[0]) if len(inputs) else 0
    exogenous = _float_coefficients(exact_values[len(output_polynomials) :]).reshape(
        len(inputs), n_input_lags
    )
    state = np.zeros((len(output), len(output)))
    if len(output):
        state[0] = output
        state[1:, :-1] = np.eye(len(output) - 1)
        poles = np.linalg.eigvals(state)
    else:
        poles = np.empty(0, dtype=complex)
    radius = float(np.max(np.abs(poles), initial=0))
    if not np.isfinite(radius):
        raise ValueError("The linearization has non-finite poles.")
    return Linearization(
        value,
        inputs,
        output,
        exogenous,
        state,
        poles,
        radius,
        tuple(equation),
        interval,
        tuple(tuple(p) for p in output_polynomials),
    )


def classify_stability(
    local: Linearization, *, tol: float = 1e-7, max_refinements: int = 128
) -> Stability:
    """Certify a local disk test at the true equilibrium using rational bounds.

    Parameters
    ----------
    local : Linearization
        Result of ``linearize``. Its exact data, not its rounded matrix or poles,
        are used. Changes to diagnostic arrays cannot change the conclusion.
    tol : float, default=1e-7
        Conservative unit-circle band, strictly between 0 and 1. All poles
        inside radius ``1-tol`` certify asymptotic stability. Failure of strict
        stability in radius ``1+tol`` certifies an exterior pole and instability.
        Poles in the intervening band give an inconclusive result.
    max_refinements : int, default=128
        Maximum additional bisections of the equilibrium enclosure. Zero tests
        the existing enclosure once. Exhaustion returns an explicit reason.

    Returns
    -------
    result : Stability
        Status, reason and the tolerance used. No geometric mode labels or
        global, stochastic or periodically forced stability are inferred.

    Raises
    ------
    ValueError
        If the tolerance or refinement limit is invalid.
    TypeError
        If local is not a Linearization.

    Notes
    -----
    Schur recursion uses rational bounds at the true root. Normalized interval
    bounds are rounded outward to dyadic rationals to control integer growth.
    Ambiguous tests use exact recursion for singleton coefficients or increase
    precision and refine the root enclosure for interval coefficients.
    Numerical eigenvalues do not determine the conclusion. Unit-circle
    modes do not decide nonlinear stability in general. An inconclusive result
    does not imply stability or instability.

    References
    ----------
    .. [1] Olshevsky, V. A superfast algorithm for determining the discrete-time
       stability for matrix polynomials. Section 0.1.2, Schur-Cohn test.
       https://www2.math.uconn.edu/~olshevsky/papers/schurcohn_s.pdf
    """
    if not isinstance(local, Linearization):
        raise TypeError("local must be a Linearization returned by linearize.")
    tol = _validate_tolerance(tol)
    if (
        isinstance(max_refinements, (bool, np.bool_))
        or not isinstance(max_refinements, Integral)
        or max_refinements < 0
    ):
        raise ValueError("max_refinements must be a non-negative integer.")
    if not local._output_polynomials:
        return Stability(
            "no_output_dynamics", "The model has no output regressors.", tol
        )
    interval = local._interval
    sequence = _sturm_sequence(local._equation) if interval[0] != interval[1] else ()
    margin = Fraction(tol)
    inner, outer = 1 - margin, 1 + margin
    for step in range(max_refinements + 1):
        output = [_interval_evaluate(p, interval) for p in local._output_polynomials]
        precision = margin.denominator.bit_length() + 64 + 8 * step
        inside = _interval_disk(output, inner, precision)
        if inside is True:
            return Stability(
                "asymptotically_stable", "All multipliers lie inside radius 1-tol.", tol
            )
        outside = _interval_disk(output, outer, precision)
        if outside is False:
            return Stability(
                "unstable", "At least one multiplier has modulus at least 1+tol.", tol
            )
        if inside is False and outside is True:
            return Stability(
                "inconclusive",
                "A multiplier lies in the unit-circle tolerance band.",
                tol,
            )
        if step < max_refinements and sequence:
            interval = _refine_interval(sequence, interval)
    return Stability(
        "inconclusive",
        "Root-refinement limit reached before the disk tests could be certified.",
        tol,
    )
