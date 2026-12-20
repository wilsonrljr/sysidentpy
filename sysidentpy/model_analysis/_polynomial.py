"""Exact real-root isolation and disk tests for small rational polynomials."""

# License: BSD 3 clause

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise
from math import ceil, floor, gcd, lcm

import numpy as np

Interval = tuple[Fraction, Fraction]
RationalPolynomial = list[Fraction]
SturmSequence = Sequence[RationalPolynomial]

_FLOAT64_MAX = Fraction(float(np.finfo(float).max))


def _trim_trailing_zeros(coefficients: RationalPolynomial) -> None:
    """Remove only exact zeros from the high-degree end of a polynomial."""
    while coefficients and coefficients[-1] == 0:
        coefficients.pop()


def _primitive(coefficients: Sequence[Fraction]) -> RationalPolynomial:
    """Remove a positive common rational factor, preserving all signs."""
    denominator = lcm(*(value.denominator for value in coefficients))
    integers = [int(value * denominator) for value in coefficients]
    divisor = gcd(*integers)
    return [Fraction(value // divisor) for value in integers] if divisor else []


def _divide(
    dividend: Sequence[Fraction], divisor: Sequence[Fraction]
) -> tuple[RationalPolynomial, RationalPolynomial]:
    """Divide ascending rational polynomials without roundoff or trimming tolerances."""
    remainder = list(dividend)
    quotient = [Fraction(0)] * max(0, len(dividend) - len(divisor) + 1)
    while remainder and len(remainder) >= len(divisor):
        offset = len(remainder) - len(divisor)
        factor = remainder[-1] / divisor[-1]
        quotient[offset] = factor
        for index, value in enumerate(divisor):
            remainder[offset + index] -= factor * value
        _trim_trailing_zeros(remainder)
    return quotient, remainder


def _evaluate(coefficients: Sequence[Fraction], value: Fraction) -> Fraction:
    """Evaluate an ascending polynomial by exact Horner arithmetic."""
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = result * value + coefficient
    return result


def _sturm_sequence(equation: Sequence[Fraction]) -> SturmSequence:
    """Build a Sturm chain for the square-free part of a rational polynomial."""
    sequence = [_primitive(equation)]
    sequence.append(_primitive([i * value for i, value in enumerate(equation)][1:]))
    while sequence[-1]:
        _, remainder = _divide(sequence[-2], sequence[-1])
        if not remainder:
            break
        sequence.append(_primitive([-value for value in remainder]))
    if len(sequence[-1]) > 1:
        # Repeated roots are retained once. Removing the gcd also makes the
        # endpoint convention (left, right] valid at subdivision roots.
        square_free, _ = _divide(sequence[0], sequence[-1])
        return _sturm_sequence(square_free)
    return sequence


def _variations(sequence: SturmSequence, value: Fraction) -> int:
    """Count sign changes, omitting zeros as required by Sturm's theorem."""
    signs = []
    for polynomial in sequence:
        evaluated = _evaluate(polynomial, value)
        if evaluated:
            signs.append(evaluated > 0)
    return sum(left != right for left, right in pairwise(signs))


def _rounded_root(
    sequence: SturmSequence, left: Fraction, right: Fraction, left_count: int
) -> tuple[float, Interval] | None:
    """Round the unique root in (left, right], or request another subdivision."""
    equation = sequence[0]
    if _evaluate(equation, right) == 0:
        return float(right), (right, right)
    low, high = float(left), float(right)
    if low == high:
        return low, (left, right)
    if np.nextafter(low, np.inf) != high:
        return None

    boundary = (Fraction(low) + Fraction(high)) / 2
    if left < boundary <= right and _evaluate(equation, boundary) == 0:
        return float(boundary), (boundary, boundary)
    if left_count > _variations(sequence, boundary):
        return low, (left, right)
    return high, (left, right)


def _isolate_roots(
    equation: Sequence[Fraction],
) -> tuple[np.ndarray, tuple[Interval, ...], SturmSequence]:
    """Return rounded roots, exact enclosures and any Sturm chain for refinement."""
    if len(equation) <= 1:
        return np.empty(0), (), ()
    if len(equation) > 2:
        sequence = _sturm_sequence(equation)
        values, intervals = _sturm_roots(sequence)
    else:
        root = -equation[0] / equation[1]
        if abs(root) > _FLOAT64_MAX:
            raise ValueError("An equilibrium is outside the float64 range.")
        values = np.array([float(root)])
        intervals = ((root, root),)
        sequence = ()
    exact_zeros = int(equation[0] == 0)
    if np.count_nonzero(values == 0) > exact_zeros:
        raise ValueError("A nonzero equilibrium underflows float64.")
    if np.any(values[1:] == values[:-1]):
        raise ValueError(
            "Distinct equilibria cannot be represented separately in float64."
        )
    return values, intervals, sequence


def _sturm_roots(sequence: SturmSequence) -> tuple[np.ndarray, tuple[Interval, ...]]:
    """Isolate distinct real roots by subdividing intervals with Sturm counts."""
    equation = sequence[0]
    bound = 1 + max(abs(value / equation[-1]) for value in equation[:-1])
    limit = min(bound, _FLOAT64_MAX)
    left, right = -limit, limit
    left_count, right_count = _variations(sequence, left), _variations(sequence, right)
    left_is_root = _evaluate(equation, left) == 0
    total = _variations(sequence, -bound) - _variations(sequence, bound)
    if left_count - right_count + left_is_root != total:
        raise ValueError("An equilibrium is outside the float64 range.")
    pending = [(left, right, left_count, right_count)]
    roots = [float(left)] if left_is_root else []
    intervals = [(left, left)] if left_is_root else []
    steps = 0
    while pending:
        left, right, left_count, right_count = pending.pop()
        count = left_count - right_count
        if not count:
            continue
        steps += 1
        if steps > 20000:
            raise RuntimeError("Real-root isolation exceeded its subdivision limit.")
        if count == 1:
            result = _rounded_root(sequence, left, right, left_count)
            if result is not None:
                rounded, interval = result
                roots.append(rounded)
                intervals.append(interval)
                continue
        midpoint = (left + right) / 2
        middle_count = _variations(sequence, midpoint)
        pending.append((midpoint, right, middle_count, right_count))
        pending.append((left, midpoint, left_count, middle_count))
    return np.asarray(roots, dtype=float), tuple(intervals)


def _gcd(left: Sequence[Fraction], right: Sequence[Fraction]) -> RationalPolynomial:
    """Compute a rational polynomial gcd up to a positive scale."""
    while right:
        _, remainder = _divide(left, right)
        left, right = right, _primitive(remainder)
    return _primitive(left)


def _contains_root(sequence: SturmSequence, interval: Interval) -> bool:
    """Test a singleton or a Sturm interval (left, right] for a root."""
    left, right = interval
    if left == right:
        return _evaluate(sequence[0], left) == 0
    return _variations(sequence, left) > _variations(sequence, right)


def _multiplicities(
    equation: Sequence[Fraction], intervals: Sequence[Interval]
) -> np.ndarray:
    """Count repeated factors at each isolated root through successive gcds."""
    counts = np.ones(len(intervals), dtype=int)
    repeated = equation
    while len(repeated) > 2:
        derivative = [i * value for i, value in enumerate(repeated)][1:]
        repeated = _gcd(repeated, derivative)
        if len(repeated) <= 1:
            break
        sequence = _sturm_sequence(repeated)
        for index, interval in enumerate(intervals):
            counts[index] += int(_contains_root(sequence, interval))
    return counts


def _refine_interval(sequence: SturmSequence, interval: Interval) -> Interval:
    """Bisect a one-root enclosure (left, right], or keep an exact singleton."""
    left, right = interval
    if left == right or _evaluate(sequence[0], right) == 0:
        return right, right
    middle = (left + right) / 2
    if _evaluate(sequence[0], middle) == 0:
        return middle, middle
    if _variations(sequence, left) > _variations(sequence, middle):
        return left, middle
    return middle, right


def _interval_product(left: Interval, right: Interval) -> Interval:
    """Multiply closed rational intervals with outward exact endpoints."""
    products = [a * b for a in left for b in right]
    return min(products), max(products)


def _interval_evaluate(polynomial: Sequence[Fraction], interval: Interval) -> Interval:
    """Enclose a polynomial on a rational interval using Horner evaluation."""
    result = (Fraction(0), Fraction(0))
    for coefficient in reversed(polynomial):
        low, high = _interval_product(result, interval)
        result = low + coefficient, high + coefficient
    return result


def _reduce_at_root(
    polynomial: Sequence[Fraction],
    equation: Sequence[Fraction],
    interval: Interval,
    boundaries: Sequence[Fraction],
) -> RationalPolynomial:
    """Reduce modulo the equation and resolve equality at rounding boundaries."""
    _, remainder = _divide(polynomial, equation)
    if len(remainder) <= 1:
        return remainder
    low, high = _interval_evaluate(remainder, interval)
    for value in boundaries:
        if not low <= value <= high:
            continue
        shifted = [remainder[0] - value, *remainder[1:]]
        common = _gcd(equation, shifted)
        if len(common) > 1 and _contains_root(_sturm_sequence(common), interval):
            return [value] if value else []
    return remainder


def _interval_abs(interval: Interval) -> tuple[int | Fraction, Fraction]:
    """Bound the absolute value of a closed interval."""
    low, high = interval
    return (0 if low <= 0 <= high else min(abs(low), abs(high))), max(
        abs(low), abs(high)
    )


def _interval_disk(
    output: Sequence[Interval], radius: Fraction, precision: int = 128
) -> bool | None:
    """Certify a Schur disk test for interval coefficients, or return None.

    A False result proves that every covered polynomial fails strict Schur
    stability. A None result means interval dependency prevents a conclusion.
    First use outward rounding on a dyadic grid. If this loses the decision
    for singleton coefficients, repeat the recursion with exact arithmetic.
    """
    coefficients = [(-high, -low) for low, high in reversed(output)]
    coefficients.append((Fraction(1), Fraction(1)))
    coefficients = [
        (a * radius**i, b * radius**i) for i, (a, b) in enumerate(coefficients)
    ]
    result = _schur_recursion(coefficients, 1 << precision)
    if result is None and all(a == b for a, b in coefficients):
        return _schur_recursion(coefficients, None)
    return result


def _schur_recursion(
    coefficients: list[Interval], denominator: int | None
) -> bool | None:
    """Test the unit disk, optionally rounding normalized bounds outward."""
    while len(coefficients) > 1:
        scale = max(max(abs(a), abs(b)) for a, b in coefficients)
        coefficients = [(a / scale, b / scale) for a, b in coefficients]
        if denominator is not None:
            coefficients = [
                (
                    Fraction(floor(a * denominator), denominator),
                    Fraction(ceil(b * denominator), denominator),
                )
                for a, b in coefficients
            ]
        constant, leading = coefficients[0], coefficients[-1]
        constant_abs, leading_abs = _interval_abs(constant), _interval_abs(leading)
        if constant_abs[0] >= leading_abs[1]:
            return False
        if constant_abs[1] >= leading_abs[0]:
            return None
        reduced = []
        for value, reverse in zip(coefficients[1:], coefficients[-2::-1], strict=True):
            a, b = _interval_product(leading, value)
            c, d = _interval_product(constant, reverse)
            reduced.append((a - d, b - c))
        coefficients = reduced
    return True
