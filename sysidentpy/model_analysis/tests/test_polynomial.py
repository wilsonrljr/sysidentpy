"""Independent criteria for the interval Schur test."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from sysidentpy.model_analysis._polynomial import (
    _interval_disk,
    _isolate_roots,
    _multiplicities,
)


def test_rounding_boundary_at_excluded_left_endpoint():
    a = Fraction(1, 2) + Fraction(1, 2**54)
    b = a + Fraction(1, 2**55)
    c = 1 - a - b
    roots = [c, a, b]
    equation = [-a * b * c, a * b + (a + b) * c, -(a + b + c), Fraction(1)]
    values, intervals, _ = _isolate_roots(equation)
    assert_array_equal(values, [float(roots[0]), 0.5, np.nextafter(0.5, 1)])
    assert_array_equal(_multiplicities(equation, intervals), [1, 1, 1])
    for root, (left, right) in zip(roots, intervals, strict=True):
        assert left == root == right or left < root <= right


@pytest.mark.parametrize("precision", [4, 16, 128])
def test_interval_certificates_agree_with_quadratic_jury_region(precision):
    # z**2 - a1*z - a2 is Schur stable iff -1 < a2 < 1 and |a1| < 1-a2.
    bounds = [
        (Fraction(a, 4), Fraction(b, 4))
        for a in range(-6, 7, 2)
        for b in range(a, 7, 2)
    ]
    conclusions = {True: 0, False: 0, None: 0}
    for first, second in product(bounds, repeat=2):
        result = _interval_disk([first, second], Fraction(1), precision)
        conclusions[result] += 1
        max_abs = max(abs(first[0]), abs(first[1]))
        min_abs = (
            Fraction(0)
            if first[0] <= 0 <= first[1]
            else min(abs(first[0]), abs(first[1]))
        )
        all_stable = second[0] > -1 and second[1] < 1 and max_abs < 1 - second[1]
        some_stable = (
            second[0] < 1 and second[1] > -1 and min_abs < 1 - max(second[0], -1)
        )
        if result is True:
            assert all_stable
        elif result is False:
            assert not some_stable
    assert all(count > 0 for count in conclusions.values())


def test_low_precision_interval_crossing_unit_circle_is_inconclusive():
    width = Fraction(1, 2**30)
    assert _interval_disk([(1 - width, 1 + width)], Fraction(1), 4) is None
    assert _interval_disk([(Fraction(1), Fraction(1))], Fraction(1), 4) is False


def test_exact_coefficients_resolve_an_ambiguous_rounded_disk_test():
    inside = 1 - Fraction(1, 2**60)
    assert _interval_disk([(inside, inside)], Fraction(1), 4) is True
    assert _interval_disk([(inside, Fraction(1))], Fraction(1), 4) is None
