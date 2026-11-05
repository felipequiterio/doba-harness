"""Unit parsing and SI conversion; number spotting in problem text."""

from __future__ import annotations

import math

import pytest

from harness.units import UnitError, numbers_in, parse_unit


@pytest.mark.parametrize("text, factor, si, suffix", [
    ("km", 1e3, "m", "m"),
    ("kilometers", 1e3, "m", "m"),
    ("m/s", 1.0, "m/s", "m_per_s"),
    ("km / s", 1e3, "m/s", "m_per_s"),
    ("km^3/s^2", 1e9, "m^3/s^2", "m3_per_s2"),
    ("km3/s2", 1e9, "m^3/s^2", "m3_per_s2"),
    ("m s^-2", 1.0, "m/s^2", "m_per_s2"),
    ("m/s/s", 1.0, "m/s^2", "m_per_s2"),
    ("degrees", math.pi / 180, "rad", "rad"),
    ("°", math.pi / 180, "rad", "rad"),
    ("min", 60.0, "s", "s"),
    ("hours", 3600.0, "s", "s"),
    ("days", 86400.0, "s", "s"),
    ("AU", 1.495978707e11, "m", "m"),
    ("kN", 1e3, "kg*m/s^2", "kgm_per_s2"),
    ("", 1.0, "", ""),
    ("none", 1.0, "", ""),
])
def test_parse_unit(text, factor, si, suffix):
    u = parse_unit(text)
    assert u.factor == pytest.approx(factor) and u.si() == si and u.suffix() == suffix


@pytest.mark.parametrize("text", ["furlongs", "km//s", "/s", "m*", "km^x"])
def test_unreadable_units_raise(text):
    with pytest.raises(UnitError):
        parse_unit(text)


def test_numbers_in_reads_grouped_digits_both_ways():
    nums = numbers_in("GEO (35 786 km altitude), R = 6,378.137 km, mu = 3.986e14, at 400 km.")
    for v in (35786, 35, 786, 6378.137, 3.986e14, 400):
        assert v in nums


def test_numbers_in_thin_space_and_sentence_end():
    assert 35786 in numbers_in("altitude 35 786 km.")
    assert numbers_in("orbit 2.") == [2.0]


def test_numbers_in_scientific_notation_with_digit_groups():
    nums = numbers_in("distance = 1.495 978 707 × 10^11 m, ratio = 3.002 73 × 10^-6, mu 1.327e20.")
    assert 1.495978707e11 in nums and 3.00273e-6 in nums and 1.327e20 in nums
