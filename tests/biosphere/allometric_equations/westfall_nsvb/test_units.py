# Copyright (c) 2026 Isometric HQ Ltd
# Licensed under PolyForm Noncommercial 1.0.0
# https://polyformproject.org/licenses/noncommercial/1.0.0/

import math

import pytest

from isometric_calculation_library.biosphere.allometric_equations.westfall_nsvb.units import (
    CM_PER_INCH,
    METRES_PER_FOOT,
    TONNES_PER_POUND,
    residual_sd_tonnes_per_cm_from_published,
    tonnes_from_pounds,
)


def test_conversion_constants_match_their_definitions() -> None:
    """All three are defined exactly, not measured, so they are pinned against the definitions."""
    assert pytest.approx(2.54, rel=0, abs=0) == CM_PER_INCH
    assert pytest.approx(0.3048, rel=0, abs=0) == METRES_PER_FOOT
    assert pytest.approx(0.45359237 / 1000, rel=0, abs=0) == TONNES_PER_POUND


def test_pounds_convert_to_tonnes() -> None:
    assert tonnes_from_pounds(2204.62262185) == pytest.approx(1.0, rel=1e-9)


def test_residual_sd_divides_by_the_diameter_unit_and_multiplies_the_mass() -> None:
    """The two conversions go in opposite directions, which is the slip worth pinning.

    Getting it backwards - multiplying by 2.54 instead of dividing - would be wrong by 6.45x, so
    a sign-of-exponent error here is not subtle in its effect but is easy to write.
    """
    published_lb_per_inch = 10.0

    converted = residual_sd_tonnes_per_cm_from_published(published_lb_per_inch)

    assert converted == pytest.approx(10.0 * (0.45359237 / 1000) / 2.54)
    assert converted != pytest.approx(10.0 * (0.45359237 / 1000) * 2.54)


def test_a_published_residual_reproduces_itself_through_a_diameter() -> None:
    """A 10 inch tree must get the same residual SD either way round.

    ``Sigma * D_inches`` in pounds and ``converted * D_cm`` in tonnes describe one quantity, so
    this is the property that makes the conversion safe to apply once at load.
    """
    published_lb_per_inch = 9.07374590673865
    diameter_inches = 10.0

    imperial_tonnes = published_lb_per_inch * diameter_inches * TONNES_PER_POUND
    metric_tonnes = residual_sd_tonnes_per_cm_from_published(published_lb_per_inch) * (
        diameter_inches * CM_PER_INCH
    )

    assert metric_tonnes == pytest.approx(imperial_tonnes, rel=1e-12)


def test_infinity_passes_through() -> None:
    """NSVB publishes an infinite Sigma for a single-tree fit, and that is a meaningful signal."""
    assert math.isinf(residual_sd_tonnes_per_cm_from_published(math.inf))
