# Copyright (c) 2026 Isometric HQ Ltd
# Licensed under PolyForm Noncommercial 1.0.0
# https://polyformproject.org/licenses/noncommercial/1.0.0/

"""Unit conversions between NSVB's published imperial form and this package's metric interface.

NSVB is fitted in inches, feet and pounds, and the published equation coefficients cannot be
restated in metric - they are multiplicative constants tied to imperial inputs, which is why
``compute_biomass_pounds`` stays available for cross-checking against FIA's own outputs. Everything
this package *returns*, however, is metric, so the conversion lives here rather than being repeated
at each site that needs it.
"""

CM_PER_INCH = 2.54
METRES_PER_FOOT = 0.3048
TONNES_PER_POUND = 0.45359237 / 1000


def residual_sd_tonnes_per_cm_from_published(pounds_per_inch: float) -> float:
    """Convert NSVB's published ``Sigma`` to tonnes of biomass per centimetre of diameter.

    ``Sigma`` is a residual standard deviation in pounds per inch of diameter, so converting it
    means scaling the mass and dividing by the diameter unit - the two conversions go in opposite
    directions, which is exactly the slip this function exists to stop being written by hand.

    Infinity passes through unchanged, which matters: NSVB publishes an infinite ``Sigma`` for a
    species fitted on a single felled tree, and that is the signal callers use to fall back to the
    national row.
    """
    return pounds_per_inch * TONNES_PER_POUND / CM_PER_INCH


def tonnes_from_pounds(pounds: float) -> float:
    """Convert a published mass in pounds to tonnes."""
    return pounds * TONNES_PER_POUND
