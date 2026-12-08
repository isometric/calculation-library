# Copyright (c) 2026 Isometric HQ Ltd
# Licensed under PolyForm Noncommercial 1.0.0
# https://polyformproject.org/licenses/noncommercial/1.0.0/

"""Published NSVB fit statistics (tables S12, S13), and the fallback to the national row."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from isometric_calculation_library.biosphere.allometric_equations.westfall_nsvb.tables import (
    load_table,
)
from isometric_calculation_library.biosphere.allometric_equations.westfall_nsvb.units import (
    residual_sd_tonnes_per_cm_from_published,
    tonnes_from_pounds,
)

WOOD_BARK_COMPONENT = "TT_WDBK_DW_ADJ"
"""Total above-ground wood and bark, excluding foliage (table S8)."""

FOLIAGE_COMPONENT = "FOL_DW"
"""Foliage (table S9). Credited, because the protocol counts it as above-ground biomass."""

AGB_COMPONENT = "TT_DW_ADJ"
"""Total above-ground biomass, wood and bark plus foliage.

NSVB publishes fit statistics for the summed component in its own right, so AGB uncertainty
uses these rather than combining the two parts - which would need an assumption about how
their residuals correlate.
"""


@dataclass(frozen=True)
class NsvbFitStatistics:
    """Goodness-of-fit statistics NSVB publishes for one component and species.

    Two of these describe residual spread on different scales, and a caller propagating
    uncertainty has to choose between them deliberately - see
    :attr:`residual_sd_tonnes_per_cm` and :attr:`sd_pe_pct`.

    Values NSVB publishes in pounds are converted to tonnes on the way in, so nothing imperial
    reaches a caller. The packaged table keeps the published column names, so a reviewer
    cross-checking tables S12 and S13 still finds ``Sigma`` and ``RMSE`` there.
    """

    component: str
    species_code: int | None
    """``None`` for the national row, which pools every species fitted for the component."""
    n_felled_trees: int
    """Felled trees the fit was estimated from."""
    residual_sd_tonnes_per_cm: float
    """Diameter-weighted residual standard deviation, in tonnes per centimetre of diameter.

    Published as ``Sigma`` in pounds per inch; converted on load. NSVB fits by weighted
    nonlinear least squares with ``1/D²`` weights, so residual variance is proportional to
    ``D²`` and a tree of diameter ``D`` has residual SD ``residual_sd_tonnes_per_cm * D``.
    Extrapolated below the fitted diameter range this overwhelms the prediction itself, which
    is what :attr:`sd_pe_pct` guards against.

    Infinite for a species fitted on a single felled tree, which has no residual degrees of
    freedom; :func:`get_fit_statistics` treats that as the signal to fall back.
    """
    rmse_tonnes: float
    """Unweighted root mean squared error, in tonnes. Published as ``RMSE`` in pounds."""
    sd_pe_pct: float
    """Standard deviation of prediction error, as a percentage of predicted biomass.

    A proportional counterpart to :attr:`residual_sd_tonnes_per_cm`, and the more usable of the
    two for small trees because it does not grow without bound as diameter falls away from the
    fitted range. Dimensionless, so it needs no conversion.
    """
    fit_index: float
    """Fit index, the nonlinear analogue of R²."""

    is_national_fallback: bool
    """Whether this is the national row, returned because the species has no usable fit."""


def _has_usable_residual_terms(row: pd.Series) -> bool:
    """Whether a row can support propagated uncertainty on both of its residual scales.

    Both terms are required, not just ``Sigma``. A species fitted on a single felled tree has no
    residual degrees of freedom, so NSVB publishes ``Sigma`` as infinite *and* leaves ``SD(PE%)``
    blank; in the packaged tables the two always co-occur, 27 rows each and none with one without
    the other. Checking only ``Sigma`` would rely on that coupling holding in every future table,
    and a blank ``SD(PE%)`` reaching a caller would arrive as ``nan`` rather than as ``None`` -
    silently poisoning the cap, since ``np.minimum`` propagates NaN and a ``is None`` guard does
    not catch it.
    """
    return bool(
        np.isfinite(float(row["sigma"])) and np.isfinite(float(row["sd_pe_pct"])),
    )


def get_fit_statistics(component: str, species_code: int) -> NsvbFitStatistics:
    """Fit statistics for a component and species, falling back to the national row.

    Species represented by a single felled tree have no residual degrees of freedom, so NSVB
    publishes an infinite ``Sigma`` for them and no ``SD(PE%)``. Those fall back to the national
    row, which carries no information about the species but keeps propagated uncertainty finite.

    Raises:
        KeyError: If the packaged table carries no national row for the component, which
            would leave the fallback with nothing to return.
        ValueError: If the national row itself has no usable residual terms, which would leave
            every propagated standard error non-finite with nothing to fall back to.
    """
    stats = load_table("fit_statistics")
    stats = stats[stats["component"] == component]
    per_species = stats[stats["spcd"] == species_code]
    if not per_species.empty and _has_usable_residual_terms(per_species.iloc[0]):
        return _from_row(component, per_species.iloc[0], is_national_fallback=False)

    national = stats[stats["spcd"].isna()]
    if national.empty:
        raise KeyError(f"No national NSVB fit statistics for component {component} (table S12).")
    if not _has_usable_residual_terms(national.iloc[0]):
        raise ValueError(
            f"The national NSVB fit statistics for component {component} have no usable Sigma or "
            f"SD(PE%), so there is nothing finite to fall back to.",
        )
    return _from_row(component, national.iloc[0], is_national_fallback=True)


def _from_row(
    component: str,
    row: pd.Series,
    *,
    is_national_fallback: bool,
) -> NsvbFitStatistics:
    species_code = row["spcd"]
    return NsvbFitStatistics(
        component=component,
        species_code=None if pd.isna(species_code) else int(species_code),
        n_felled_trees=int(row["n"]),
        residual_sd_tonnes_per_cm=residual_sd_tonnes_per_cm_from_published(float(row["sigma"])),
        rmse_tonnes=tonnes_from_pounds(float(row["rmse"])),
        sd_pe_pct=float(row["sd_pe_pct"]),
        fit_index=float(row["fi"]),
        is_national_fallback=is_national_fallback,
    )
