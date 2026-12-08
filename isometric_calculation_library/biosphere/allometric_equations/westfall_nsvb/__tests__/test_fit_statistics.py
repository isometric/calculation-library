# Copyright (c) 2026 Isometric HQ Ltd
# Licensed under PolyForm Noncommercial 1.0.0
# https://polyformproject.org/licenses/noncommercial/1.0.0/

import numpy as np
import pandas as pd
import pytest

from isometric_calculation_library.biosphere.allometric_equations.westfall_nsvb.coefficients import (
    get_nsvb_model,
)
from isometric_calculation_library.biosphere.allometric_equations.westfall_nsvb.fit_statistics import (
    AGB_COMPONENT,
    FOLIAGE_COMPONENT,
    WOOD_BARK_COMPONENT,
    get_fit_statistics,
)
from isometric_calculation_library.biosphere.allometric_equations.westfall_nsvb.tables import (
    load_table,
)

LOBLOLLY_PINE = 131
GREEN_ASH = 544
BLUE_SPRUCE = 96
"""Fitted on a single felled tree, so NSVB publishes an infinite Sigma and no SD(PE%)."""


def test_reads_the_published_species_row() -> None:
    stats = get_fit_statistics(AGB_COMPONENT, LOBLOLLY_PINE)

    assert stats.species_code == LOBLOLLY_PINE
    assert stats.n_felled_trees == 1108
    # The published Sigma is 9.07374590673865 lb per inch of diameter. Asserted against the
    # conversion written out longhand rather than against the units helper, so the helper cannot
    # pass this test by agreeing with itself.
    assert stats.residual_sd_tonnes_per_cm == pytest.approx(
        9.07374590673865 * (0.45359237 / 1000) / 2.54,
    )
    assert stats.sd_pe_pct == pytest.approx(15.5880962939978)
    assert not stats.is_national_fallback


def test_falls_back_to_the_national_row_for_a_single_tree_fit() -> None:
    """Blue spruce was fitted on one felled tree, so NSVB publishes an infinite Sigma for it.

    Its own row also leaves ``SD(PE%)`` blank, so without the fallback the cap in
    ``capped_residual_sd_tonnes`` would have nothing finite to work with.
    """
    national = get_fit_statistics(AGB_COMPONENT, BLUE_SPRUCE)

    assert national.species_code is None
    assert national.is_national_fallback
    assert np.isfinite(national.residual_sd_tonnes_per_cm)
    assert national.sd_pe_pct == pytest.approx(21.4511171060236)


def test_the_two_residual_terms_are_missing_together_in_the_packaged_tables() -> None:
    """A row without a usable ``Sigma`` also has no ``SD(PE%)``, and the reverse.

    The fallback needs both, and pinning the coupling here means a future table revision that
    breaks it fails on this test rather than by silently returning ``nan`` per stem.
    """
    stats = load_table("fit_statistics")
    sigma_missing = ~np.isfinite(pd.to_numeric(stats["sigma"], errors="coerce").to_numpy())
    sd_pe_missing = ~np.isfinite(pd.to_numeric(stats["sd_pe_pct"], errors="coerce").to_numpy())

    assert int(sigma_missing.sum()) > 0, "the fallback path would otherwise never be exercised"
    assert np.array_equal(sigma_missing, sd_pe_missing)


def test_falls_back_when_only_the_proportional_term_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finite ``Sigma`` beside a blank ``SD(PE%)`` must still fall back, not be used.

    That combination does not occur in the published tables, so this doctors one. Without the
    check it would reach a caller as ``sd_pe_pct=nan``, which ``is None`` does not catch and
    ``np.minimum`` propagates, capping every stem at NaN without raising.
    """
    real = load_table("fit_statistics")
    doctored = real.copy()
    target = (doctored["component"] == WOOD_BARK_COMPONENT) & (doctored["spcd"] == LOBLOLLY_PINE)
    assert target.sum() == 1
    doctored.loc[target, "sd_pe_pct"] = np.nan

    def doctored_table(name: str) -> pd.DataFrame:
        assert name == "fit_statistics"
        return doctored

    monkeypatch.setattr(
        "isometric_calculation_library.biosphere.allometric_equations.westfall_nsvb"
        ".fit_statistics.load_table",
        doctored_table,
    )

    stats = get_fit_statistics(WOOD_BARK_COMPONENT, LOBLOLLY_PINE)

    assert stats.is_national_fallback
    assert stats.species_code is None
    assert np.isfinite(stats.sd_pe_pct)


def test_falls_back_for_a_species_absent_from_the_component_table() -> None:
    absent = get_fit_statistics(WOOD_BARK_COMPONENT, 1)

    assert absent.species_code is None
    assert absent.is_national_fallback


def test_foliage_prediction_error_is_far_wider_than_wood_and_bark() -> None:
    """Foliage is the poorly determined component, which a caller crediting it should see."""
    wood_bark = get_fit_statistics(WOOD_BARK_COMPONENT, LOBLOLLY_PINE)
    foliage = get_fit_statistics(FOLIAGE_COMPONENT, LOBLOLLY_PINE)

    assert foliage.sd_pe_pct > 5 * wood_bark.sd_pe_pct


def test_model_carries_the_prediction_error_statistics() -> None:
    model = get_nsvb_model(LOBLOLLY_PINE, division="230")

    assert model.wood_bark.sd_pe_pct == pytest.approx(
        get_fit_statistics(WOOD_BARK_COMPONENT, LOBLOLLY_PINE).sd_pe_pct,
    )
    assert model.agb_sd_pe_pct == pytest.approx(
        get_fit_statistics(AGB_COMPONENT, LOBLOLLY_PINE).sd_pe_pct,
    )


def test_cap_binds_for_a_sapling_and_not_for_a_sawtimber_tree() -> None:
    """Sigma * D is calibrated on merchantable stems and blows up when extrapolated down."""
    model = get_nsvb_model(LOBLOLLY_PINE, division="230")
    sapling_dbh_cm, sapling_height_m = np.array([3.81]), np.array([3.2])
    mature_dbh_cm, mature_height_m = np.array([40.0]), np.array([25.0])

    sapling_uncapped = model.wood_bark.residual_sd_tonnes(sapling_dbh_cm)
    sapling_capped = model.wood_bark.capped_residual_sd_tonnes(sapling_dbh_cm, sapling_height_m)
    mature_uncapped = model.wood_bark.residual_sd_tonnes(mature_dbh_cm)
    mature_capped = model.wood_bark.capped_residual_sd_tonnes(mature_dbh_cm, mature_height_m)

    assert sapling_capped[0] < sapling_uncapped[0]
    assert mature_capped[0] == pytest.approx(mature_uncapped[0])


def test_capped_residual_is_the_published_percentage_of_prediction_where_it_binds() -> None:
    model = get_nsvb_model(GREEN_ASH, division="230")
    dbh_cm, height_m = np.array([3.81]), np.array([3.2])

    capped = model.wood_bark.capped_residual_sd_tonnes(dbh_cm, height_m)

    assert model.wood_bark.sd_pe_pct is not None
    expected_fraction = model.wood_bark.sd_pe_pct / 100
    assert capped[0] == pytest.approx(
        expected_fraction * model.wood_bark.compute_biomass_tonnes(dbh_cm, height_m)[0],
    )


def test_capped_residual_needs_the_statistic_to_be_set() -> None:
    model = get_nsvb_model(LOBLOLLY_PINE, division="230")
    without = model.wood_bark.__class__(
        model=model.wood_bark.model,
        a=model.wood_bark.a,
        b=model.wood_bark.b,
        c=model.wood_bark.c,
        residual_sd_tonnes_per_cm=model.wood_bark.residual_sd_tonnes_per_cm,
        coefficient_level=model.wood_bark.coefficient_level,
        b1=model.wood_bark.b1,
    )

    with pytest.raises(ValueError, match="sd_pe_pct"):
        without.capped_residual_sd_tonnes(np.array([10.0]), np.array([8.0]))


def test_capped_residual_rejects_a_non_finite_statistic() -> None:
    """``nan`` has to raise as well as ``None``, because it fails silently rather than loudly.

    A blank cell in the published table becomes ``nan``, which no ``is None`` check catches, and
    ``np.minimum`` propagates it - so an unguarded NaN returns a full array of NaN per stem
    instead of an error.
    """
    model = get_nsvb_model(LOBLOLLY_PINE, division="230")
    blank = model.wood_bark.__class__(
        model=model.wood_bark.model,
        a=model.wood_bark.a,
        b=model.wood_bark.b,
        c=model.wood_bark.c,
        residual_sd_tonnes_per_cm=model.wood_bark.residual_sd_tonnes_per_cm,
        coefficient_level=model.wood_bark.coefficient_level,
        b1=model.wood_bark.b1,
        sd_pe_pct=float("nan"),
    )

    with pytest.raises(ValueError, match="sd_pe_pct"):
        blank.capped_residual_sd_tonnes(np.array([10.0]), np.array([8.0]))
