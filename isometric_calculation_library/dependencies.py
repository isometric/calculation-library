# Copyright (c) 2026 Isometric HQ Ltd
# Licensed under PolyForm Noncommercial 1.0.0
# https://polyformproject.org/licenses/noncommercial/1.0.0/

"""
Re-exported dependencies of `isometric_calculation_library`.

This library acts as a choke point for external dependencies. As long as a Python module imports
only from `isometric_calculation_library`, this library's version alone is sufficient to reproduce
all its dependencies.
"""

import geopandas
import numpy  # ruff: ignore[unconventional-import-alias]
import pandas  # ruff: ignore[unconventional-import-alias]
import pydantic
import rasterio
import scipy
import shapely
import statsmodels
import statsmodels.formula.api as statsmodels_formula_api
import xarray

# This module exists to re-export the dependencies, and `__all__` is what marks an import as a
# re-export for Ruff and type checkers
# ast-grep-ignore: no-all-definition
__all__ = [
    "geopandas",
    "numpy",
    "pandas",
    "pydantic",
    "rasterio",
    "scipy",
    "shapely",
    "statsmodels",
    "statsmodels_formula_api",
    "xarray",
]
