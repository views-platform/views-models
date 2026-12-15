"""Data specification for heavy_freighter (datafactory consumer).

This replaces the viewser Queryset pattern used in other models.
Instead of connecting to PRIO's PostgreSQL via viewser, heavy_freighter
fetches from the VIEWS data factory via load_dataset().

Prerequisites:
    pip install views-datafactory
    ~/.netrc entry for 204.168.219.108 (see README.md for setup)
"""

from __future__ import annotations

from datafactory_query.defaults import DEFAULT_REMOTE
from views_pipeline_core.managers.model import ModelPathManager

model_name = ModelPathManager.get_model_name_from_path(__file__)

# Data source URL — load_dataset() detects zarr vs npy from the path.
# Zarr over HTTP requires ~/.netrc credentials (see README.md).
ZARR_URL = DEFAULT_REMOTE.zarr_url

# 64,742 PRIO-GRID cells: global land that FAO's GAUL 2024 boundaries assign to a country.
# It was `land` (64,818) until 2026-12-15, and africa_me_legacy (13,110) until 2026-09-19.
# The 76 cells dropped hold no UCDP deaths or events in 1990-01..2026-10 (measured on store
# build v1.23.0), so every model input is unchanged; only the rows written change. Every
# HydraNet declares the same region (views-hydranet ADR-077): change all of them or none.
REGION = "land_gaul"

# UCDP field names as stored in the zarr store
FACTORY_FEATURES = ["ged_sb_best", "ged_ns_best", "ged_os_best", "gaul0_code"]

# Factory name → VIEWSER name (so downstream model code doesn't change)
FEATURE_RENAME = {
    "ged_sb_best": "lr_sb_best",   # state-based fatalities (best estimate)
    "ged_ns_best": "lr_ns_best",   # non-state fatalities
    "ged_os_best": "lr_os_best",   # one-sided violence fatalities
    "gaul0_code": "c_id",          # FAO GAUL country code → identity column
}

def generate():
    """Data source descriptor (satisfies ModelPathManager.get_queryset() interface)."""
    return {
        "name": model_name,
        "source": "views-datafactory",  # "views-datafactory" or "viewser"
        "zarr_url": ZARR_URL,
        "region": REGION,               # any datafactory_query region name
        "loa": "priogrid_month",        # "priogrid_month" or "country_month"
        "features": FEATURE_RENAME,
    }
