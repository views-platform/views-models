"""Data specification for amber_heron (views-datafactory consumer), at country-month.

Fetches from the VIEWS data factory via load_dataset(); viewser is not used. The three targets
below are the canonical `lr_*_best` columns (`lr_` means linear raw counts, #151). Add the model's
own features to FEATURE_RENAME.
"""

from __future__ import annotations

from datafactory_query.defaults import DEFAULT_REMOTE
from views_pipeline_core.managers.model import ModelPathManager

model_name = ModelPathManager.get_model_name_from_path(__file__)

ZARR_URL = DEFAULT_REMOTE.zarr_url
REGION = "land_gaul"

# Factory name -> the name the model sees
FEATURE_RENAME = {
    "ged_sb_best": "lr_sb_best",   # state-based fatalities (best estimate)
    "ged_ns_best": "lr_ns_best",   # non-state fatalities
    "ged_os_best": "lr_os_best",   # one-sided violence fatalities
    "gaul0_code": "c_id",          # FAO GAUL country code -> identity column
}


def generate():
    """Data source descriptor (satisfies ModelPathManager.get_queryset() interface)."""
    return {
        "name": model_name,
        "source": "views-datafactory",
        "zarr_url": ZARR_URL,
        "region": REGION,
        "loa": "country_month",
        "features": FEATURE_RENAME,
    }
