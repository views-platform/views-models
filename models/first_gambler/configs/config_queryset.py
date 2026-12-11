"""Data specification for first_gambler (views-datafactory consumer), at country-month.

Fetches from the VIEWS data factory via load_dataset(); viewser is not used. The three targets
below are the canonical `lr_*_best` columns (`lr_` means linear raw counts, #151).

No `gaul0_code -> c_id` column, unlike amber_heron (#801): views-markov uses EVERY column of its
input frame as a feature (views-markov markov_model.py:676-678 at a2d44c4), and pipeline-core
passes `c_id` through as a float, so the forests would split on the country code as a quantity.
The country stays in the frame's index (`country_id`).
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
