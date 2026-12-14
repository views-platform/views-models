"""Partition definitions for first_gambler.

Defines temporal boundaries for each run type. The calibration and validation windows are a
platform convention, not model-specific: they were copied from ``meta/partitions.json`` when this
model was scaffolded, and the partition bump tool rewrites them across all models each year.
Forecasting follows LAST_COMPLETE_MONTH, the last complete month the data store declares.

Month IDs use VIEWS encoding: month_id = (year - 1980) * 12 + month.
"""

# Last complete month of UCDP data, as the views-datafactory store declares it.
# Written by `python -m tools.partitions.forecast_month`. Do not edit by hand.
LAST_COMPLETE_MONTH = 562


def generate(steps: int = 36) -> dict:
    """Return partition dict with train/test month_id ranges."""

    def forecasting_train_range():
        return (121, LAST_COMPLETE_MONTH)

    def forecasting_test_range(steps):
        month_last = LAST_COMPLETE_MONTH
        return (month_last + 1, month_last + 1 + steps)

    return {
        "calibration": {
            "train": (121, 456),
            "test": (457, 504),
        },
        "validation": {
            "train": (121, 504),
            "test": (505, 552),
        },
        "forecasting": {
            "train": forecasting_train_range(),
            "test": forecasting_test_range(steps=steps),
        },
    }
