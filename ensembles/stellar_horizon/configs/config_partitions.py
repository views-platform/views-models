"""Partition definitions for bright_starship.

Defines temporal boundaries for each run type. These are identical
to all other VIEWS pgm models — the partitions are a platform
convention, not model-specific.

    calibration:  train 121-444, test 445-492  (Jan 1990 – Dec 2020)
    validation:   train 121-492, test 493-540  (Jan 1990 – Dec 2024)
    forecasting:  train 121-L,  test L+1 to L+1+steps  (L = LAST_COMPLETE_MONTH)

Month IDs use VIEWS encoding: month_id = (year - 1980) * 12 + month.
"""

# Last complete month of UCDP data, as the views-datafactory store declares it.
# Written by `python -m tools.partitions.forecast_month`. Do not edit by hand.
LAST_COMPLETE_MONTH = 563


def generate(steps: int = 36) -> dict:
    """Return partition dict with train/test month_id ranges.

    Args:
        steps: Forecast horizon in months (default 36 = 3 years).

    Returns:
        Dict with keys "calibration", "validation", "forecasting",
        each containing {"train": (start, end), "test": (start, end)}.
    """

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

