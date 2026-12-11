def get_hp_config():
    """
    Hyperparameters for high_roller: views-baseline `LocfModel` (the last observed month, carried forward) at country-month, on
    the data factory. A baseline for views-markov's first_gambler and thick_whale (#801).

    The existing zero_cmbaseline / locf_cmbaseline read viewser, which is not run, and score
    lr_ged_sb from a different source. This folder uses first_gambler's queryset, partitions
    and target, so the comparison is on the same data. Keys as in zero_cmbaseline.
    """
    hyperparameters = {
        "steps": [*range(1, 36 + 1, 1)],
        "time_steps": 36,
        "skip_predictions_delivery": True,
        "regression_targets": ["lr_sb_best"],
    }
    return hyperparameters
