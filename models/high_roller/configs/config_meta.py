def get_meta_config():
    """
    Meta data for high_roller: views-baseline `LocfModel` (the last observed month, carried forward), country-month, state-based
    fatalities, on the data factory. A baseline for the views-markov models of #801. Named by
    Simon, 2026-12-11. Point mode and point metrics as in zero_cmbaseline; no
    `regression_point_baselines`, because the models it names read viewser.
    """
    meta_config = {
        "name": "high_roller",
        "algorithm": "LocfModel",
        "creator": "Simon",
        "level": "cm",
        "prediction_format": "prediction_frame",
        "evaluation_mode": "point",
        "aggregate_method": "arithmetic_mean",
        "rolling_origin_stride": 1,
        "regression_targets": ["lr_sb_best"],
        "regression_point_metrics": ["RMSLE", "MSE", "MSLE", "y_hat_bar", "MCR_point"],
    }
    return meta_config
