def get_meta_config():
    """
    Meta data for thick_whale: first_gambler with views-markov's glm learner (#801, run B),
    country-month, state-based fatalities. Named by Simon, 2026-12-11.

    `prediction_format` "dataframe": views-markov emits 128 count-scale draws per cell as a list
    in pred_lr_sb_best (views-markov ADR-010). `regression_sample_metrics` and
    `evaluation_profile` select the metric set views-evaluation scores with, as for amber_heron.
    """
    meta_config = {
        "name": "thick_whale",
        "algorithm": "MarkovModel",
        "creator": "Simon",
        "level": "cm",
        "prediction_format": "dataframe",
        "rolling_origin_stride": 1,
        "regression_targets": ["lr_sb_best"],
        "regression_point_metrics": ["MSE", "MSLE", "y_hat_bar"],
        "regression_sample_metrics": ["CRPS", "QS_sample", "MCR_sample", "Brier_rgs_sample"],
        "evaluation_profile": "hydranet_ucdp",
    }
    return meta_config
