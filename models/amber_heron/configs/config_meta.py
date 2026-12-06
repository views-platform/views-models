def get_meta_config():
    """
    Meta data for amber_heron: the first views-models folder for views-dhurb (DhurbModel), a
    country-month hurdle model, built for a first calibration run and a comparison with
    ashen_condor (#789). Its targets and data descriptor match ashen_condor's.

    `regression_sample_metrics` and `evaluation_profile` select the metric set views-evaluation
    scores with; the rest documents the model.
    """
    meta_config = {
        "name": "amber_heron",
        "algorithm": "DhurbModel",
        "creator": "Simon",
        "level": "cm",
        "prediction_format": "prediction_frame",
        "rolling_origin_stride": 1,
        "regression_targets": ["lr_sb_best", "lr_ns_best", "lr_os_best"],
        "regression_sample_metrics": ["CRPS", "QS_sample", "MCR_sample", "Brier_rgs_sample"],
        "evaluation_profile": "hydranet_ucdp",
    }
    return meta_config
