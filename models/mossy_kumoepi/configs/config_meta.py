def get_meta_config():
    """
    Contains the meta data for the model (model algorithm, name, target variable, and level of analysis).
    This config is for documentation purposes only, and modifying it will not affect the model, the training, or the evaluation.

    Returns:
    - meta_config (dict): A dictionary containing model meta configuration.
    """
    
    meta_config = {
        "name": "mossy_kumoepi", 
        "algorithm": "SkDistributionalHurdleModel",
        "model_clf": "TabPFNClassifier",
        "model_reg": "KumoEpiQuantileRegressor",
        "regression_sample_metrics": ["CRPS", "y_hat_bar", "twCRPS", "QIS", "MIS", "MCR_sample", "Brier_rgs_sample"],
        "regression_targets": ["lr_ged_sb"],
        "queryset": "fatalities003_joint_broad",
        "level": "cm",
        "creator": "Daniel Mittermaier",
        "prediction_format": "prediction_frame",
        "rolling_origin_stride": 1,
    }
    return meta_config
