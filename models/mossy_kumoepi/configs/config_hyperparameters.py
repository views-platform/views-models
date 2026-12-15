
def get_hp_config():
    """
    Contains the hyperparameter configurations for model training.
    This configuration is "operational" so modifying these settings will impact the model's behavior during the training.

    Returns:
    - hyperparameters (dict): A dictionary containing hyperparameters for training the model, which determine the model's behavior during the training phase.
    """
    
    hyperparameters = {
        "regression_targets": ["lr_ged_sb"],
        "rng_seed": 42,
        "steps": [*range(1, 36 + 1, 1)],
        "time_steps": 36,
        "n_posterior_samples": 500,
        "draw_order": "sorted",
        "skip_predictions_delivery": True,
        "hurdle_strategy": "quantiles",
        "target_transform": "log1p",
        "train_months": 24,
        "extended_conflict_features": False,
        "parameters": {
            # model_clf: TabPFNClassifier — binary stage, P(lr_ged_sb > 0).
            "clf": {
                "fit_mode": "low_memory",
                "device": "cuda:0",
            },
            # model_reg: KumoEpiQuantileRegressor — positive stage, fit on positive rows only.
            "reg": {
                "size": "large",
                "n_estimators": 8,
                "device": "cuda",
            },
        }
    }
    return hyperparameters
