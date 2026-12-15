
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
        "train_months": "all",
        "extended_conflict_features": False,
        "parameters": {
            # model_clf: SkXGBClassifier — binary stage, P(lr_ged_sb > 0).
            "clf": {
                "n_estimators": 600,
                "learning_rate": 0.1,
                "max_depth": 5,
                "gamma": 9,
                "subsample": 0.9,
                "colsample_bytree": 0.5,
                "reg_alpha": 20,
                "reg_lambda": 0.6,
                "min_child_weight": 0.9,
                "max_delta_step": 4,
                "n_jobs": 20
            },
            # model_reg: EpICLQuantileRegressor — positive stage, fit on positive rows only.
            "reg": {
                "size": "large",
                "latent": True,
                "n_estimators": 8,
                "device": "cuda",
            },
        }
    }
    return hyperparameters
