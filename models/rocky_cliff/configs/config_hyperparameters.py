
def get_hp_config():
    """
    Contains the hyperparameter configurations for model training.
    This configuration is "operational" so modifying these settings will impact the model's behavior during the training.

    Returns:
    - hyperparameters (dict): A dictionary containing hyperparameters for training the model, which determine the model's behavior during the training phase.
    """
    
    hyperparameters = {
        "regression_targets": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
        "rng_seed": 42,
        "steps": [*range(1, 36 + 1, 1)],
        "time_steps": 36,
        "n_posterior_samples": 500,
        "draw_order": "sorted",
        "skip_predictions_delivery": True,
        "hurdle_strategy": "quantiles",
        "target_transform": "identity",
        "train_months": 60,
        "extended_conflict_features": True,
        "history_duration": 60,
        "parameters": {
            # model_clf: SkXGBClassifier — binary stage, P(lr_ged_sb > 0).
            "clf": {
                "n_estimators": 900,
                "learning_rate": 0.005,
                "max_depth": 6,
                "gamma": 9,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_alpha": 32,
                "reg_lambda": 0.6,
                "min_child_weight": 0.9,
                "max_delta_step": 3,
                "n_jobs": -2
            },
            # model_reg: NGBoostRegressor (NGBRegressorWrapper) — positive stage,
            # fit on positive rows only. No n_jobs: NGBoost is single-threaded.
            "reg": {
                "dist": "LogNormal",
                "score": "CRPScore",
                "n_estimators": 400,
                "learning_rate": 0.005,
                "base_criterion": "squared_error",
                "base_splitter": "random",
                "base_max_depth": 2,
                "minibatch_frac": 0.1,
                "col_sample": 0.5
            }
        }
    }
    return hyperparameters
