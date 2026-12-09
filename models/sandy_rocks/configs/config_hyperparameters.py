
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
        "train_months": "all",
        "extended_conflict_features": False,
        "parameters": {
            # model_clf: SkLGBMClassifier — binary stage, P(lr_ged_sb > 0).
            "clf": {
                "boosting_type": "dart",
                "n_estimators": 380,
                "learning_rate": 0.05,
                "max_depth": 6,
                "num_leaves": 45,
                "reg_alpha": 0.2,
                "reg_lambda": 0.5,
                "n_jobs": -2
            },
            # model_reg: NGBoostRegressor (NGBRegressorWrapper) — positive stage,
            # fit on positive rows only. No n_jobs: NGBoost is single-threaded.
            "reg": {
                "dist": "LogNormal",
                "score": "CRPScore",
                "n_estimators": 450,
                "learning_rate": 0.02,
                "base_criterion": "squared_error",
                "base_splitter": "random",
                "base_max_depth": 2,
                "minibatch_frac": 0.9,
                "col_sample": 0.7
            }
        }
    }
    return hyperparameters
