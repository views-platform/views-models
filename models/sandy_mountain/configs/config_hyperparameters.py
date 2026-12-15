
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
            # model_clf: SkLGBMClassifier — binary stage, P(lr_ged_sb > 0).
            "clf": {
                "boosting_type": "gbdt",
                "n_estimators": 300,
                "learning_rate": 0.01,
                "max_depth": 6,
                "num_leaves": 65,
                "reg_alpha": 0.1,
                "reg_lambda": 0.1,
                "n_jobs": 20
            },
            # model_reg: RandomForestQuantileRegressor — positive stage.
            "reg": {
                "n_estimators": 550,
                "max_depth": 2,
                "criterion": "absolute_error",
                "min_samples_split": 23,
                "min_samples_leaf": 59,
                "max_features": "sqrt",
                "n_jobs": -2
            }
        }
    }
    return hyperparameters
