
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
                "n_jobs": -2
            },
            # model_reg: DistributionalRandomForestRegressor (R DRF via rpy2;
            # requires system R + CRAN 'drf') — positive stage.
            "reg": {
                "num_features": 10,
                "num_trees": 500,
                "min_node_size": 7,
                "alpha": 0.02,
                "num_threads": 15
            }
        }
    }
    return hyperparameters
