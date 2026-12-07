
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
            # model_clf: SkRandomForestClassifier — binary stage, P(lr_ged_sb > 0).
            "clf": {
                "n_estimators": 400,
                "max_depth": 6,
                "min_samples_split": 7,
                "min_samples_leaf": 15,
                "n_jobs": -2
            },
            # model_reg: DistributionalRandomForestRegressor (R DRF via rpy2;
            # requires system R + CRAN 'drf') — positive stage.
            "reg": {
                "num_features": 18,
                "num_trees": 900,
                "min_node_size": 5,
                "alpha": 0.05,
                "num_threads": 28
            }
        }
    }
    return hyperparameters
