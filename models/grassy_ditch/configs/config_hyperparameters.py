
def get_hp_config():
    """
    Contains the hyperparameter configurations for model training.
    This configuration is "operational" so modifying these settings will impact the model's behavior during the training.

    Returns:
    - hyperparameters (dict): A dictionary containing hyperparameters for training the model, which determine the model's behavior during the training phase.
    """
    
    hyperparameters = {
        "regression_targets": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
        "steps": [*range(1, 36 + 1, 1)],
        "time_steps": 36,
        "n_posterior_samples": 500,
        "draw_order": "sorted",
        "target_transform": "log1p",
        "train_months": 24,
        "extended_conflict_features": False,
        "hurdle_strategy": "quantiles",
        "rng_seed": 42,
        "parameters": {
            # estimator defaults
            "clf": {
                "offload_mode": "gpu",
            },
            "reg": {
                "offload_mode": "gpu",
            },
        },
        'skip_predictions_delivery': True,
    }
    return hyperparameters
