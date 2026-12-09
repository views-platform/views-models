
def get_sweep_config():
    """
    Contains the configuration for hyperparameter sweeps using WandB.
    This configuration is "operational" so modifying it will change the search strategy, parameter ranges, and other settings for hyperparameter tuning aimed at optimizing model performance.

    Returns:
    - sweep_config (dict): A dictionary containing the configuration for hyperparameter sweeps, defining the methods and parameter ranges used to search for optimal hyperparameters.
    """

    sweep_config = {
        'method': 'bayes',
        'name': 'simple_garden',
        'run_cap': 6
    }

    # Optimization target: the evaluation stage logs per-target mean metrics as
    # 'time-series-wise/<target>/<metric>_mean'. CRPS matches the model's purpose
    # (distributional positive stage); twCRPS_mean is a threshold-weighted
    # alternative logged by the same stage.
    metric = {
        'name': 'time-series-wise/lr_ged_sb/CRPS_mean',
        'goal': 'minimize'
    }
    sweep_config['metric'] = metric

    # In sweep mode the estimators receive ONLY the flat clf_*/reg_* keys below
    # (config_hyperparameters "parameters" is ignored, and the manager splits
    # the flat keys into clf/reg dicts), so every estimator argument must be
    # declared here. Fixed single-value entries pin the remaining choices.
    parameters_dict = {
        'train_months': {'values': [24, 36, 60]},
        "fit_mode": {'values': ["low_memory"]},
        "device": {'values': ["cuda:0"]},
        "inference_config": {'values': 
            [
                {"REGRESSION_Y_PREPROCESS_TRANSFORMS": ("log1p_target",)},      
                {"REGRESSION_Y_PREPROCESS_TRANSFORMS": ("log_quantile_gap",),
                "REGRESSION_READOUT": "nonnegative_and_capped"},
            ]
        },
    }
    sweep_config['parameters'] = parameters_dict

    return sweep_config
