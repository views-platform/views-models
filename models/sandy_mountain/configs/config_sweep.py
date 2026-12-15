
def get_sweep_config():
    """
    Contains the configuration for hyperparameter sweeps using WandB.
    This configuration is "operational" so modifying it will change the search strategy, parameter ranges, and other settings for hyperparameter tuning aimed at optimizing model performance.

    Returns:
    - sweep_config (dict): A dictionary containing the configuration for hyperparameter sweeps, defining the methods and parameter ranges used to search for optimal hyperparameters.
    """

    sweep_config = {
        'method': 'bayes',
        'name': 'sandy_mountain',
        'run_cap': 30
    }

    # Optimization target: the evaluation stage logs per-target mean metrics as
    # 'time-series-wise/<target>/<metric>_mean'. CRPS matches the model's purpose
    # (distributional positive stage); twCRPS_mean is a threshold-weighted
    # alternative logged by the same stage.
    metric = {
        'name': 'time-series-wise/lr_ged_sb/Brier_rgs_sample_mean',
        'goal': 'minimize'
    }
    sweep_config['metric'] = metric

    # In sweep mode the estimators receive ONLY the flat clf_*/reg_* keys below
    # (config_hyperparameters "parameters" is ignored, and the manager splits
    # the flat keys into clf/reg dicts), so every estimator argument must be
    # declared here. Fixed single-value entries pin the remaining choices.
    parameters_dict = {
        'hurdle_strategy': {'values': ['quantiles']},
        # clf: SkLGBMClassifier
        'clf_boosting_type': {'values': ['gbdt', 'dart']},
        'clf_max_depth': {'min': 3, 'max': 20, 'distribution': 'int_uniform'},
        'clf_n_estimators': {'min': 100, 'max': 800, 'distribution': 'int_uniform'},
        'clf_learning_rate': {'values': [0.01, 0.05, 0.1, 0.2]},
        'clf_num_leaves': {'min': 20, 'max': 80, 'distribution': 'int_uniform'},
        'clf_reg_alpha': {'values': [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]},
        'clf_reg_lambda': {'values': [0.01, 0.05, 0.1, 0.2, 0.3]},
        'clf_n_jobs': {'values': [28]},
        # reg: RandomForestQuantileRegressor, pinned small for speed
        'reg_n_estimators': {'values': [10]},
        'reg_max_depth': {'values': [6]},
        'reg_criterion': {'values': ['squared_error']},
        'reg_min_samples_split': {'values': [20]},
        'reg_min_samples_leaf': {'values': [50]},
        'reg_max_features': {'values': ['sqrt']},
        'reg_n_jobs': {'values': [28]},
    }
    sweep_config['parameters'] = parameters_dict

    return sweep_config
