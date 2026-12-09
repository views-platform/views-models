
def get_sweep_config():
    """
    Contains the configuration for hyperparameter sweeps using WandB.
    This configuration is "operational" so modifying it will change the search strategy, parameter ranges, and other settings for hyperparameter tuning aimed at optimizing model performance.

    Returns:
    - sweep_config (dict): A dictionary containing the configuration for hyperparameter sweeps, defining the methods and parameter ranges used to search for optimal hyperparameters.
    """

    sweep_config = {
        'method': 'bayes',
        'name': 'rocky_meadow',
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
        # clf: SkXGBClassifier
        'clf_n_estimators': {'values': [900]},
        'clf_learning_rate': {'values': [0.005]},
        'clf_max_depth': {'values': [6]},
        'clf_gamma': {'values': [9]},
        'clf_subsample': {'values': [0.9]},
        'clf_colsample_bytree': {'values': [0.9]},
        'clf_reg_alpha': {'values': [32]},
        'clf_reg_lambda': {'values': [0.6]},
        'clf_min_child_weight': {'values': [0.9]},
        'clf_max_delta_step': {'values': [3]},
        'clf_n_jobs': {'values': [28]},
        # reg: TabPFNQuantileRegressor
        'reg_fit_mode': {'values': ['low_memory']},
        'reg_device': {'values': ['cuda:0']},
        'reg_inference_config': {'values': [
            None,
            {'REGRESSION_Y_PREPROCESS_TRANSFORMS': ('log1p_target',)},
            {'REGRESSION_Y_PREPROCESS_TRANSFORMS': ('log1p_target',),
             'REGRESSION_READOUT': 'nonnegative_and_capped'},
        ]},
    }
    sweep_config['parameters'] = parameters_dict

    return sweep_config
