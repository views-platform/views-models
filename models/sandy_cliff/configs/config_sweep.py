
def get_sweep_config():
    """
    Contains the configuration for hyperparameter sweeps using WandB.
    This configuration is "operational" so modifying it will change the search strategy, parameter ranges, and other settings for hyperparameter tuning aimed at optimizing model performance.

    Returns:
    - sweep_config (dict): A dictionary containing the configuration for hyperparameter sweeps, defining the methods and parameter ranges used to search for optimal hyperparameters.
    """

    sweep_config = {
        'method': 'bayes',
        'name': 'sandy_cliff',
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
        # clf: SkLGBMClassifier
        'clf_boosting_type': {'values': ['gbdt']},
        'clf_max_depth': {'values': [6]},
        'clf_n_estimators': {'values': [300]},
        'clf_learning_rate': {'values': [0.01]},
        'clf_num_leaves': {'values': [65]},
        'clf_reg_alpha': {'values': [0.1]},
        'clf_reg_lambda': {'values': [0.1]},
        # 'clf_boosting_type': {'values': ['gbdt', 'dart']},
        # 'clf_max_depth': {'min': 3, 'max': 20, 'distribution': 'int_uniform'},
        # 'clf_n_estimators': {'min': 100, 'max': 800, 'distribution': 'int_uniform'},
        # 'clf_learning_rate': {'values': [0.01, 0.05, 0.1, 0.2]},
        # 'clf_num_leaves': {'min': 20, 'max': 80, 'distribution': 'int_uniform'},
        # 'clf_reg_alpha': {'values': [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]},
        # 'clf_reg_lambda': {'values': [0.01, 0.05, 0.1, 0.2, 0.3]},
        'clf_n_jobs': {'values': [50]},
        # reg: NGBoostRegressor (NGBRegressorWrapper)
        'reg_dist': {'values': ['LogNormal']},
        'reg_score': {'values': ['CRPScore']},
        'reg_n_estimators': {'min': 300, 'max': 1000, 'distribution': 'int_uniform'},
        'reg_learning_rate': {'values': [0.005, 0.01, 0.02]},
        'reg_base_criterion': {'values': ['squared_error']},
        'reg_base_splitter': {'values': ['random']},
        'reg_base_max_depth': {'min': 2, 'max': 3, 'distribution': 'int_uniform'},
        'reg_minibatch_frac': {'values': [0.6, 0.7, 0.8, 0.9, 1.0]},
        'reg_col_sample': {'values': [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]},
    }
    sweep_config['parameters'] = parameters_dict

    return sweep_config
