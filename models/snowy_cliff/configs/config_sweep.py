
def get_sweep_config():
    """
    Contains the configuration for hyperparameter sweeps using WandB.
    This configuration is "operational" so modifying it will change the search strategy, parameter ranges, and other settings for hyperparameter tuning aimed at optimizing model performance.

    Returns:
    - sweep_config (dict): A dictionary containing the configuration for hyperparameter sweeps, defining the methods and parameter ranges used to search for optimal hyperparameters.
    """

    sweep_config = {
        'method': 'bayes',
        'name': 'snowy_cliff',
        'run_cap': 30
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
        # clf: SkRandomForestClassifier
        'clf_n_estimators': {'values': [400]},
        'clf_max_depth': {'values': [14]},
        'clf_min_samples_split': {'values': [26]},
        'clf_min_samples_leaf': {'values': [18]},
        # 'clf_n_estimators': {'min': 200, 'max': 1000, 'distribution': 'int_uniform'},
        # 'clf_max_depth': {'min': 10, 'max': 20, 'distribution': 'int_uniform'},
        # 'clf_min_samples_split': {'min': 2, 'max': 30, 'distribution': 'int_uniform'},
        # 'clf_min_samples_leaf': {'min': 2, 'max': 30, 'distribution': 'int_uniform'},
        'clf_n_jobs': {'values': [-5]},
        # reg: NGBoostRegressor (NGBRegressorWrapper), pinned small for speed
        'reg_dist': {'values': ['LogNormal']},
        'reg_score': {'values': ['CRPScore']},
        'reg_n_estimators': {'min': 200, 'max': 1000, 'distribution': 'int_uniform'},
        'reg_learning_rate': {'values': [0.005, 0.01, 0.02]},
        'reg_base_criterion': {'values': ['squared_error']},
        'reg_base_splitter': {'values': ['random']},
        'reg_base_max_depth': {'min': 2, 'max': 10, 'distribution': 'int_uniform'},
        'reg_minibatch_frac': {'min': 0.1, 'max': 1.0},
        'reg_col_sample': {'min': 0.1, 'max': 1.0},
        # 'reg_n_estimators': {'values': [20]},
        # 'reg_learning_rate': {'values': [0.01]},
        # 'reg_base_criterion': {'values': ['squared_error']},
        # 'reg_base_splitter': {'values': ['random']},
        # 'reg_base_max_depth': {'values': [3]},
        # 'reg_minibatch_frac': {'values': [0.3]},
        # 'reg_col_sample': {'values': [0.3]},
    }
    sweep_config['parameters'] = parameters_dict

    return sweep_config
