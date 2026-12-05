def get_hp_config():
    """
    Hyperparameters for amber_heron (views-dhurb, DhurbModel). These are views-dhurb's starting
    values (2026-12-05): first guesses, not tuned, equal to ashen_condor's wherever a key is
    shared.

    views-dhurb refuses a missing key (it has no defaults), and also refuses: `steps` other than
    1..time_steps, `eval_metric` other than "logloss", `scale_pos_weight` other than 1, and a head
    `score` other than "CRPScore". `n_jobs` stays at 4, the operator machine's worker limit.
    """
    hyperparameters = {
        "regression_targets": ["lr_sb_best", "lr_ns_best", "lr_os_best"],
        "features": ["lr_sb_best", "lr_ns_best", "lr_os_best"],
        "steps": list(range(1, 37)),
        "time_steps": 36,
        "n_samples": 128,
        # The posterior width the pipeline reads for a prediction_frame model
        # (tests/test_pfe_production_readiness.py), declared beside Dhurb's own `n_samples`
        # exactly as ashen_condor does. views-dhurb confirmed (2026-12-05) that DhurbModel ignores
        # unknown top-level keys and never reads this one: its draws come from `n_samples` only.
        "n_posterior_samples": 128,
        "seed": 42,
        "skip_predictions_delivery": True,
        "min_positive_rows": 30,
        "early_stopping_months": 24,
        "classifier": {
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "max_estimators": 2000,
            "early_stopping_rounds": 50,
            "n_jobs": 4,
            "eval_metric": "logloss",
            "scale_pos_weight": 1,
        },
        "head": {
            "learning_rate": 0.01,
            "max_stages": 2000,
            "base_max_depth": 3,
            "early_stopping_rounds": 50,
            "score": "CRPScore",
        },
    }
    return hyperparameters
