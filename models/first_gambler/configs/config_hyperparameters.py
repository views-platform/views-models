def get_hp_config():
    """
    Hyperparameters for first_gambler (views-markov, MarkovModel), the first calibration run of
    views-markov through views-models (#801). Values as the views-markov session specified them
    on #801 (2026-12-11): first settings, not tuned.

    - views-markov takes exactly ONE regression target per model; ns and os would be separate
      folders.
    - Raw counts in, raw counts out (views-markov ADR-010 = pipeline-core ADR-055). The model's
      log1p is internal and declared here in `transformations`; the queryset carries no transform.
    - n_samples: draws per country-month, emitted as lists in pred_lr_sb_best.
      n_posterior_samples is not read by views-markov; it is set to the same 128 because this
      repository's draw guards read it.
    - n_jobs 4: the operator machine's worker limit (views-markov's default is -1, every core).
    """
    hyperparameters = {
        "steps": [*range(1, 36 + 1, 1)],
        "time_steps": 36,   # required by this repo's config checks; views-markov reads `steps`
        "regression_targets": ["lr_sb_best"],
        "markov_target": "lr_sb_best",
        "transformations": {"log1p": ["lr_sb_best"]},
        "n_samples": 128,
        "n_posterior_samples": 128,
        "markov_method": "direct",
        "regression_method": "single",
        "markov_threshold": 0,
        "random_state": 42,
        "n_jobs": 4,
    }
    return hyperparameters
