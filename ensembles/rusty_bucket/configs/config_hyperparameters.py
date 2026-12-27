def get_hp_config():
    hp_config = {
        "steps": [*range(1, 36 + 1, 1)],
        # Explicit belt-and-suspenders declarations (ADR-015). The config-time
        # contract (tests/test_ensemble_configs.py) asserts these match reality:
        #   expected_models == len(config_modelset["models"])
        #   every constituent's n_posterior_samples == expected_samples_per_model
        # PFE concat concatenates draws on the sample axis (pipeline-core
        # prediction_frame_ensemble.py:99), so the pooled total is
        # expected_models × expected_samples_per_model = 11 × 64 = 704 draws
        # (8 × 16 = 128 until 2026-12-26, when four members joined and each went to 8 × 8 = 64 draws:
        # the maintainer's decision for the December FAO delivery; 12 × 64 = 768 until 2026-12-27,
        # when golden_voyager was removed, also the maintainer's decision).
        # (Thinned from 8×128=1024 on 2026-07-20: the full-S run peaks ~28.6 GB and
        # cannot fit production hardware — see views-baseline memory issue + C-99.)
        # Equal per-model counts give each constituent equal weight in the pooled
        # mixture and a predictable pooled dimension; a mismatch fails loud at CI.
        "expected_models": 11,
        "expected_samples_per_model": 64,
    }
    return hp_config
