from pathlib import Path

# views-models#849 (views-hydranet#868), the counts trial: frosty_meadow (#848 arm F, seed 42) with ONLY these
# differences: the three death counts under 'identity' (none under 'log1p'); the lines 'normalisation' and
# 'bn_recalibrate' removed (views-hydranet 0d23bf2 has fixed averages always on and refuses both);
# 'trajectory_shared_grad_probe' True and 'trajectory_fixed_windows' 8 added. total_lessons is 300 here; run 1
# sets 40 on the pod and records the change. On branch exp/849-counts-trial only. NEVER MERGE.
# frosty_meadow's own header follows.
# views-models#848 (views-hydranet#863), batch normalisation battery step 1, arm F, seed 42.
# copper_kettle's configuration with ONLY these differences (the hydranet session's design):
#   body mse_identity_point, normalisation fixed, torch_seed = np_seed = 42; and, because the package refuses
#   copper_kettle's values for a body without a distribution: n_head_samples 1, rollout_feedback 'mean',
#   dump_body_mean False, forecast_composition 'self_zeroed', gate_threshold removed; trajectory_log_path set.
# On branch exp/848-normalisation-battery only. NEVER MERGE.
# UN-FENCED 2026-08-12 (maintainer decision, Epic #242 S3). The marker that lived here
# said the reconstruction toward the v2 gated_NB foundation was still in flight and this
# model's values were intentionally unpinned. It has landed: violet is now a full roster
# member on the same foundation as the other seven, and it is pinned by
# tests/test_roster_conformance.py like the rest. No exemption remains.


def get_hp_config():
    """
    copper_kettle — the hurdle experiment (views-models#828; views-hydranet epic #832, story #833), arm
    N, the CONTROL arm. The other arms are `tidal_lantern`, `russet_lynx`.

    A copy of calm_binomial's config as it stood on 2026-12-22. The three arms differ from each
    other only in name and `body`; here `body` = 'nll_softplus_nb' (the negative binomial, unchanged).
    The package is views-hydranet==0.3.1 in all three (requirements.txt). Run type: calibration.

    History: a 40-lesson rehearsal of tidal_lantern and copper_kettle ran on 2026-12-22
    (reports/2026-12-22_hurdle_rehearsal). The 300 lessons below are the runs Simon approved on
    2026-12-23. russet_lynx was added then as a copy of copper_kettle; it is not calm_lognormal,
    which pins 0.3.0, where the frozen balancer weighted the losses differently
    (views-hydranet#752), so it would compare releases and not bodies.

    The name says nothing about the arm, by the repository's naming rule (README, "Model Naming
    Conventions"): the settings are here, not in the name.
    """
    hyperparameters = {
        'time_col': 'month_id',
        'id_col': 'priogrid_id',
        'spatial_cols': ['row', 'col'],
        'identity_cols': ['month_id', 'priogrid_id', 'c_id', 'row', 'col'],
        "index_names": ['month_id', 'priogrid_id'],
        'features': ['lr_sb_best', 'lr_ns_best', 'lr_os_best'],
        'static_channels': [],
        'input_channels': 3,
        # #499 Step 1: the whole PRIO-GRID raster (360 x 720 at 0.5 deg), because REGION is "land"
        # (rows span 278, cols 719 — the 180 x 180 Africa+ME crop at (87, 310) refuses it). Leading
        # rows/cols with no land are zero; views-hydranet's DataSniffer documents this as expected.
        # Offsets are 1, not 0: pipeline-core numbers row/col from 1 (row = (pgid-1)//720 + 1), and the
        # volume indexes row - row_offset, so 1 maps row 1..360 onto 0..359 (9540a7bc, 2026-04-28).
        'row_offset': 1,
        'col_offset': 1,
        'height': 360,
        'width': 720,

        'model': 'UpsampleConv2',
        'total_hidden_channels': 32,
        'dropout_rate': 0.15,
        'window_dim': 32,
        'output_channels': 1,
        'weight_init': 'xavier_norm',
        # gated forecast (gate x body); all-cell body
        'body': 'mse_identity_point',
        # views-models#825 plan item 1 (asked by views-hydranet 2026-12-21): also write each cell's level
        # from the distribution's own mean, one npz per origin under data/generated/body_mean_*. Same in
        # both arms; it averages tensors the forecast already computes and does not change the draws.
        'dump_body_mean': False,
        # views-hydranet ADR-082 (from 0.1.19): refuse a forecast above this many times the
        # largest value of the target in the training months. Required; older versions ignore it.
        'max_forecast_to_training_ratio': 1000,
        'forecast_composition': 'self_zeroed',
        # #465: 0.5 fired on 3-6x too few cells (views-hydranet M75). Measured calibrated τ for
        # this model was 0.26; set BELOW it on purpose — the platform undershoots fatalities
        # even at τ=0, so lean toward firing more. A prior, not a measurement: to be swept.
        'freeze_recurrent': 'cell',
        # #484 (views-hydranet 0.1.1): a CPU device is a hard stop, not a banner. A fresh install
        # once resolved a torch this machine's driver could not run and a roster model trained
        # for 6 h 46 m on CPU (views-hydranet#377). CPU training is never intended here.
        'require_cuda': True,
        'body_supervision': 'all',  # all-cell body supervision (ADR-065; supersedes the retired point-mask knob)
        # views-models#848: the per-lesson trajectory file the battery reads.
        'trajectory_log_path': str(Path(__file__).resolve().parents[1] / 'data' / 'generated' / 'trajectory.csv'),
        # views-models#849: per lesson, each task's share of the gradient on the shared weights, and each task's
        # loss on the same 8 windows. They change no weight.
        'trajectory_shared_grad_probe': True,
        'trajectory_fixed_windows': 8,

        'windows_per_lesson': 3,
        'learning_rate': 0.001,
        'weight_decay': 0.1,
        'scheduler': 'WarmupDecay',
        'warmup_steps': 100,
        'clip_grad_norm': True,
        'torch_seed': 42,
        'np_seed': 42,
        'freeze_multitask_balancer': True,

        'classification_targets': ['by_sb_best', 'by_ns_best', 'by_os_best'],
        'regression_targets': ['lr_sb_best', 'lr_ns_best', 'lr_os_best'],
        'transformations': {'identity': ['lr_sb_best', 'lr_ns_best', 'lr_os_best'], 'log1p': [], 'asinh': []},  # views-models#849: counts in, counts out
        'derivations': {'binary': [
            {'from': 'lr_sb_best', 'to': 'by_sb_best', 'threshold': 0},
            {'from': 'lr_ns_best', 'to': 'by_ns_best', 'threshold': 0},
            {'from': 'lr_os_best', 'to': 'by_os_best', 'threshold': 0},
        ]},
        'steps': list(range(1, 37)),
        'time_steps': 36,

        # gate calibration
        'loss_class': 'weighted_bce',
        'loss_class_pos_weight': 2.0,
        'onset_bias_init': -7.0,

        'ss_schedule': 'linear',
        'ss_warmup_lessons': 15,
        'ss_epsilon_max': 0.0,

        # A run-time budget, not a model choice. 300 is production (#463). It was dropped to
        # 40 for the #499 integration pass at global land (2026-09-19) and restored here for
        # the #505 calibration run — this is the PR that #499 said was owed.
        # Measured on rented RTX PRO 4500 SE class hardware, n=3: a full run is 202-272 min
        # end to end — 300 lessons plus the 13-origin evaluation — i.e. ~4 h, or 40-54 s per
        # lesson. An earlier version of this comment said 84 s and ~7 h; that was taken from
        # the FIRST lesson of a cold two-lesson smoke run, which carries warm-up and is not
        # representative of the other 299. config_sweep.py keeps its own, smaller budget on
        # purpose — a sweep explores, it does not produce a deliverable.
        'total_lessons': 300,  # #828, approved by Simon on 2026-12-23 after the 40-lesson rehearsal
        'max_ratio': 0.95,
        'min_ratio': 0.05,
        'slope_ratio': 0.75,
        'roof_ratio': 0.7,
        'min_events': 5,
        'sampling_strategy': 'sigmoid',
        'sampling_steepness': 1.0,

        # D x K = 4 x 4 = 16 produced draws, matching the other seven roster members
    # (ADR-015 6: the count that matters is the count a model PRODUCES). Was D=8
    # with no head sampler, i.e. 8 produced -- which is why rusty_bucket could not
    # be rewired to the roster: it declares expected_samples_per_model: 16 and the
    # ADR-015 contract refuses a constituent that emits something else.
    #
    # Settled 2026-08-11 by maintainer decision (#146, #372 item 2). This model stays
    # EXPERIMENT_IN_PROGRESS -- its family, composition and seed are still unsettled
    # and its queryset is not yet migrated -- but the SAMPLE COUNT is no longer part
    # of the experiment. It is pinned by the ensemble contract
    # (tests/test_ensemble_configs.py::test_declared_modelset_and_sample_counts_match_reality),
    # not by the roster foundation pins that this model is exempt from.
    'n_posterior_samples': 4,
    'n_head_samples': 1,
    'rollout_feedback': 'mean',
        'evaluation_mode': 'stochastic',
        'aggregate_method': 'arithmetic_mean',
        'skip_predictions_delivery': True,
        'min_free_disk_gb': 10.0,
    }
    return hyperparameters
