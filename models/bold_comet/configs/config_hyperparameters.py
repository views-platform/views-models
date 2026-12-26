# 2026-12-26, the maintainer's decision for the December FAO delivery: all 12 members forecast with
# threshold_gate, at thresholds 0.02, 0.04, 0.08 and 0.16, three members each. This one: 0.02.
# And 64 draws per member: 8 passes (n_posterior_samples) x 8 trajectories (n_head_samples).
def get_hp_config():
    return {   'time_col': 'month_id',
        # ⛔ `priogrid_id`, not `priogrid_gid`. This is the name the data factory actually
        # emits — measured on a delivered raw pull: `index.names == ['month_id',
        # 'priogrid_id']`, and `priogrid_gid` appears nowhere, as a column or an index level.
        # `id_col` is READ, not merely declared: data_sniffer.py:165 takes it and :168-169
        # indexes the frame with it, and DataSniffer is constructed at
        # hydranet_manager.py:134. These seven last ran in September, before the naming
        # settled, which is why it went unnoticed (views-models#698).
    'id_col': 'priogrid_id',
    'spatial_cols': ['row', 'col'],
    'identity_cols': ['month_id', 'priogrid_id', 'c_id', 'row', 'col'],
    'index_names': ['month_id', 'priogrid_id'],
    'features': ['lr_sb_best', 'lr_ns_best', 'lr_os_best'],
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
    'dropout_rate': 0.125,
    'window_dim': 32,
    'output_channels': 1,
    'weight_init': 'xavier_norm',
    'windows_per_lesson': 3,
    'learning_rate': 0.001,
    'weight_decay': 0.1,
    'scheduler': 'WarmupDecay',
    'warmup_steps': 100,
    'clip_grad_norm': True,
    'torch_seed': 45,
    'np_seed': 45,
    'classification_targets': ['by_sb_best', 'by_ns_best', 'by_os_best'],
    'regression_targets': ['lr_sb_best', 'lr_ns_best', 'lr_os_best'],
    'transformations': {   'log1p': ['lr_sb_best', 'lr_ns_best', 'lr_os_best'],
                           'asinh': [],
                           'identity': []},
    'derivations': {   'binary': [   {'from': 'lr_sb_best', 'to': 'by_sb_best', 'threshold': 0},
                                     {'from': 'lr_ns_best', 'to': 'by_ns_best', 'threshold': 0},
                                     {'from': 'lr_os_best', 'to': 'by_os_best', 'threshold': 0}]},
    'steps': [   1,
                 2,
                 3,
                 4,
                 5,
                 6,
                 7,
                 8,
                 9,
                 10,
                 11,
                 12,
                 13,
                 14,
                 15,
                 16,
                 17,
                 18,
                 19,
                 20,
                 21,
                 22,
                 23,
                 24,
                 25,
                 26,
                 27,
                 28,
                 29,
                 30,
                 31,
                 32,
                 33,
                 34,
                 35,
                 36],
    'time_steps': 36,
    'loss_class': 'weighted_bce',
    'loss_class_alpha': 0.75,
    'loss_class_gamma': 1.5,
    'onset_bias_init': -7.0,
    'ss_schedule': 'linear',
    'ss_warmup_lessons': 10,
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
    'total_lessons': 300,
    'max_ratio': 0.95,
    'min_ratio': 0.05,
    'slope_ratio': 0.75,
    'roof_ratio': 0.7,
    'min_events': 5,
    'sampling_strategy': 'threshold',
    'n_posterior_samples': 8,
    'evaluation_mode': 'stochastic',
    'aggregate_method': 'arithmetic_mean',
    'skip_predictions_delivery': True,
    # 2026-12-26: the plain NB body, not the mixture (nll_softplus_mixture_nb). The maintainer's decision
    # for the December FAO delivery: all 12 members on the body that has run end to end on
    # views-hydranet 0.3.1; the mixture has never run on it.
    'body': 'nll_softplus_nb',
    # views-hydranet ADR-082 (from 0.1.19): refuse a forecast above this many times the
    # largest value of the target in the training months. Required; older versions ignore it.
    'max_forecast_to_training_ratio': 1000,
    'forecast_composition': 'threshold_gate',
    # #465: 0.5 fired on 3-6x too few cells (views-hydranet M75). Measured calibrated τ for
    # this model was 0.18; set BELOW it on purpose — the platform undershoots fatalities
    # even at τ=0, so lean toward firing more. A prior, not a measurement: to be swept.
    'gate_threshold': 0.02,
    'freeze_multitask_balancer': True,
    'freeze_recurrent': 'cell',
    # #484 (views-hydranet 0.1.1): a CPU device is a hard stop, not a banner. A fresh install
    # once resolved a torch this machine's driver could not run and a roster model trained
    # for 6 h 46 m on CPU (views-hydranet#377). CPU training is never intended here.
    'require_cuda': True,
    'n_head_samples': 8,
    'body_supervision': 'all',
    # C-259 / #295: ss_feedback must equal rollout_feedback ('sample') whenever scheduled
    # sampling is active, or training feeds back a different object than inference rolls out
    # on. Scheduled sampling is OFF here now (ss_epsilon_max=0.0), but it was ON at 0.5 when
    # this config was first written, with ss_feedback unset — it defaulted to 'mean' and the
    # config was UNLOADABLE (found 2026-09-07 when the roster emit run could not run this
    # model). The key stays declared so that re-enabling ss can never re-arm C-259.
    'ss_feedback': 'sample',
    'rollout_feedback': 'sample',
    'bn_recalibrate': True,
    'loss_class_pos_weight': 2.0}
