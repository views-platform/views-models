# The #729 ranking experiment's real run: five pods, one seed pair each

Simon's plan (2026-12-04): five pods. Each pod trains one seed's count model and ranker
(`<seed>_counter`, then `<seed>_ranker`) for 300 lessons on the calibration partition, through the
unmodified `tools/podrun/pod_run_model.sh`. The configs, including the views-hydranet >= 0.1.16 floor,
are on `development` (#781, #784, #785).

| file | runs on | does |
|---|---|---|
| `launch_pod.sh <seed> <host> <port>` | laptop | refuses a used pod; sends only the data-server netrc entry; caps zstd -T0 at 16 threads; clones views-models at `$COMMIT` (default 6946609d); starts the driver |
| `realrun_driver.sh <seed>` | pod | runs both models; requires views-hydranet **exactly 0.1.16** (retries on PyPI lag); fingerprints each pull; then slices the gate, extracts step 1, copies `trajectory.csv` into `deliver/<model>/` |
| `data_fingerprint.py` | pod | the pulled data's content: rows, months, per-target sum/max/positives, and a hash over the three target columns |
| `extract_step1.py` | pod | `step1/step1_predictions.parquet` (body score and gate, 16 draws and the mean, per cell × origin × target) and `step1/step1_truth.parquet`, keyed by (month_id, priogrid_id) |
| `watch_pods.sh pods.txt` | laptop | every 5 minutes copies each pod's `deliver/` home, compares all ten fingerprints, and writes `ALERT.txt` the moment one differs |

The queryset digest in a pull's provenance sidecar proves only that the request was the same. That is why the content is fingerprinted.

Nothing here computes a skill metric. Harrell's C is computed by the views-hydranet session's prereg script, from the step-1 files.
