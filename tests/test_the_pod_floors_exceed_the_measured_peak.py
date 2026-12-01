"""A hardware floor BELOW the measured peak is worse than no floor at all.

⛔ WHAT THIS CAUGHT, 2026-12-01. `pod_run_chrome_box.sh` enforced `MEM_FLOOR_GB=80` while the
only completed FULL run of that script — members, pool and reconcile in one invocation —
recorded `PEAK anon: 82973MiB` in its own MANIFEST. That is 81.03 GiB. So a box reporting 80 or
81 GiB **passed the preflight** and would then have died after roughly three hours of paid
member training: precisely the failure the preflight exists to prevent, in the one direction
that costs money.

The old floor was not careless. It was set against 68.2 GiB, the 2026-10-28 probe figure, which
re-ran only pool and reconcile over already-trained members and was explicitly labelled a lower
bound. A floor derived from a lower bound is itself a lower bound, and nothing was watching the
gap between it and the next measurement.

⚠️ This asserts the RELATION, not the literals. A test that pinned `MEM_FLOOR_GB == 84` would
pass forever while a new run measured 90, which is the same blindness in a new costume. What
must hold is: the floor is strictly above the highest peak this repository has recorded.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "podrun" / "pod_run_chrome_box.sh"

#: ⛔ THE MEASURED PEAK, PINNED HERE because the file it came from CANNOT be tracked:
#: `.gitignore:82` ignores every file named `MANIFEST`, so
#: `reports/2026-12-01_chrome_box_delivery_record/MANIFEST` exists on the operator's machine
#: and nowhere else. CI has no copy, and a first version of this test read it directly and
#: went red on the runner for that reason.
#:
#: ⚠️ That gitignore line is also the ROOT of the bug this test exists for. The measurement
#: that invalidated the old 80 GiB floor sat in a file the repository is configured not to
#: see, so nothing could connect it to the floor it contradicted. Pinning the number here is
#: what puts the measurement inside the repository; it is not a workaround for the test.
#:
#: PROVENANCE — the 2026-12-01 run (`chrome_box_forecasting_20261201_044415`), members + pool +
#: reconcile in ONE invocation, which is what pod_run_chrome_box.sh does. Its MANIFEST reads:
#:     PEAK anon:  83410MiB  <- THE REQUIREMENT. Size a box from this and nothing else.
#:     pool:       27G
#: 83410 MiB / 1024 = 81.46 GiB. It supersedes the 2026-11-02 run's 82973 MiB (81.03 GiB):
#: two full runs of the same configuration, 437 MiB (0.5%) apart, and the higher one is kept.
#:
#: TO UPDATE: a later full run's MANIFEST supersedes these. Change the two numbers and say
#: which run they came from — do not widen the assertions instead.
MEASURED_PEAK_MIB = 83410
MEASURED_POOL_GB = 27
RUN_THEY_CAME_FROM = "2026-12-01"

MIB_PER_GIB = 1024

#: Read as a cross-check WHERE IT EXISTS — the operator's machine — and skipped where it does
#: not, which is everywhere else. It can never be the only source; see above.
MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "2026-12-01_chrome_box_delivery_record"
    / "MANIFEST"
)


def _floor(name: str) -> int:
    match = re.search(rf"^{name}=(\d+)", SCRIPT.read_text(), re.M)
    assert match, f"{name} is not set in {SCRIPT.name}; the preflight cannot refuse anything"
    return int(match.group(1))


def _measured_peak_gib() -> float:
    return MEASURED_PEAK_MIB / MIB_PER_GIB


def test_the_pinned_peak_still_matches_the_manifest_where_the_manifest_exists() -> None:
    """On the operator's machine the MANIFEST is present, so the pinned number is checked
    against it rather than trusted. On CI it is absent and this is the only test that notices.

    ⚠️ This is a cross-check, NOT the source. A test that required the file would be red on
    every machine but one, and a guard that cannot run where it matters is not a guard.
    """
    if not MANIFEST.is_file():
        import pytest

        pytest.skip(
            f"{MANIFEST.name} is gitignored (.gitignore:82) and absent here — the pinned "
            f"figure from the {RUN_THEY_CAME_FROM} run is the source, and the assertions "
            f"below do not depend on this file"
        )
    text = MANIFEST.read_text()
    peak = re.search(r"^PEAK anon:\s*(\d+)MiB", text, re.M)
    pool = re.search(r"^pool:\s*(\d+)G", text, re.M)
    assert peak and int(peak.group(1)) == MEASURED_PEAK_MIB, (
        f"the MANIFEST's PEAK anon no longer matches the pinned {MEASURED_PEAK_MIB} MiB. If a "
        f"newer run produced it, update MEASURED_PEAK_MIB and RUN_THEY_CAME_FROM together."
    )
    assert pool and int(pool.group(1)) == MEASURED_POOL_GB, (
        f"the MANIFEST's pool size no longer matches the pinned {MEASURED_POOL_GB} G."
    )


def test_the_memory_floor_is_strictly_above_the_measured_peak() -> None:
    """The defect itself. 80 < 81.03 was the state on 2026-12-01."""
    floor = _floor("MEM_FLOOR_GB")
    peak = _measured_peak_gib()
    assert floor > peak, (
        f"MEM_FLOOR_GB={floor} but the measured full-run peak is {peak:.2f} GiB. A box at "
        f"{floor} GiB passes this preflight and then dies after ~3 h of paid member training. "
        f"Raise the floor above {peak:.2f} with headroom — kernel reclaim degrades a run long "
        f"before it OOMs (the 31 GB machine collapsed 25x and ran for eight hours)."
    )


def test_the_memory_floor_leaves_real_headroom_not_just_a_pass() -> None:
    """Fitting is not the property; headroom is. A floor one gigabyte over the peak satisfies
    the test above and still rents a machine that thrashes."""
    floor = _floor("MEM_FLOOR_GB")
    peak = _measured_peak_gib()
    assert floor - peak >= 2, (
        f"MEM_FLOOR_GB={floor} is only {floor - peak:.2f} GiB above the measured peak of "
        f"{peak:.2f} GiB. That is fit, not headroom."
    )


def test_the_memory_floor_still_admits_the_class_that_completed() -> None:
    """A floor that refuses the hardware the run actually finished on is a floor nobody can
    satisfy, and the next operator will edit it out rather than rent a bigger box."""
    assert _floor("MEM_FLOOR_GB") <= 87, (
        "MEM_FLOOR_GB now exceeds 87, the class that completed the 2026-11-02 run "
        "(MANIFEST: 'box reported 87GB'). If a newer measurement justifies that, update this "
        "test and the guide together — but check first that any machine can satisfy it."
    )


def test_the_disk_floor_covers_the_pool_and_its_delivered_copy() -> None:
    """The pool is written once and copied once for retrieval, so the floor must hold both.
    `pool: 27G` is the measured on-disk size; parquet compression bought nothing against the
    26.7 GiB raw arithmetic."""
    pool_gb = MEASURED_POOL_GB
    floor = _floor("DISK_FLOOR_GB")
    assert floor >= 2 * pool_gb, (
        f"DISK_FLOOR_GB={floor} does not cover the pool ({pool_gb} G) plus its deliver/ copy "
        f"({pool_gb} G). A disk that fills during the final copy loses the run at the last "
        f"step, after everything is paid for."
    )


def test_phase_ones_floor_is_not_used_for_phase_two() -> None:
    """The mistake in the other direction, which produced views-models#648: chrome_crate is
    country-month — 96 MB of pool, ~2 MB peak RSS per member, 7 minutes — and its floor of 16
    must never size the pgm box."""
    chain = REPO / "tools" / "podrun" / "pod_run_crafd_chain.sh"
    phase_one = re.search(r"^MEM_FLOOR_GB=(\d+)", chain.read_text(), re.M)
    assert phase_one, "phase 1 sets no memory floor"
    assert int(phase_one.group(1)) < _floor("MEM_FLOOR_GB"), (
        "phase 1's floor is not below phase 2's, which means one of them is using the other "
        "phase's figure. A cm floor against a pgm peak rents a machine that dies after the "
        "training is paid for; a pgm floor against a cm job rents 87 GiB for seven minutes."
    )
