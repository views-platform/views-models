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

#: The MANIFEST of the 2026-11-02 run, the only completed full run of this script. Kept under
#: reports/ as the delivery record, which is why it can be read rather than recalled.
MANIFEST = REPO / "reports" / "2026-11-02_chrome_box_delivery_record" / "MANIFEST"

MIB_PER_GIB = 1024


def _floor(name: str) -> int:
    match = re.search(rf"^{name}=(\d+)", SCRIPT.read_text(), re.M)
    assert match, f"{name} is not set in {SCRIPT.name}; the preflight cannot refuse anything"
    return int(match.group(1))


def _measured_peak_gib() -> float:
    assert MANIFEST.is_file(), (
        f"{MANIFEST} is missing. ⛔ Absence is not a pass (ADR-025): without the delivery "
        f"record there is no measurement to hold the floor against, and this test would "
        f"silently stop checking. Restore it or repoint this test at the newest full run."
    )
    match = re.search(r"^PEAK anon:\s*(\d+)MiB", MANIFEST.read_text(), re.M)
    assert match, (
        "the MANIFEST carries no `PEAK anon:` line, so the figure the floor must exceed "
        "cannot be read. It is the line the run itself labels THE REQUIREMENT."
    )
    return int(match.group(1)) / MIB_PER_GIB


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
    match = re.search(r"^pool:\s*(\d+)G", MANIFEST.read_text(), re.M)
    assert match, "the MANIFEST carries no `pool:` line to size the disk floor against"
    pool_gb = int(match.group(1))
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
