"""Write the data store's last complete month into the forecasting partitions.

A `config_partitions.py` that carries a module-level ``LAST_COMPLETE_MONTH = <int>``
trains its forecasting run up to that month and forecasts the months after it. This
tool is the only thing that sets the number. It reads it from the views-datafactory
store's published metadata, so the month is the one the data declares complete and
not one worked out from the calendar (ADR-011, amendment of 2026-12-14; #802, #808).

Run it once a month, after the store has been rebuilt with UCDP's new month, and
before any forecasting run:

    python -m tools.partitions.forecast_month              # check only, writes nothing
    python -m tools.partitions.forecast_month --execute    # write, then verify

The check exits non-zero when the store, ``meta/partitions.json`` and the files do not
all name the same month, or when the store cannot be read. A store that cannot be read
is a failure, never a pass.

What it reads: ``<store>/.zmetadata``, one HTTP GET with the ``~/.netrc`` login. The
month and the build that declares it come from that single response. A store whose
``contract_version`` is below 1.1.0 is refused: before that version
``last_valid_month_id`` meant "the last month holding any event", which can be a month
with only a few early events in it.

This is a second small reader of the store beside ``tools/liveness``. It belongs in the
single data adapter of epic #792 once that exists.
"""
import argparse
import base64
import datetime
import json
import netrc
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from tools.partitions.domain import month_id_to_date
from tools.partitions.fileops import discover_partition_files, write_atomic

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_CONSTANT = re.compile(r"^LAST_COMPLETE_MONTH = (\d+)$", re.MULTILINE)
_FIRST_CONTRACT_WITH_COMPLETE_MONTH = (1, 1, 0)
_PARTITIONS_JSON = Path("meta") / "partitions.json"


class StoreRefused(Exception):
    """The store's metadata cannot be used to set the forecasting month."""


@dataclass(frozen=True)
class DeclaredMonth:
    """The last complete month a store build declares, and which build declared it."""

    month: int
    build_commit: str
    build_tag: str
    contract_version: str

    def to_json(self, read_at: str) -> dict:
        return {
            "last_complete_month": self.month,
            "store_build_commit": self.build_commit,
            "store_build_tag": self.build_tag,
            "store_contract_version": self.contract_version,
            "read_at": read_at,
        }


def default_store_url() -> str:
    """The store address the models themselves fetch from."""
    from datafactory_query.defaults import DEFAULT_REMOTE

    return DEFAULT_REMOTE.zarr_url


def read_store_attrs(store_url: str) -> dict:
    """The store's root attributes, from one GET of its consolidated metadata."""
    request = urllib.request.Request(store_url.rstrip("/") + "/.zmetadata")
    host = urlparse(store_url).hostname
    try:
        login = netrc.netrc().authenticators(host) if host else None
    except FileNotFoundError:  # no ~/.netrc: ask without a login and let the store answer
        login = None
    if login is not None:
        user, _, password = login
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        request.add_header("Authorization", f"Basic {token}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["metadata"][".zattrs"]


def declared_month(attrs: dict) -> DeclaredMonth:
    """The month the store declares complete. Raises StoreRefused if it cannot be trusted."""
    missing = [
        key
        for key in ("last_valid_month_id", "build_commit", "build_tag", "contract_version")
        if attrs.get(key) in (None, "")
    ]
    if missing:
        raise StoreRefused(f"the store's metadata has no {', '.join(missing)}")
    contract = str(attrs["contract_version"])
    try:
        parsed = tuple(int(part) for part in contract.split("."))
    except ValueError:
        raise StoreRefused(f"the store's contract_version {contract!r} is not a version number")
    parsed += (0,) * (3 - len(parsed))  # "1.1" means 1.1.0
    if parsed < _FIRST_CONTRACT_WITH_COMPLETE_MONTH:
        raise StoreRefused(
            f"the store is contract {contract} (build {attrs['build_tag']}). Before contract "
            "1.1.0 its last_valid_month_id is the last month holding any event, not the last "
            "complete month. Wait for a newer store build."
        )
    return DeclaredMonth(
        month=int(attrs["last_valid_month_id"]),
        build_commit=str(attrs["build_commit"]),
        build_tag=str(attrs["build_tag"]),
        contract_version=contract,
    )


def carried_month(source: str) -> Optional[int]:
    """The LAST_COMPLETE_MONTH a partition file carries, or None if it carries none."""
    matches = _CONSTANT.findall(source)
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError("more than one LAST_COMPLETE_MONTH assignment")
    return int(matches[0])


def with_month(source: str, month: int) -> str:
    """The same source with LAST_COMPLETE_MONTH set to ``month``."""
    if carried_month(source) is None:
        raise ValueError("no LAST_COMPLETE_MONTH assignment to rewrite")
    return _CONSTANT.sub(f"LAST_COMPLETE_MONTH = {month}", source)


def files_carrying_month(repo_root: Path) -> dict[Path, int]:
    """Every partition file that carries LAST_COMPLETE_MONTH, with the month it carries."""
    carrying = {}
    for path in discover_partition_files(repo_root):
        month = carried_month(path.read_text())
        if month is not None:
            carrying[path] = month
    return carrying


def files_naming_month_unreadably(repo_root: Path) -> list[Path]:
    """Partition files that mention LAST_COMPLETE_MONTH in a form this tool cannot rewrite.

    A trailing comment, a type annotation or an indent hides the assignment from
    `carried_month`. Such a file would be skipped by `--execute` and go stale unseen.
    """
    return [
        path
        for path in discover_partition_files(repo_root)
        if "LAST_COMPLETE_MONTH" in (source := path.read_text()) and carried_month(source) is None
    ]


def recorded_month(repo_root: Path) -> Optional[int]:
    """The month ``meta/partitions.json`` records, or None if it records none yet."""
    canonical = json.loads((repo_root / _PARTITIONS_JSON).read_text())
    return canonical.get("forecasting", {}).get("last_complete_month")


def disagreements(repo_root: Path, month: int) -> list[str]:
    """Every place in the repository that does not name ``month``."""
    found = []
    recorded = recorded_month(repo_root)
    if recorded != month:
        found.append(f"{_PARTITIONS_JSON}: records {recorded}, the store declares {month}")
    carrying = files_carrying_month(repo_root)
    if not carrying:
        found.append("no config_partitions.py carries LAST_COMPLETE_MONTH")
    for path, carried in sorted(carrying.items()):
        if carried != month:
            found.append(f"{path.relative_to(repo_root)}: carries {carried}, the store declares {month}")
    for path in files_naming_month_unreadably(repo_root):
        found.append(
            f"{path.relative_to(repo_root)}: mentions LAST_COMPLETE_MONTH but not as a plain "
            "`LAST_COMPLETE_MONTH = <number>` line, so it cannot be written or checked"
        )
    return found


def write_month(repo_root: Path, declared: DeclaredMonth, read_at: str) -> int:
    """Write the declared month into the canonical JSON and every carrying file."""
    carrying = files_carrying_month(repo_root)
    for path in carrying:
        write_atomic(path, with_month(path.read_text(), declared.month))
    canonical_path = repo_root / _PARTITIONS_JSON
    canonical = json.loads(canonical_path.read_text())
    canonical["forecasting"] = declared.to_json(read_at)
    write_atomic(canonical_path, json.dumps(canonical, indent=2) + "\n")
    return len(carrying)


def main(
    argv: Optional[list[str]] = None,
    repo_root: Optional[Path] = None,
    read_attrs: Callable[[str], dict] = read_store_attrs,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="write the month (default: check only)")
    parser.add_argument("--store-url", default=None, help="store address (default: the one the models use)")
    args = parser.parse_args(argv)
    repo_root = repo_root or _DEFAULT_REPO_ROOT

    try:
        declared = declared_month(read_attrs(args.store_url or default_store_url()))
    except StoreRefused as refused:
        print(f"REFUSED: {refused}")
        return 1
    except Exception as error:  # noqa: BLE001 — an unreadable store must fail the check, whatever the cause
        print(f"REFUSED: the store could not be read ({type(error).__name__}: {error})")
        return 1

    print(
        f"The store declares {declared.month} ({month_id_to_date(declared.month)}) as its last "
        f"complete month.\n  build {declared.build_tag} ({declared.build_commit[:12]}), "
        f"contract {declared.contract_version}"
    )

    if args.execute:
        read_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        written = write_month(repo_root, declared, read_at)
        print(f"Wrote {declared.month} into {written} config_partitions.py files and {_PARTITIONS_JSON}.")

    found = disagreements(repo_root, declared.month)
    if found:
        print(f"MISMATCH: {len(found)} place(s) do not name month {declared.month}:")
        for line in found[:20]:
            print(f"  {line}")
        if len(found) > 20:
            print(f"  ... and {len(found) - 20} more")
        if not args.execute:
            print("Run with --execute to write the store's month.")
        return 1

    carrying = len(files_carrying_month(repo_root))
    print(f"OK: {carrying} config_partitions.py files and {_PARTITIONS_JSON} all name month {declared.month}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
