"""Collect the same number of malware samples for every month from a MalwareBazaar catalog.

Download the full CSV export from https://bazaar.abuse.ch/export/ first. Run this only inside an
isolated virtual machine. Samples stay in their encrypted ZIP files.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import shutil
import time
import urllib.error
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from typing import TextIO

from experiments.collect_samples import (
    FIELDS,
    MAX_FAMILY_SHARE,
    SHA256,
    UNKNOWN_FAMILY,
    download,
    read_manifest,
)
from experiments.eval_common import GROUPS, require_linux

REQUIRED_COLUMNS = {"first_seen_utc", "sha256_hash", "file_type_guess", "signature"}
MIN_FREE_BYTES = 5 * 1024**3


@contextmanager
def open_catalog(path: Path) -> Iterator[TextIO]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".csv")]
            if len(names) != 1:
                raise ValueError("catalog ZIP must contain one CSV file")
            with archive.open(names[0]) as source:
                yield io.TextIOWrapper(source, encoding="utf-8", errors="replace", newline="")
    else:
        with path.open(encoding="utf-8", errors="replace", newline="") as source:
            yield source


def read_catalog(lines: TextIO) -> Iterator[dict]:
    """Read rows of the export, whose column names are in a comment line."""
    columns = None

    def data_lines():
        nonlocal columns
        for line in lines:
            if line.startswith("#"):
                if "sha256_hash" in line:
                    columns = next(csv.reader([line.lstrip("# ")], skipinitialspace=True))
            elif line.strip():
                if columns is None or not set(columns) >= REQUIRED_COLUMNS:
                    raise ValueError("catalog columns are missing")
                yield line

    for values in csv.reader(data_lines(), skipinitialspace=True):
        if len(values) == len(columns):
            yield dict(zip(columns, values, strict=True))


def month_range(start: str, end: str) -> list[str]:
    year, month = map(int, start.split("-"))
    months = []
    while (current := f"{year:04d}-{month:02d}") <= end:
        months.append(current)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    if not months:
        raise ValueError("the first month is after the last month")
    return months


def load_candidates(rows: Iterator[dict], months: list[str], group: str, seed: int) -> dict:
    """Return the candidates of each month in a fixed random order."""
    file_types = set(GROUPS[group])
    candidates = {month: {} for month in months}
    for row in rows:
        month = row["first_seen_utc"][:7]
        sha256 = row["sha256_hash"].lower()
        if (
            month not in candidates
            or row["file_type_guess"] not in file_types
            or not SHA256.fullmatch(sha256)
        ):
            continue
        family = row["signature"]
        candidates[month][sha256] = {
            "sha256": sha256,
            "group": group,
            "file_type": row["file_type_guess"],
            "family": UNKNOWN_FAMILY if family in {"", "n/a"} else family,
            "first_seen": row["first_seen_utc"],
        }
    ordered = {}
    for month, samples in candidates.items():
        ordered[month] = [samples[sha256] for sha256 in sorted(samples)]
        random.Random(f"{seed}:{month}").shuffle(ordered[month])
    return ordered


def plan(
    candidates: dict[str, list[dict]], known: list[dict], unavailable: set[str], per_month: int
) -> Iterator[tuple[dict, "Progress"]]:
    """Yield samples month by month in turns, so a partial collection is still balanced."""
    progress = {month: Progress(per_month) for month in candidates}
    done = {row["sha256"] for row in known} | unavailable
    for row in known:
        month = row["first_seen"][:7]
        if month in progress:
            progress[month].add(row)
    queues = {month: iter(samples) for month, samples in candidates.items()}
    while queues:
        for month in list(queues):
            state = progress[month]
            sample = next(
                (row for row in queues[month] if row["sha256"] not in done and state.allows(row)),
                None,
            )
            if state.full or sample is None:
                del queues[month]
                continue
            yield sample, state


class Progress:
    def __init__(self, target: int):
        self.target = target
        self.family_limit = ceil(target * MAX_FAMILY_SHARE)
        self.count = 0
        self.families = Counter()

    @property
    def full(self) -> bool:
        return self.count >= self.target

    def allows(self, row: dict) -> bool:
        family = row["family"]
        return family == UNKNOWN_FAMILY or self.families[family] < self.family_limit

    def add(self, row: dict) -> None:
        self.count += 1
        self.families[row["family"]] += 1


def check_settings(path: Path, settings: dict) -> None:
    if not path.exists():
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != settings:
        raise SystemExit("The catalog or settings changed. Use a new output folder")


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="full CSV export or its ZIP")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", default="2024-01", help="first month, as YYYY-MM")
    parser.add_argument("--last", default="2026-12", help="last month, as YYYY-MM")
    parser.add_argument("--group", choices=GROUPS, default="pe")
    parser.add_argument("--per-month", type=int, default=300)
    parser.add_argument("--limit", type=int, default=1900, help="downloads in this run")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--dry-run", action="store_true", help="only count the candidates")
    args = parser.parse_args()
    require_linux()
    months = month_range(args.first, args.last)
    with open_catalog(args.catalog) as lines:
        candidates = load_candidates(read_catalog(lines), months, args.group, args.seed)
    if args.dry_run:
        for month, samples in candidates.items():
            families = len({row["family"] for row in samples})
            print(f"{month}: {len(samples)} candidates, {families} families")
        return
    auth_key = os.environ.get("MALWAREBAZAAR_AUTH_KEY")
    if not auth_key:
        raise SystemExit("Set MALWAREBAZAAR_AUTH_KEY first")
    args.output.mkdir(parents=True, exist_ok=True)
    check_settings(
        args.output / "collection.json",
        {
            "catalog_sha256": file_sha256(args.catalog),
            "first": args.first,
            "last": args.last,
            "group": args.group,
            "per_month": args.per_month,
            "seed": args.seed,
        },
    )
    manifest = args.output / "manifest.csv"
    missing = args.output / "unavailable.txt"
    known = read_manifest(manifest)
    unavailable = set(missing.read_text(encoding="ascii").split()) if missing.exists() else set()
    is_new = not manifest.exists()
    stored = requests = 0
    problem = None
    with (
        manifest.open("a", encoding="utf-8", newline="") as output,
        missing.open("a", encoding="ascii") as missing_output,
    ):
        writer = csv.DictWriter(output, FIELDS)
        if is_new:
            writer.writeheader()
        for row, state in plan(candidates, known, unavailable, args.per_month):
            if requests >= args.limit:
                break
            if shutil.disk_usage(args.output).free < MIN_FREE_BYTES:
                problem = "less than 5 GB of disk space is left"
                break
            requests += 1
            try:
                found = download(auth_key, row["sha256"], args.output)
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                problem = str(exc)
                break
            if found:
                writer.writerow(row)
                output.flush()
                state.add(row)
                stored += 1
            else:
                missing_output.write(row["sha256"] + "\n")
                missing_output.flush()
            if requests % 100 == 0:
                print(f"{requests} requests, {stored} stored", flush=True)
            time.sleep(1)
    totals = defaultdict(int)
    for row in read_manifest(manifest):
        totals[row["first_seen"][:7]] += 1
    for month in months:
        print(f"{month}: {totals[month]} of {args.per_month}")
    print(f"Stored {stored} new samples, {sum(totals.values())} in total")
    if problem:
        raise SystemExit(f"Stopped early: {problem}. Run the same command again later")


if __name__ == "__main__":
    main()
