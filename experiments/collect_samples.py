"""Collect recent malware samples from MalwareBazaar for the detection evaluation.

Run this only inside an isolated virtual machine. Samples stay in their encrypted ZIP files.
"""

import argparse
import csv
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

from experiments.eval_common import GROUPS, MAX_SAMPLE_BYTES, require_linux

API = "https://mb-api.abuse.ch/api/v1/"
FIELDS = ("sha256", "group", "file_type", "family", "first_seen")
TARGETS = {"pe": 1000, "script": 250, "office": 250, "pdf": 250}
MAX_FAMILY_SHARE = 0.10
UNKNOWN_FAMILY = "unknown"
SHA256 = re.compile(r"[0-9a-f]{64}")


def call(auth_key: str, limit: int, **fields: str) -> bytes:
    request = urllib.request.Request(
        API,
        data=urllib.parse.urlencode(fields).encode("ascii"),
        headers={"Auth-Key": auth_key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read(limit + 1)
    if len(body) > limit:
        raise ValueError("MalwareBazaar response is too large")
    return body


def list_samples(auth_key: str, file_type: str) -> list[dict]:
    body = call(
        auth_key, 32 * 1024 * 1024, query="get_file_type", file_type=file_type, limit="1000"
    )
    payload = json.loads(body)
    if payload.get("query_status") in {"no_results", "illegal_file_type"}:
        return []
    if payload.get("query_status") != "ok":
        raise ValueError(f"MalwareBazaar returned {payload.get('query_status')}")
    return payload["data"]


def select(
    records: list[dict], known: list[dict], group: str, since: date, batch: int, rng: random.Random
) -> list[dict]:
    """Pick random new samples without letting one named family dominate its group."""
    target = TARGETS[group]
    seen = {row["sha256"] for row in known}
    current = [row for row in known if row["group"] == group]
    families = Counter(row["family"] for row in current)
    room = min(batch, target - len(current))
    chosen = []
    records = sorted(records, key=lambda record: record["sha256_hash"])
    rng.shuffle(records)
    for record in records:
        if len(chosen) >= room:
            break
        sha256 = record["sha256_hash"].lower()
        family = record.get("signature") or UNKNOWN_FAMILY
        if (
            not SHA256.fullmatch(sha256)
            or sha256 in seen
            or date.fromisoformat(record["first_seen"][:10]) < since
            or int(record["file_size"]) > MAX_SAMPLE_BYTES
            or (family != UNKNOWN_FAMILY and families[family] >= target * MAX_FAMILY_SHARE)
        ):
            continue
        seen.add(sha256)
        families[family] += 1
        chosen.append(
            {
                "sha256": sha256,
                "group": group,
                "file_type": record["file_type"],
                "family": family,
                "first_seen": record["first_seen"],
            }
        )
    return chosen


def read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def download(auth_key: str, sha256: str, directory: Path) -> bool:
    body = call(auth_key, MAX_SAMPLE_BYTES * 2, query="get_file", sha256_hash=sha256)
    if not body.startswith(b"PK"):
        status = json.loads(body).get("query_status")
        if status == "file_not_found":
            return False
        raise ValueError(f"MalwareBazaar returned {status}")
    target = directory / f"{sha256}.zip"
    target.write_bytes(body)
    target.chmod(0o400)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--since", type=date.fromisoformat, default=date(2026, 12, 28))
    parser.add_argument("--share", type=float, default=0.25, help="part of each target per run")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    require_linux()
    auth_key = os.environ.get("MALWAREBAZAAR_AUTH_KEY")
    if not auth_key:
        raise SystemExit("Set MALWAREBAZAAR_AUTH_KEY first")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.csv"
    known = read_manifest(manifest)
    rng = random.Random(args.seed + len(known))
    is_new = not manifest.exists()
    with manifest.open("a", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, FIELDS)
        if is_new:
            writer.writeheader()
        for group, file_types in GROUPS.items():
            records = []
            for file_type in file_types:
                records.extend(list_samples(auth_key, file_type))
            batch = max(1, round(TARGETS[group] * args.share))
            chosen = select(records, known, group, args.since, batch, rng)
            stored = 0
            for row in chosen:
                if download(auth_key, row["sha256"], args.output):
                    writer.writerow(row)
                    output.flush()
                    stored += 1
                time.sleep(1)
            total = stored + sum(row["group"] == group for row in known)
            print(f"{group}: {stored} new, {total} of {TARGETS[group]}", flush=True)


if __name__ == "__main__":
    main()
