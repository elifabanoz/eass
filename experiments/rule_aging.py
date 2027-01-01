"""Measure how YARA Forge releases detect malware first seen before and after their release date.

Every sample is scanned with one release per month. The lag is the sample month minus the release
month: a lag of 1 or more means that the rules could not know the sample.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yara

from eass.update_yara import MAX_COMPRESSED_BYTES, MAX_UNCOMPRESSED_BYTES, MEMBER
from experiments.collect_samples import UNKNOWN_FAMILY, read_manifest
from experiments.eval_common import GROUPS, require_linux, wilson
from experiments.eval_detection import find_benign, has_default_route, unpack_sample

RELEASES_PATH = Path(__file__).with_name("forge_releases.json")
URL = "https://github.com/YARAHQ/yara-forge/releases/download/{}/yara-forge-rules-core.zip"
FIELDS = (
    "sha256",
    "label",
    "family",
    "first_seen",
    "release",
    "status",
    "written",
    "generated",
    "score",
    "rules",
)
KINDS = ("any", "written", "generated")
SCAN_SECONDS = 30
BOOTSTRAPS = 2000
DECAY_LAGS = (3, 6, 12, 18, 24)


def load_releases() -> dict[str, str]:
    return json.loads(RELEASES_PATH.read_text(encoding="utf-8"))


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for release, expected in load_releases().items():
        target = directory / f"{release}.zip"
        if target.exists():
            content = target.read_bytes()
        else:
            with urllib.request.urlopen(URL.format(release), timeout=90) as response:
                content = response.read(MAX_COMPRESSED_BYTES + 1)
        if hashlib.sha256(content).hexdigest() != expected:
            raise SystemExit(f"Release {release} does not match its recorded SHA-256")
        target.write_bytes(content)
    print(f"{len(load_releases())} releases are ready in {directory}")


def compile_release(path: Path, expected: str) -> yara.Rules:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise SystemExit(f"{path.name} does not match its recorded SHA-256")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if archive.getinfo(MEMBER).file_size > MAX_UNCOMPRESSED_BYTES:
            raise SystemExit(f"{path.name} is too large")
        return yara.compile(source=archive.read(MEMBER).decode("utf-8"))


def is_generated(meta: dict) -> bool:
    """Tell whether a rule was made by YARA-Signator for Malpedia and not by an analyst."""
    return "signator_config" in meta or "malpedia_rule_date" in meta


def scan_release(rules: yara.Rules, content: bytes) -> dict:
    try:
        matches = rules.match(data=content, timeout=SCAN_SECONDS)
    except yara.Error as exc:
        return {
            "status": type(exc).__name__,
            "written": 0,
            "generated": 0,
            "score": "",
            "rules": "",
        }
    generated = [is_generated(match.meta) for match in matches]
    return {
        "status": "ok",
        "written": int(not all(generated)),
        "generated": int(any(generated)),
        "score": max((match.meta.get("score", 0) for match in matches), default=""),
        "rules": " ".join(sorted(match.rule for match in matches)),
    }


def iter_samples(malicious: Path | None, benign: Path | None, group: str, seed: int) -> Iterator:
    if malicious:
        for row in read_manifest(malicious / "manifest.csv"):
            if row["group"] == group:
                sample = {key: row[key] for key in ("sha256", "family", "first_seen")}
                source = malicious / f"{row['sha256']}.zip"
                yield (
                    {**sample, "label": "malicious"},
                    lambda s=source, h=row["sha256"]: unpack_sample(s, h),
                )
    if benign:
        limits = {name: 3000 if name == group else 0 for name in GROUPS}
        for _, path in find_benign(benign, limits, seed):
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            sample = {"sha256": sha256, "family": "", "first_seen": "", "label": "benign"}
            yield sample, path.read_bytes


def finished_samples(path: Path, releases: int) -> set[str]:
    counts = defaultdict(set)
    for row in read_manifest(path):
        counts[row["sha256"]].add(row["release"])
    return {sha256 for sha256, found in counts.items() if len(found) == releases}


def scan(args: argparse.Namespace) -> None:
    require_linux()
    if (
        args.malicious
        and not args.allow_network
        and has_default_route(Path("/proc/net/route").read_text(encoding="ascii"))
    ):
        raise SystemExit("Disconnect the virtual machine from the network first")
    releases = {
        release: compile_release(args.releases / f"{release}.zip", expected)
        for release, expected in load_releases().items()
    }
    print(f"Compiled {len(releases)} releases", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "scans.csv"
    done = finished_samples(target, len(releases))
    is_new = not target.exists()
    scanned = unreadable = 0
    with (
        target.open("a", encoding="utf-8", newline="") as output,
        ThreadPoolExecutor(max_workers=os.cpu_count()) as pool,
    ):
        if is_new:
            csv.DictWriter(output, FIELDS).writeheader()
        for sample, load in iter_samples(args.malicious, args.benign, args.group, args.seed):
            if sample["sha256"] in done:
                continue
            done.add(sample["sha256"])
            try:
                content = load()
            except Exception as exc:
                unreadable += 1
                print(f"Skipped {sample['sha256'][:12]}: {type(exc).__name__}", flush=True)
                continue
            results = pool.map(
                lambda rules, data=content: scan_release(rules, data), releases.values()
            )
            buffer = io.StringIO(newline="")
            csv.DictWriter(buffer, FIELDS).writerows(
                {**sample, "release": release, **result}
                for release, result in zip(releases, results, strict=True)
            )
            output.write(buffer.getvalue())
            output.flush()
            scanned += 1
            if scanned % 100 == 0:
                print(f"Scanned {scanned} files", flush=True)
    print(f"Scanned {scanned} files, {unreadable} unreadable")


def month_index(value: str) -> int:
    digits = value.replace("-", "")
    return int(digits[:4]) * 12 + int(digits[4:6]) - 1


class Scans:
    """Detection results as arrays with one row per sample and one column per release."""

    def __init__(self, rows: list[dict], label: str):
        self.releases = sorted({row["release"] for row in rows})
        columns = {release: index for index, release in enumerate(self.releases)}
        rows = [row for row in rows if row["label"] == label]
        self.samples = sorted({row["sha256"] for row in rows})
        positions = {sha256: index for index, sha256 in enumerate(self.samples)}
        shape = (len(self.samples), len(self.releases))
        self.valid = np.zeros(shape, dtype=bool)
        self.hits = {kind: np.zeros(shape, dtype=bool) for kind in KINDS}
        self.month = np.zeros(len(self.samples), dtype=int)
        self.errors = 0
        families = [""] * len(self.samples)
        for row in rows:
            place = positions[row["sha256"]], columns[row["release"]]
            self.valid[place] = row["status"] == "ok"
            self.hits["written"][place] = row["written"] == "1"
            self.hits["generated"][place] = row["generated"] == "1"
            if row["first_seen"]:
                self.month[place[0]] = month_index(row["first_seen"])
            families[place[0]] = row["family"]
        self.hits["any"] = self.hits["written"] | self.hits["generated"]
        self.errors = int(shape[0] * shape[1] - self.valid.sum())
        # Samples of one family are not independent, so they are resampled together.
        clusters = [
            sha256 if family in {"", UNKNOWN_FAMILY} else f"family:{family}"
            for sha256, family in zip(self.samples, families, strict=True)
        ]
        names, self.cluster = np.unique(clusters, return_inverse=True)
        self.clusters = len(names)

    def at_lag(self, lag: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the release column for each sample at a lag, and where it exists."""
        months = np.array([month_index(release) for release in self.releases])
        columns = np.full(len(self.samples), -1)
        for column, month in enumerate(months):
            columns[self.month - month == lag] = column
        present = columns >= 0
        present[present] = self.valid[np.flatnonzero(present), columns[present]]
        return columns, present


class Bootstrap:
    def __init__(self, scans: Scans, seed: int):
        self.scans = scans
        generator = np.random.default_rng(seed)
        size = scans.clusters
        self.weights = generator.multinomial(size, np.full(size, 1 / size), size=BOOTSTRAPS)

    def mean(self, values: np.ndarray, use: np.ndarray) -> dict:
        """Return a mean over samples with a 95% interval that resamples families."""
        cluster = self.scans.cluster[use]
        totals = np.bincount(cluster, weights=values[use], minlength=self.scans.clusters)
        counts = np.bincount(cluster, minlength=self.scans.clusters)
        sizes = self.weights @ counts
        estimates = (self.weights @ totals)[sizes > 0] / sizes[sizes > 0]
        low, high = np.percentile(estimates, [2.5, 97.5])
        return {
            "samples": int(use.sum()),
            "clusters": int((counts > 0).sum()),
            "value": float(values[use].mean()),
            "low": float(low),
            "high": float(high),
        }


def detection(scans: Scans, kind: str, columns: np.ndarray, present: np.ndarray) -> np.ndarray:
    found = np.zeros(len(scans.samples))
    rows = np.flatnonzero(present)
    found[rows] = scans.hits[kind][rows, columns[rows]]
    return found


def read_ml(path: Path, samples: list[str]) -> tuple[np.ndarray, np.ndarray]:
    flagged = {
        row["sha256"]: row["verdict"] in {"malicious", "suspicious"}
        for row in read_manifest(path)
        if row["config"] == "ml" and row["label"] == "malicious" and "ml" not in row["errors"]
    }
    present = np.array([sha256 in flagged for sha256 in samples])
    return np.array([float(flagged.get(sha256, False)) for sha256 in samples]), present


def analyze(rows: list[dict], ml_path: Path | None, seed: int) -> dict:
    scans = Scans(rows, "malicious")
    result = {"malicious_files": len(scans.samples), "scan_errors": scans.errors}
    if scans.samples:
        bootstrap = Bootstrap(scans, seed)
        months = [month_index(release) for release in scans.releases]
        lags = range(int(scans.month.min()) - max(months), int(scans.month.max()) - min(months) + 1)
        columns_1, present_1 = scans.at_lag(1)
        result["curve"] = []
        result["change_from_lag_1"] = []
        for kind in KINDS:
            base = detection(scans, kind, columns_1, present_1)
            for lag in lags:
                columns, present = scans.at_lag(lag)
                if not present.any():
                    continue
                found = detection(scans, kind, columns, present)
                result["curve"].append({"kind": kind, "lag": lag, **bootstrap.mean(found, present)})
                both = present & present_1
                if lag in DECAY_LAGS and both.any():
                    result["change_from_lag_1"].append(
                        {"kind": kind, "lag": lag, **bootstrap.mean(found - base, both)}
                    )
        # The newest release may contain rules written after a sample was found.
        last = np.full(len(scans.samples), len(scans.releases) - 1)
        older = scans.valid[:, -1] & present_1 & (scans.month <= max(months))
        if older.any():
            result["hindsight"] = []
            for kind in KINDS:
                base = detection(scans, kind, columns_1, present_1)
                newest = detection(scans, kind, last, older)
                result["hindsight"].append(
                    {
                        "kind": kind,
                        "release_before_sample": bootstrap.mean(base, older),
                        "newest_release": bootstrap.mean(newest, older),
                        "difference": bootstrap.mean(newest - base, older),
                    }
                )
        if ml_path:
            model, has_model = read_ml(ml_path, scans.samples)
            use = has_model & present_1
            if use.any():
                rules = detection(scans, "any", columns_1, present_1)
                result["with_model"] = {
                    "rules": bootstrap.mean(rules, use),
                    "model": bootstrap.mean(model, use),
                    "either": bootstrap.mean(np.maximum(rules, model), use),
                    "only_rules": bootstrap.mean(rules * (1 - model), use),
                    "only_model": bootstrap.mean(model * (1 - rules), use),
                }
    benign = Scans(rows, "benign")
    result["benign_files"] = len(benign.samples)
    if benign.samples:
        result["false_positives"] = []
        for column, release in enumerate(benign.releases):
            valid = benign.valid[:, column]
            hits, total = int(benign.hits["any"][valid, column].sum()), int(valid.sum())
            low, high = wilson(hits, total)
            result["false_positives"].append(
                {"release": release, "files": total, "count": hits, "low": low, "high": high}
            )
    return result


def format_report(result: dict) -> str:
    def cell(value: dict) -> str:
        return f"{value['value']:.1%} ({value['low']:.1%} to {value['high']:.1%})"

    lines = [
        "# YARA rule aging",
        "",
        (
            f"Malicious files: {result['malicious_files']}. Benign files: {result['benign_files']}. "
            f"Failed scans of malicious files: {result['scan_errors']}."
        ),
        "",
        (
            "The lag is the sample month minus the release month. Ranges are 95% intervals from a "
            "bootstrap that resamples malware families."
        ),
    ]
    if "hindsight" in result:
        lines += [
            "",
            "## Effect of using current rules on older samples",
            "",
            "| Rules | Release before the sample | Newest release | Difference |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in result["hindsight"]:
            lines.append(
                f"| {row['kind']} | {cell(row['release_before_sample'])} "
                f"| {cell(row['newest_release'])} | {cell(row['difference'])} |"
            )
    if result.get("change_from_lag_1"):
        lines += [
            "",
            "## Change from lag 1 on the same samples",
            "",
            "| Rules | Lag | Files | Change |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in result["change_from_lag_1"]:
            lines.append(f"| {row['kind']} | {row['lag']} | {row['samples']} | {cell(row)} |")
    if "with_model" in result:
        lines += ["", "## Rules from the month before and the ML model", "", "| | Detected |"]
        lines.append("| --- | ---: |")
        for name, value in result["with_model"].items():
            lines.append(f"| {name.replace('_', ' ')} | {cell(value)} |")
    if "false_positives" in result:
        worst = max(result["false_positives"], key=lambda row: row["count"])
        lines += [
            "",
            "## Benign files",
            "",
            (
                f"The release with the most matches is {worst['release']}: {worst['count']} of "
                f"{worst['files']} files (95% interval {worst['low']:.2%} to {worst['high']:.2%})."
            ),
        ]
    return "\n".join(lines) + "\n"


def report(args: argparse.Namespace) -> None:
    rows = read_manifest(args.output / "scans.csv")
    if not rows:
        raise SystemExit("There are no finished scans in this folder")
    result = analyze(rows, args.ml, args.seed)
    (args.output / "aging.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = format_report(result)
    (args.output / "aging.md").write_text(text, encoding="utf-8")
    if "curve" in result:
        with (args.output / "curve.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, list(result["curve"][0]))
            writer.writeheader()
            writer.writerows(result["curve"])
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="download the recorded rule releases")
    fetch_parser.add_argument("--releases", type=Path, required=True)
    scan_parser = commands.add_parser("scan", help="scan every sample with every release")
    scan_parser.add_argument("--releases", type=Path, required=True)
    scan_parser.add_argument("--malicious", type=Path, help="folder made by collect_history")
    scan_parser.add_argument("--benign", type=Path, help="folder with benign files")
    scan_parser.add_argument("--output", type=Path, required=True)
    scan_parser.add_argument("--group", choices=GROUPS, default="pe")
    scan_parser.add_argument("--seed", type=int, default=2027)
    scan_parser.add_argument("--allow-network", action="store_true", help="only for harmless tests")
    report_parser = commands.add_parser("report", help="summarize finished scans")
    report_parser.add_argument("--output", type=Path, required=True)
    report_parser.add_argument("--ml", type=Path, help="results.csv from eval_detection")
    report_parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.releases)
    elif args.command == "scan":
        if not args.malicious and not args.benign:
            parser.error("give --malicious, --benign, or both")
        scan(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
