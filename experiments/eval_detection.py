"""Compare EASS layers on malicious and benign files without running any of them.

Hash lookups are disabled because the samples come from the same source as the hash list.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import random
import socket
import struct
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from eass import pipeline, update_yara
from eass.config import get_settings
from eass.layers.intake import HEAD_BYTES, detect_type, remove_quarantined
from experiments.collect_samples import read_manifest
from experiments.eval_common import GROUPS, MAX_SAMPLE_BYTES, mcnemar, require_linux, wilson

CODE_DIR = Path(pipeline.__file__).resolve().parent
ZIP_PASSWORD = b"infected"
BENIGN_LIMITS = {"pe": 3000, "script": 500, "office": 500, "pdf": 500}
FIELDS = (
    "sha256",
    "label",
    "group",
    "family",
    "first_seen",
    "config",
    "verdict",
    "score",
    "coverage",
    "errors",
    "model",
    "milliseconds",
)
SKIPPED = {"status": "skipped", "reason": "disabled for this comparison"}
LOCAL_RULES = [pipeline.RULE_PATH]
ALL_RULES = [pipeline.RULE_PATH, pipeline.FORGE_RULE_PATH]
# Each value lists the YARA rule files and tells whether the PE layers run.
CONFIGS = {
    "yara_local": (LOCAL_RULES, False, False),
    "yara_all": (ALL_RULES, False, False),
    "ml": (None, True, False),
    "eass": (ALL_RULES, True, True),
}
COMPARISONS = (("yara_all", "yara_local"), ("eass", "yara_all"), ("eass", "ml"), ("eass", "clamav"))


def skip_layer(*_args) -> dict:
    return dict(SKIPPED)


def scan_with(config: str, path: Path, file_type: str, sha256: str) -> dict:
    rules, use_ml, use_pe = CONFIGS[config]
    with ExitStack() as patches:
        patches.enter_context(patch.object(pipeline.hashrep, "check_local", skip_layer))
        patches.enter_context(patch.object(pipeline.hashrep, "check_malwarebazaar", skip_layer))
        if rules is None:
            patches.enter_context(patch.object(pipeline.yara_scan, "scan", skip_layer))
            patches.enter_context(patch.object(pipeline.macros, "analyze", skip_layer))
        else:
            patches.enter_context(patch.object(pipeline, "rule_paths", lambda: rules))
        if not use_ml:
            patches.enter_context(patch.object(pipeline.ml, "analyze", skip_layer))
        if not use_pe:
            patches.enter_context(patch.object(pipeline.pe_static, "analyze", skip_layer))
        return pipeline.run_scan(path, file_type, sha256)


def clamd(address: Path, command: bytes, content: bytes = b"") -> str:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(120)
        connection.connect(str(address))
        connection.sendall(b"z" + command + b"\0")
        if command == b"INSTREAM":
            for start in range(0, len(content), 65536):
                part = content[start : start + 65536]
                connection.sendall(struct.pack(">I", len(part)) + part)
            connection.sendall(struct.pack(">I", 0))
        reply = b""
        while fragment := connection.recv(4096):
            reply += fragment
    return reply.rstrip(b"\0").decode("utf-8", "replace")


def scan_clamav(address: Path, content: bytes) -> dict:
    reply = clamd(address, b"INSTREAM", content)
    if reply.endswith(" FOUND"):
        return {"verdict": "malicious", "score": 100, "coverage": "complete", "layers": {}}
    if reply.endswith(" OK"):
        return {"verdict": "clean", "score": 0, "coverage": "complete", "layers": {}}
    return {
        "verdict": None,
        "score": None,
        "coverage": "partial",
        "layers": {"clamav": {"status": "error"}},
    }


def unpack_sample(path: Path, sha256: str) -> bytes:
    import pyzipper

    with pyzipper.AESZipFile(io.BytesIO(path.read_bytes())) as archive:
        items = archive.infolist()
        if len(items) != 1 or items[0].file_size > MAX_SAMPLE_BYTES:
            raise ValueError("sample ZIP must contain one file within the size limit")
        content = archive.read(items[0], pwd=ZIP_PASSWORD)
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError("sample SHA-256 does not match the manifest")
    return content


def find_benign(directory: Path, limits: dict[str, int], seed: int) -> list[tuple[str, Path]]:
    by_suffix = {suffix: group for group, suffixes in GROUPS.items() for suffix in suffixes}
    found = defaultdict(list)
    for path in sorted(directory.rglob("*")):
        group = by_suffix.get(path.suffix.lower().lstrip("."))
        if (
            group
            and path.is_file()
            and not path.is_symlink()
            and 0 < path.stat().st_size <= MAX_SAMPLE_BYTES
        ):
            found[group].append(path)
    selected = []
    for group in GROUPS:
        random.Random(seed).shuffle(found[group])
        selected.extend((group, path) for path in found[group][: limits[group]])
    return selected


def has_default_route(table: str) -> bool:
    return any(line.split()[1] == "00000000" for line in table.splitlines()[1:] if line.split())


def scan_sample(content: bytes, sample: dict, clamav: Path | None, work: Path) -> list[dict]:
    file_type = detect_type(content[:HEAD_BYTES])
    path = work / sample["sha256"]
    rows = []
    try:
        path.write_bytes(content)
        path.chmod(0o400)
        for config in [*CONFIGS, *(["clamav"] if clamav else [])]:
            if config == "ml" and sample["group"] != "pe":
                continue
            started = time.perf_counter()
            if config == "clamav":
                result = scan_clamav(clamav, content)
            else:
                result = scan_with(config, path, file_type, sample["sha256"])
            layers = result["layers"]
            errors = [name for name, layer in layers.items() if layer.get("status") == "error"]
            rows.append(
                {
                    **sample,
                    "config": config,
                    "verdict": result["verdict"] or "inconclusive",
                    "score": "" if result["score"] is None else result["score"],
                    "coverage": result["coverage"],
                    "errors": " ".join(errors),
                    "model": layers.get("ml", {}).get("feature_set", ""),
                    "milliseconds": round((time.perf_counter() - started) * 1000, 1),
                }
            )
    finally:
        remove_quarantined(path)
    return rows


def rate(hits: int, total: int) -> dict:
    low, high = wilson(hits, total)
    return {"count": hits, "rate": hits / total if total else None, "low": low, "high": high}


def summarize(rows: list[dict]) -> dict:
    tables = []
    cells = defaultdict(list)
    for row in rows:
        cells[row["label"], row["group"], row["config"]].append(row)
    for (label, group, config), items in sorted(cells.items()):
        verdicts = Counter(row["verdict"] for row in items)
        times = sorted(float(row["milliseconds"]) for row in items)
        tables.append(
            {
                "label": label,
                "group": group,
                "config": config,
                "files": len(items),
                "malicious": rate(verdicts["malicious"], len(items)),
                "flagged": rate(verdicts["malicious"] + verdicts["suspicious"], len(items)),
                "inconclusive": rate(verdicts["inconclusive"], len(items)),
                "with_errors": sum(bool(row["errors"]) for row in items),
                "fallback_model": sum(
                    row["model"] not in {"", pipeline.ml.FULL_FEATURE_SET} for row in items
                ),
                "median_milliseconds": times[len(times) // 2],
            }
        )
    flagged = defaultdict(dict)
    for row in rows:
        if row["label"] == "malicious":
            found = row["verdict"] in {"malicious", "suspicious"}
            flagged[row["group"], row["config"]][row["sha256"]] = found
    comparisons = []
    for group in GROUPS:
        for first, second in COMPARISONS:
            left, right = flagged[group, first], flagged[group, second]
            shared = left.keys() & right.keys()
            if not shared:
                continue
            only_first = sum(left[key] and not right[key] for key in shared)
            only_second = sum(right[key] and not left[key] for key in shared)
            comparisons.append(
                {
                    "group": group,
                    "first": first,
                    "second": second,
                    "only_first": only_first,
                    "only_second": only_second,
                    "p_value": mcnemar(only_first, only_second),
                }
            )
    return {"results": tables, "comparisons": comparisons}


def format_tables(summary: dict) -> str:
    def cell(value: dict) -> str:
        return f"{value['rate']:.1%} ({value['low']:.1%}-{value['high']:.1%})"

    lines = ["Flagged means malicious or suspicious. Ranges are 95% confidence intervals.", ""]
    for label, title in (("malicious", "Malicious files"), ("benign", "Benign files")):
        lines += [
            f"## {title}",
            "",
            "| Group | Configuration | Files | Malicious | Flagged | Inconclusive | Errors | Fallback |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in summary["results"]:
            if row["label"] == label:
                lines.append(
                    f"| {row['group']} | {row['config']} | {row['files']} "
                    f"| {cell(row['malicious'])} | {cell(row['flagged'])} "
                    f"| {cell(row['inconclusive'])} | {row['with_errors']} | {row['fallback_model']} |"
                )
        lines.append("")
    lines += [
        "## Malicious files flagged by only one configuration",
        "",
        "| Group | First | Second | Only first | Only second | p |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in summary["comparisons"]:
        lines.append(
            f"| {row['group']} | {row['first']} | {row['second']} | {row['only_first']} "
            f"| {row['only_second']} | {row['p_value']:.3g} |"
        )
    return "\n".join(lines) + "\n"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_run(args: argparse.Namespace) -> dict:
    models = get_settings().model_dir
    return {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": hashlib.sha256(
            b"".join(path.read_bytes() for path in sorted(CODE_DIR.rglob("*.py")))
        ).hexdigest(),
        "forge_release": update_yara.RELEASE,
        "rules": {path.name: file_sha256(path) for path in ALL_RULES},
        "models": {path.name: file_sha256(path) for path in sorted(models.glob("ember_full*"))},
        "clamav": clamd(args.clamd, b"VERSION") if args.clamd else None,
        "seed": args.seed,
    }


def check_setup(args: argparse.Namespace) -> None:
    require_linux()
    if (
        args.malicious
        and not args.allow_network
        and has_default_route(Path("/proc/net/route").read_text(encoding="ascii"))
    ):
        raise SystemExit("Disconnect the virtual machine from the network first")
    if not pipeline.FORGE_RULE_PATH.exists():
        raise SystemExit("Run python -m eass.update_yara first")
    extractor = os.environ.get("EMBER_EXTRACTOR_URL")
    if not extractor:
        raise SystemExit("Set EMBER_EXTRACTOR_URL first")
    with urllib.request.urlopen(extractor.replace("/features", "/health"), timeout=5):
        pass


def iter_samples(args: argparse.Namespace):
    if args.malicious:
        for row in read_manifest(args.malicious / "manifest.csv"):
            sample = {key: row[key] for key in ("sha256", "group", "family", "first_seen")}
            source = args.malicious / f"{row['sha256']}.zip"
            yield (
                {**sample, "label": "malicious"},
                lambda s=source, h=row["sha256"]: unpack_sample(s, h),
            )
    if args.benign:
        for group, path in find_benign(args.benign, BENIGN_LIMITS, args.seed):
            sample = {"sha256": file_sha256(path), "group": group, "family": "", "first_seen": ""}
            yield {**sample, "label": "benign"}, path.read_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--malicious", type=Path, help="folder made by collect_samples")
    parser.add_argument("--benign", type=Path, help="folder with benign files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clamd", type=Path, help="clamd socket path")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--allow-network", action="store_true", help="only for harmless tests")
    args = parser.parse_args()
    if not args.malicious and not args.benign:
        parser.error("give --malicious, --benign, or both")
    check_setup(args)
    logging.disable(logging.WARNING)
    args.output.mkdir(parents=True, exist_ok=True)
    run_path, results_path = args.output / "run.json", args.output / "results.csv"
    run = describe_run(args)
    if run_path.exists():
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        if {**previous, "started": None} != {**run, "started": None}:
            raise SystemExit("Rules, models, or settings changed. Use a new output folder")
    else:
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    done = {row["sha256"] for row in read_manifest(results_path)}
    is_new = not results_path.exists()
    unreadable = scanned = 0
    with (
        tempfile.TemporaryDirectory(prefix="eass-eval-") as work,
        results_path.open("a", encoding="utf-8", newline="") as output,
    ):
        writer = csv.DictWriter(output, FIELDS)
        if is_new:
            writer.writeheader()
        for sample, load in iter_samples(args):
            if sample["sha256"] in done:
                continue
            done.add(sample["sha256"])
            try:
                content = load()
            except Exception as exc:
                unreadable += 1
                print(f"Skipped {sample['sha256'][:12]}: {type(exc).__name__}", flush=True)
                continue
            writer.writerows(scan_sample(content, sample, args.clamd, Path(work)))
            output.flush()
            scanned += 1
            if scanned % 100 == 0:
                print(f"Scanned {scanned} files", flush=True)
    summary = {**summarize(read_manifest(results_path)), "unreadable": unreadable}
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    tables = format_tables(summary)
    (args.output / "summary.md").write_text(tables, encoding="utf-8")
    print(tables)


if __name__ == "__main__":
    main()
