import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from experiments import rule_aging
from experiments.collect_samples import read_manifest
from experiments.tests.test_eval_detection import encrypted_zip

MONTHS = [f"2024-{month:02d}" for month in range(1, 13)]


def package(rule: str) -> bytes:
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr(rule_aging.MEMBER, rule)
    return content.getvalue()


def rule(name: str, text: str, meta: str = "score = 75") -> str:
    return f'rule {name} {{ meta: {meta} strings: $a = "{text}" condition: $a }}\n'


def scan_rows(detected, samples_per_month: int = 10, label: str = "malicious") -> list[dict]:
    """Make one row per sample and monthly release; `detected` decides by lag and number."""
    rows = []
    for sample_month, first_seen in enumerate(MONTHS):
        for number in range(samples_per_month):
            for release_month, release in enumerate(MONTHS):
                hit = detected(sample_month - release_month, number)
                rows.append(
                    {
                        "sha256": f"{first_seen}-{number}",
                        "label": label,
                        "family": f"Family{number}",
                        "first_seen": f"{first_seen}-15 00:00:00",
                        "release": release.replace("-", "") + "28",
                        "status": "ok",
                        "written": str(int(hit)),
                        "generated": "0",
                    }
                )
    return rows


class RecordedReleaseTests(unittest.TestCase):
    def test_one_release_is_recorded_for_every_month(self):
        releases = rule_aging.load_releases()
        months = [f"{release[:4]}-{release[4:6]}" for release in releases]
        expected = [f"{year}-{month:02d}" for year in (2024, 2025, 2026) for month in range(1, 13)]
        self.assertEqual(months, expected)
        self.assertTrue(all(len(sha256) == 64 for sha256 in releases.values()))


class AnalysisTests(unittest.TestCase):
    def curve(self, result: dict, kind: str = "any") -> dict[int, float]:
        return {row["lag"]: row["value"] for row in result["curve"] if row["kind"] == kind}

    def test_known_decay_is_recovered(self):
        # 9 of 10 files are found with hindsight, then one fewer for every month of age.
        result = rule_aging.analyze(
            scan_rows(lambda lag, number: number < (9 if lag <= 0 else 9 - lag)), None, 1
        )
        curve = self.curve(result)
        self.assertAlmostEqual(curve[-3], 0.9)
        self.assertAlmostEqual(curve[1], 0.8)
        self.assertAlmostEqual(curve[6], 0.3)
        self.assertEqual(set(self.curve(result, "generated").values()), {0.0})
        change = {row["lag"]: row for row in result["change_from_lag_1"] if row["kind"] == "any"}
        self.assertAlmostEqual(change[3]["value"], -0.2)
        self.assertAlmostEqual(change[6]["value"], -0.5)
        hindsight = result["hindsight"][0]
        self.assertAlmostEqual(hindsight["release_before_sample"]["value"], 0.8)
        self.assertAlmostEqual(hindsight["newest_release"]["value"], 0.9)
        self.assertAlmostEqual(hindsight["difference"]["value"], 0.1)
        self.assertLessEqual(hindsight["difference"]["low"], 0.1)
        self.assertGreaterEqual(hindsight["difference"]["high"], 0.1)
        self.assertIn("| any | 6 |", rule_aging.format_report(result))

    def test_harder_months_do_not_look_like_decay(self):
        rows = scan_rows(lambda _lag, number: number < 8)
        for row in rows:
            if row["first_seen"] >= "2024-07":
                row["written"] = "0"
        result = rule_aging.analyze(rows, None, 1)
        self.assertLess(self.curve(result)[9], self.curve(result)[1])
        for row in result["change_from_lag_1"]:
            self.assertEqual(row["value"], 0)

    def test_interval_resamples_families(self):
        # One family decides half of the files, so the interval must stay wide.
        rows = scan_rows(lambda _lag, number: number < 5, samples_per_month=10)
        for row in rows:
            row["family"] = "Large" if row["sha256"].endswith(tuple("01234")) else row["sha256"]
        grouped = rule_aging.analyze(rows, None, 1)["hindsight"][0]["release_before_sample"]
        for row in rows:
            row["family"] = "unknown"
        single = rule_aging.analyze(rows, None, 1)["hindsight"][0]["release_before_sample"]
        self.assertGreater(grouped["high"] - grouped["low"], 2 * (single["high"] - single["low"]))

    def test_failed_scans_are_left_out(self):
        rows = scan_rows(lambda _lag, _number: True)
        for row in rows:
            if row["sha256"].endswith("-3"):
                row.update(status="TimeoutError", written="0")
        result = rule_aging.analyze(rows, None, 1)
        self.assertEqual(result["scan_errors"], 12 * 12)
        self.assertEqual(self.curve(result)[1], 1)

    def test_model_overlap_and_false_positives(self):
        rows = scan_rows(lambda _lag, number: number < 4)
        rows += scan_rows(lambda lag, number: lag == 0 and number == 0, label="benign")
        for row in rows[len(rows) // 2 :]:
            row["sha256"] = "benign-" + row["sha256"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["sha256", "label", "config", "verdict", "errors"])
                for month in MONTHS:
                    for number in range(10):
                        verdict = "suspicious" if number >= 3 else "clean"
                        writer.writerow([f"{month}-{number}", "malicious", "ml", verdict, ""])
            result = rule_aging.analyze(rows, path, 1)
        values = {name: round(row["value"], 3) for name, row in result["with_model"].items()}
        self.assertEqual(
            values,
            {"rules": 0.4, "model": 0.7, "either": 1.0, "only_rules": 0.3, "only_model": 0.6},
        )
        self.assertEqual({row["count"] for row in result["false_positives"]}, {1})


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.releases = self.folder / "releases"
        self.releases.mkdir()
        packages = {
            "20240128": package(rule("Old", "marker")),
            "20240225": package(
                rule("Old", "marker") + rule("Auto", "other", 'signator_config = "x"')
            ),
        }
        self.recorded = {}
        for release, content in packages.items():
            (self.releases / f"{release}.zip").write_bytes(content)
            self.recorded[release] = hashlib.sha256(content).hexdigest()
        self.samples = self.folder / "samples"
        self.samples.mkdir()
        lines = ["sha256,group,file_type,family,first_seen"]
        for content in (b"marker", b"other", b"nothing"):
            sha256 = hashlib.sha256(content).hexdigest()
            (self.samples / f"{sha256}.zip").write_bytes(encrypted_zip(content))
            lines.append(f"{sha256},pe,exe,Test,2024-02-10 00:00:00")
        (self.samples / "manifest.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.args = Namespace(
            releases=self.releases,
            malicious=self.samples,
            benign=None,
            output=self.folder / "out",
            group="pe",
            seed=1,
            allow_network=True,
        )

    def scan(self):
        with (
            patch("experiments.rule_aging.load_releases", return_value=self.recorded),
            patch("experiments.rule_aging.require_linux"),
            patch("builtins.print"),
        ):
            rule_aging.scan(self.args)
        return read_manifest(self.args.output / "scans.csv")

    def test_every_sample_is_scanned_with_every_release_once(self):
        rows = self.scan()
        self.assertEqual(len(rows), 6)
        found = {
            (row["release"], row["written"], row["generated"], row["rules"])
            for row in rows
            if row["rules"]
        }
        self.assertEqual(
            found,
            {
                ("20240128", "1", "0", "Old"),
                ("20240225", "1", "0", "Old"),
                ("20240225", "0", "1", "Auto"),
            },
        )
        self.assertEqual(self.scan(), rows)

    def test_changed_release_is_rejected(self):
        (self.releases / "20240128.zip").write_bytes(package(rule("New", "marker")))
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            self.scan()

    def test_malware_needs_a_disconnected_machine(self):
        self.args.allow_network = False
        with (
            patch("experiments.rule_aging.has_default_route", return_value=True),
            self.assertRaisesRegex(SystemExit, "Disconnect"),
        ):
            self.scan()

    def test_report_files_are_written(self):
        self.scan()
        with patch("builtins.print"):
            rule_aging.report(Namespace(output=self.args.output, ml=None, seed=1))
        result = json.loads((self.args.output / "aging.json").read_text(encoding="utf-8"))
        self.assertEqual(result["malicious_files"], 3)
        self.assertTrue((self.args.output / "curve.csv").exists())


if __name__ == "__main__":
    unittest.main()
