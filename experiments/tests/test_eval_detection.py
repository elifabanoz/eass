import hashlib
import io
import json
import os
import random
import tempfile
import unittest
from argparse import Namespace
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pyzipper

from eass.layers.hashrep import EICAR_PARTS
from experiments import collect_samples, eval_detection
from experiments.eval_common import mcnemar, wilson

EICAR = b"".join(EICAR_PARTS)
EICAR_SHA256 = hashlib.sha256(EICAR).hexdigest()


def record(index: int, family: str | None = None, **changes) -> dict:
    return {
        "sha256_hash": f"{index:064x}",
        "first_seen": "2027-01-05 10:00:00",
        "file_size": 1000,
        "file_type": "exe",
        "signature": family,
        **changes,
    }


def encrypted_zip(content: bytes, password: bytes = b"infected") -> bytes:
    output = io.BytesIO()
    with pyzipper.AESZipFile(output, "w", encryption=pyzipper.WZ_AES) as archive:
        archive.setpassword(password)
        archive.writestr("sample", content)
    return output.getvalue()


class StatisticsTests(unittest.TestCase):
    def test_wilson_interval(self):
        low, high = wilson(800, 1000)
        self.assertAlmostEqual(low, 0.7741, places=3)
        self.assertAlmostEqual(high, 0.8236, places=3)
        self.assertEqual(wilson(0, 3000)[0], 0)

    def test_mcnemar(self):
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(5, 5), 1)
        self.assertAlmostEqual(mcnemar(10, 0), 2 / 2**10)


class CollectionTests(unittest.TestCase):
    def choose(self, records: list[dict], known: list[dict] | None = None, batch: int = 1000):
        return collect_samples.select(
            records, known or [], "pe", date(2026, 12, 28), batch, random.Random(1)
        )

    def test_named_family_is_limited(self):
        records = [record(index, "Common") for index in range(150)]
        records += [record(index, None) for index in range(150, 300)]
        chosen = self.choose(records)
        self.assertEqual(sum(row["family"] == "Common" for row in chosen), 100)
        self.assertEqual(sum(row["family"] == "unknown" for row in chosen), 150)

    def test_old_large_known_and_invalid_samples_are_skipped(self):
        records = [
            record(1, first_seen="2026-12-27 23:59:59"),
            record(2, file_size=21 * 1024 * 1024),
            record(3),
            record(4, sha256_hash="../../escape"),
            record(5),
        ]
        known = [{"sha256": f"{3:064x}", "group": "pe", "family": "A"}]
        self.assertEqual([row["sha256"] for row in self.choose(records, known)], [f"{5:064x}"])

    def test_batch_and_target_are_respected(self):
        records = [record(index) for index in range(2000)]
        self.assertEqual(len(self.choose(records, batch=250)), 250)
        known = [
            {"sha256": f"{index:064x}", "group": "pe", "family": "unknown"} for index in range(990)
        ]
        self.assertEqual(len(self.choose(records, known)), 10)

    def test_collection_stores_encrypted_files(self):
        listing = {"query_status": "ok", "data": [record(1, sha256_hash=EICAR_SHA256)]}

        def call(_key, _limit, **fields):
            if fields["query"] == "get_file":
                return encrypted_zip(EICAR)
            if fields["file_type"] == "exe":
                return json.dumps(listing).encode()
            return b'{"query_status": "no_results"}'

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, {"MALWAREBAZAAR_AUTH_KEY": "test"}),
            patch("sys.argv", ["collect", "--output", temp]),
            patch("experiments.collect_samples.require_linux"),
            patch("experiments.collect_samples.time.sleep"),
            patch("experiments.collect_samples.call", call),
            patch("builtins.print"),
        ):
            collect_samples.main()
            collect_samples.main()
            rows = collect_samples.read_manifest(Path(temp) / "manifest.csv")
            stored = (Path(temp) / f"{EICAR_SHA256}.zip").read_bytes()
        self.assertEqual([row["sha256"] for row in rows], [EICAR_SHA256])
        self.assertNotIn(EICAR, stored)


class EvaluationTests(unittest.TestCase):
    def test_sample_must_match_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.zip"
            path.write_bytes(encrypted_zip(EICAR))
            self.assertEqual(eval_detection.unpack_sample(path, EICAR_SHA256), EICAR)
            with self.assertRaises(ValueError):
                eval_detection.unpack_sample(path, "0" * 64)

    def test_network_check(self):
        header = "Iface Destination Gateway\n"
        self.assertTrue(eval_detection.has_default_route(header + "eth0 00000000 0102A8C0\n"))
        self.assertFalse(eval_detection.has_default_route(header + "docker0 000011AC 00000000\n"))

    def test_malicious_samples_need_a_disconnected_machine(self):
        args = Namespace(malicious=Path("samples"), allow_network=False)
        with (
            patch("experiments.eval_detection.require_linux"),
            patch("experiments.eval_detection.has_default_route", return_value=True),
            patch("experiments.eval_detection.Path.read_text", return_value=""),
            self.assertRaisesRegex(SystemExit, "Disconnect"),
        ):
            eval_detection.check_setup(args)

    def test_configurations_use_different_layers(self):
        sample = {"sha256": EICAR_SHA256, "label": "malicious", "group": "pe"}
        sample |= {"family": "", "first_seen": ""}
        local = [eval_detection.pipeline.RULE_PATH]
        configs = {"yara_local": (local, False, False), "ml": (None, True, False)}
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(eval_detection, "CONFIGS", configs),
        ):
            rows = eval_detection.scan_sample(EICAR, sample, None, Path(temp))
            self.assertEqual(list(Path(temp).iterdir()), [])
        self.assertEqual([row["config"] for row in rows], ["yara_local", "ml"])
        # The hash layer knows this file, so a clean ML result shows that it is disabled.
        self.assertEqual([row["verdict"] for row in rows], ["malicious", "clean"])

    def test_summary_counts_and_comparison(self):
        rows = []
        for index in range(4):
            for config, verdict in (
                ("yara_local", "clean"),
                ("yara_all", "suspicious" if index else "inconclusive"),
            ):
                rows.append(
                    {
                        "sha256": str(index),
                        "label": "malicious",
                        "group": "pe",
                        "config": config,
                        "verdict": verdict,
                        "errors": "",
                        "model": "",
                        "milliseconds": "1.0",
                    }
                )
        summary = eval_detection.summarize(rows)
        result = next(row for row in summary["results"] if row["config"] == "yara_all")
        self.assertEqual(result["flagged"]["count"], 3)
        self.assertEqual(result["malicious"]["count"], 0)
        self.assertEqual(result["inconclusive"]["count"], 1)
        self.assertEqual(summary["comparisons"][0]["only_first"], 3)
        self.assertIn("| pe | yara_all | 4 |", eval_detection.format_tables(summary))


if __name__ == "__main__":
    unittest.main()
