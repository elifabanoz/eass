import io
import os
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from experiments import collect_history, collect_samples

HEADER = (
    "####\n# MalwareBazaar full malware samples dump (CSV) #\n"
    '# "first_seen_utc","sha256_hash","md5_hash","file_name","file_type_guess","signature"\n'
)


def line(index: int, month: str, family: str = "n/a", file_type: str = "exe") -> str:
    values = (f"{month}-05 10:00:00", f"{index:064x}", "md5", 'a, ""b"".exe', file_type, family)
    return ", ".join(f'"{value}"' for value in values) + "\n"


def catalog_text() -> str:
    rows = [line(index, "2024-01", "Common") for index in range(100)]
    rows += [line(index, "2024-01") for index in range(100, 150)]
    rows += [line(index, "2024-02") for index in range(200, 205)]
    rows += [line(300, "2023-12"), line(301, "2024-01", file_type="elf")]
    return HEADER + "".join(rows)


class CollectHistoryTests(unittest.TestCase):
    def candidates(self, seed: int = 1) -> dict:
        rows = collect_history.read_catalog(io.StringIO(catalog_text()))
        return collect_history.load_candidates(rows, ["2024-01", "2024-02"], "pe", seed)

    def test_month_range(self):
        self.assertEqual(
            collect_history.month_range("2024-11", "2025-02"),
            ["2024-11", "2024-12", "2025-01", "2025-02"],
        )
        with self.assertRaises(ValueError):
            collect_history.month_range("2025-02", "2025-01")

    def test_catalog_is_filtered_and_order_is_fixed(self):
        candidates = self.candidates()
        self.assertEqual(
            {month: len(rows) for month, rows in candidates.items()},
            {
                "2024-01": 150,
                "2024-02": 5,
            },
        )
        self.assertEqual(candidates, self.candidates())
        self.assertNotEqual(candidates, self.candidates(seed=2))

    def test_catalog_without_expected_columns_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "columns"):
            list(collect_history.read_catalog(io.StringIO(line(1, "2024-01"))))

    def test_months_take_turns_and_named_families_are_limited(self):
        taken = []
        for row, state in collect_history.plan(self.candidates(), [], set(), 20):
            state.add(row)
            taken.append(row)
        self.assertEqual([row["first_seen"][:7] for row in taken[:4]], ["2024-01", "2024-02"] * 2)
        months = Counter(row["first_seen"][:7] for row in taken)
        self.assertEqual(months, {"2024-01": 20, "2024-02": 5})
        self.assertLessEqual(sum(row["family"] == "Common" for row in taken), 2)
        self.assertEqual(len({row["sha256"] for row in taken}), 25)

    def run_main(self, folder: Path, download, *extra: str) -> None:
        arguments = ["collect", "--catalog", str(folder / "full.zip"), "--output"]
        arguments += [str(folder / "samples"), "--first", "2024-01", "--last", "2024-02"]
        arguments += ["--per-month", "4", *extra]
        with (
            patch.dict(os.environ, {"MALWAREBAZAAR_AUTH_KEY": "test"}),
            patch("sys.argv", arguments),
            patch("experiments.collect_history.require_linux"),
            patch("experiments.collect_history.time.sleep"),
            patch("experiments.collect_history.download", download),
            patch("builtins.print"),
        ):
            collect_history.main()

    def test_collection_resumes_and_replaces_missing_samples(self):
        requested = []

        def download(_key, sha256, _directory):
            requested.append(sha256)
            return len(requested) != 1

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with zipfile.ZipFile(folder / "full.zip", "w") as archive:
                archive.writestr("full.csv", catalog_text())
            self.run_main(folder, download, "--limit", "3")
            rows = collect_samples.read_manifest(folder / "samples" / "manifest.csv")
            self.assertEqual(len(rows), 2)
            self.run_main(folder, download)
            rows = collect_samples.read_manifest(folder / "samples" / "manifest.csv")
            months = Counter(row["first_seen"][:7] for row in rows)
            self.assertEqual(months, {"2024-01": 4, "2024-02": 4})
            self.assertEqual(len(requested), 9)
            self.assertEqual(len(set(requested)), 9)
            with self.assertRaisesRegex(SystemExit, "settings changed"):
                self.run_main(folder, download, "--seed", "5")

    def test_service_error_stops_without_losing_progress(self):
        calls = []

        def download(_key, sha256, _directory):
            calls.append(sha256)
            if len(calls) == 3:
                raise ValueError("MalwareBazaar returned limit_exceeded")
            return True

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with zipfile.ZipFile(folder / "full.zip", "w") as archive:
                archive.writestr("full.csv", catalog_text())
            with self.assertRaisesRegex(SystemExit, "limit_exceeded"):
                self.run_main(folder, download)
            rows = collect_samples.read_manifest(folder / "samples" / "manifest.csv")
            self.assertEqual(len(rows), 2)
            self.assertEqual((folder / "samples" / "unavailable.txt").read_text(), "")

    def test_only_missing_files_are_skipped(self):
        with patch("experiments.collect_samples.call") as call:
            call.return_value = b'{"query_status": "file_not_found"}'
            self.assertFalse(collect_samples.download("key", "a" * 64, Path(".")))
            call.return_value = b'{"query_status": "other"}'
            with self.assertRaisesRegex(ValueError, "other"):
                collect_samples.download("key", "a" * 64, Path("."))


if __name__ == "__main__":
    unittest.main()
