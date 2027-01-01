import unittest

from eass.scoring import score_layers


def yara_match(**meta) -> dict:
    return {"yara": {"status": "complete", "matches": [{"rule": "Sample", "meta": meta}]}}


def pe_result(*, entropies: list[float], imports: list[str] | None = None) -> dict:
    return {
        "status": "complete",
        "sections": [
            {"name": f".s{index}", "entropy": entropy, "raw_size": 4096}
            for index, entropy in enumerate(entropies)
        ],
        "upx_sections": [],
        "suspicious_imports": imports or [],
        "timestamp_anomaly": False,
    }


class ScoringTests(unittest.TestCase):
    def test_eicar_hash_is_reported_as_test_indicator(self):
        result = score_layers(
            "text", {"hash": {"status": "complete", "matched": True, "source": "eicar-test"}}
        )
        self.assertEqual(result["verdict"], "malicious")
        self.assertIn("eicar-test", result["reasons"][0])

    def test_high_entropy_alone_is_not_malicious(self):
        result = score_layers(
            "pe",
            {
                "pe": {
                    "status": "complete",
                    "sections": [{"name": ".text", "entropy": 7.61, "raw_size": 2048}],
                    "upx_sections": [],
                    "suspicious_imports": [],
                    "timestamp_anomaly": False,
                }
            },
        )
        self.assertEqual(result["score"], 15)
        self.assertEqual(result["verdict"], "clean")
        self.assertIn("7.61", result["reasons"][0])

    def test_archive_is_not_called_clean(self):
        result = score_layers("zip", {"hash": {"status": "complete", "matched": False}})
        self.assertIsNone(result["verdict"])

    def test_pdf_without_match_is_not_called_clean(self):
        result = score_layers("pdf", {"hash": {"status": "complete", "matched": False}})
        self.assertIsNone(result["verdict"])
        self.assertIn("Only hash and YARA", result["reasons"][0])

    def test_layer_failure_is_not_called_clean(self):
        result = score_layers("pe", {"pe": {"status": "error"}})
        self.assertIsNone(result["verdict"])

    def test_ml_signal_is_explained(self):
        result = score_layers(
            "pe",
            {"ml": {"status": "complete", "probability": 0.92, "threshold": 0.8}},
        )
        self.assertEqual(result["verdict"], "suspicious")
        self.assertIn("0.920", result["reasons"][0])

    def test_yara_match_survives_partial_coverage(self):
        for file_type in ("pdf", "elf", "zip", "png", "jpeg", "unknown"):
            with self.subTest(file_type=file_type):
                result = score_layers(file_type, yara_match(confidence="medium"))
                self.assertEqual(result["verdict"], "suspicious")
                self.assertEqual(result["coverage"], "partial")
                self.assertEqual(result["reasons"][0], "YARA rule matched: Sample")
                self.assertEqual(len(result["reasons"]), 2)

    def test_yara_match_survives_failed_layer(self):
        layers = {**yara_match(confidence="medium"), "malwarebazaar": {"status": "error"}}
        result = score_layers("text", layers)
        self.assertEqual(result["verdict"], "suspicious")
        self.assertEqual(result["coverage"], "partial")

    def test_forge_score_sets_yara_severity(self):
        self.assertEqual(score_layers("text", yara_match(score=75))["verdict"], "suspicious")
        self.assertEqual(score_layers("text", yara_match(score=80))["verdict"], "malicious")

    def test_injection_names_are_scored_once(self):
        layers = {
            **yara_match(confidence="medium", category="process-injection-indicators"),
            "pe": pe_result(
                entropies=[7.6],
                imports=["CreateRemoteThread", "VirtualAllocEx", "WriteProcessMemory"],
            ),
        }
        result = score_layers("pe", layers)
        self.assertEqual(result["score"], 55)
        self.assertEqual(result["verdict"], "suspicious")

    def test_entropy_points_are_capped(self):
        result = score_layers("pe", {"pe": pe_result(entropies=[7.9] * 6)})
        self.assertEqual(result["score"], 30)


if __name__ == "__main__":
    unittest.main()
