import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from eass import update_yara


def section(name: str, license_text: str) -> str:
    return (
        f"/*\n * YARA Rule Set\n * Repository Name: {name}\n * \n * LICENSE\n * \n"
        f" * {license_text}\n */\nrule {name} {{ condition: false }}\n"
    )


PERMISSIVE = section("Permissive", "Detection Rule License (DRL) 1.1")
SOURCE = (
    '/*\n * YARA-Forge YARA Rule Package\n */\nimport "pe"\n'
    + PERMISSIVE
    + section("Unlicensed", "NO LICENSE SET")
    + section("Copyleft", "GNU GENERAL PUBLIC LICENSE Version 3")
    + section("Wrapped", "Redistribution and use in source\n * and binary forms")
)


class UpdateYaraTests(unittest.TestCase):
    def test_only_permissive_rule_sets_are_kept(self):
        selected = update_yara.select_rules(SOURCE)
        self.assertIn('import "pe"', selected)
        self.assertIn(PERMISSIVE, selected)
        self.assertIn("rule Wrapped", selected)
        self.assertNotIn("rule Unlicensed", selected)
        self.assertNotIn("rule Copyleft", selected)

    def test_package_without_sections_is_rejected(self):
        with self.assertRaises(ValueError):
            update_yara.select_rules("rule Sample { condition: true }")

    def test_changed_package_is_rejected(self):
        response = io.BytesIO(b"changed")
        with (
            patch("eass.update_yara.urllib.request.urlopen", return_value=response),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            update_yara.download()

    def test_package_is_unpacked_and_stored(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            archive.writestr(update_yara.MEMBER, SOURCE)
        source = update_yara.select_rules(update_yara.unpack(content.getvalue()))
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "forge.yar"
            self.assertEqual(update_yara.write_rules(source, target), 2)
            self.assertEqual(target.read_text(encoding="utf-8"), source)
            self.assertEqual(list(Path(temp).iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
