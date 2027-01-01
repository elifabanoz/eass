import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from eass.layers.intake import detect_type
from eass.layers.macros import decompress
from eass.pipeline import run_scan

FREE, END, FAT = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFD
AUTO_RUN = (
    'Attribute VB_Name = "ThisDocument"\r\n'
    "Sub Document_" + "Open()\r\nShe" + 'll "calc.exe"\r\nEnd Sub\r\n'
).encode()
BUTTON_ONLY = b'Attribute VB_Name = "Module1"\r\nSub Button()\r\nMsgBox "hi"\r\nEnd Sub\r\n'


def compress(source: bytes) -> bytes:
    """Store VBA source as one compressed chunk of literal tokens."""
    chunk = b"".join(b"\x00" + source[i : i + 8] for i in range(0, len(source), 8))
    return b"\x01" + struct.pack("<H", 0xB000 | (len(chunk) - 1)) + chunk


def entry(name: str, kind: int, child: int, right: int, start: int, size: int) -> bytes:
    encoded = (name + "\0").encode("utf-16-le")
    return (
        encoded.ljust(64, b"\0")
        + struct.pack("<HBBIII", len(encoded), kind, 1, FREE, right, child)
        + bytes(36)
        + struct.pack("<IQ", start, size)
    )


def ole_file(name: str, content: bytes) -> bytes:
    """Build a compound file with one stream."""
    content = content.ljust(4096, b"\0")
    sectors = len(content) // 512
    chain = [FAT, END, *range(3, sectors + 2), END]
    table = struct.pack("<128I", *chain, *[FREE] * (128 - len(chain)))
    directory = entry("Root Entry", 5, 1, FREE, END, 0) + entry(name, 2, FREE, FREE, 2, 4096)
    header = (
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        + bytes(16)
        + struct.pack("<HHHHH", 0x3E, 3, 0xFFFE, 9, 6)
        + bytes(10)
        + struct.pack("<IIIIIIIII", 1, 1, 0, 4096, END, 0, END, 0, 0)
        + struct.pack("<108I", *[FREE] * 108)
    )
    return header + table + directory.ljust(512, b"\0") + content


def scan(data: bytes) -> dict:
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "sample"
        path.write_bytes(data)
        return run_scan(path, detect_type(data), hashlib.sha256(data).hexdigest())


class MacroTests(unittest.TestCase):
    def test_copy_tokens_are_expanded(self):
        # 73 repeated characters: one literal followed by one copy token.
        self.assertEqual(decompress(bytes.fromhex("0103b002614500")), b"a" * 73)

    def test_invalid_container_is_rejected(self):
        for data in (b"", b"\x02", bytes.fromhex("0103b002614510")):
            with self.subTest(data), self.assertRaises(ValueError):
                decompress(data)

    def test_literal_source_round_trip(self):
        self.assertEqual(decompress(compress(AUTO_RUN)), AUTO_RUN)

    def test_automatic_macro_is_suspicious(self):
        result = scan(ole_file("ThisDocument", b"header" + compress(AUTO_RUN)))
        self.assertEqual(result["layers"]["macros"]["modules"], 1)
        self.assertEqual(result["verdict"], "suspicious")
        self.assertIn("YARA rule matched: VBA_AutoExec_Launch", result["reasons"])

    def test_button_macro_is_reported_without_verdict(self):
        result = scan(ole_file("Module1", compress(BUTTON_ONLY)))
        self.assertTrue(result["layers"]["macros"]["has_macros"])
        self.assertIsNone(result["verdict"])

    def test_encrypted_document_is_reported(self):
        result = scan(ole_file("EncryptedPackage", b"data"))
        self.assertIsNone(result["verdict"])
        self.assertEqual(result["reasons"][0], "Document is password-protected")

    def test_broken_document_is_not_called_clean(self):
        result = scan(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(100))
        self.assertEqual(result["layers"]["macros"]["status"], "error")
        self.assertIsNone(result["verdict"])


if __name__ == "__main__":
    unittest.main()
