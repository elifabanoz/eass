import unittest
import zlib

from eass.layers.png import SIGNATURE, is_well_formed


def chunk(kind: bytes, data: bytes = b"") -> bytes:
    checksum = zlib.crc32(kind + data).to_bytes(4, "big")
    return len(data).to_bytes(4, "big") + kind + data + checksum


HEADER = chunk(b"IHDR", b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x00\x00\x00\x00")
PIXELS = chunk(b"IDAT", zlib.compress(b"\x00\x00"))
PNG = SIGNATURE + HEADER + PIXELS + chunk(b"IEND")


class PngTests(unittest.TestCase):
    def test_valid_image(self):
        self.assertTrue(is_well_formed(PNG))

    def test_invalid_structure(self):
        cases = {
            "signature only": SIGNATURE,
            "trailing data": PNG + b"PK\x03\x04",
            "truncated": PNG[:-1],
            "bad checksum": PNG[:-1] + b"\x00",
            "no image data": SIGNATURE + HEADER + chunk(b"IEND"),
            "header not first": SIGNATURE + PIXELS + HEADER + chunk(b"IEND"),
        }
        for name, data in cases.items():
            with self.subTest(name):
                self.assertFalse(is_well_formed(data))


if __name__ == "__main__":
    unittest.main()
