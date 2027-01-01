import struct
import unittest
import zlib

from eass.layers.image import MAX_JPEG_IMAGES, PNG_SIGNATURE, is_well_formed
from eass.layers.intake import detect_type


def chunk(kind: bytes, data: bytes = b"") -> bytes:
    checksum = zlib.crc32(kind + data).to_bytes(4, "big")
    return len(data).to_bytes(4, "big") + kind + data + checksum


def segment(marker: int, data: bytes) -> bytes:
    return b"\xff" + bytes([marker]) + struct.pack(">H", len(data) + 2) + data


def webp(body: bytes) -> bytes:
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


HEADER = chunk(b"IHDR", b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x00\x00\x00\x00")
PIXELS = chunk(b"IDAT", zlib.compress(b"\x00\x00"))
PNG = PNG_SIGNATURE + HEADER + PIXELS + chunk(b"IEND")
FRAME = segment(0xC0, bytes(9))
SCAN = segment(0xDA, bytes(6)) + b"\x12\xff\x00\x34\xff\xd0\x56"
JPEG = b"\xff\xd8" + segment(0xE0, b"JFIF\0") + FRAME + SCAN + b"\xff\xd9"
GIF_HEADER = b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + bytes(6)
GIF_IMAGE = b"\x2c" + bytes(9) + b"\x02\x02\x44\x01\x00"
GIF = GIF_HEADER + b"\x21\xfe\x02hi\x00" + GIF_IMAGE + b"\x3b"
WEBP = webp(b"VP8L" + struct.pack("<I", 3) + b"abc\0")
IMAGES = {"png": PNG, "jpeg": JPEG, "gif": GIF, "webp": WEBP}


class ImageTests(unittest.TestCase):
    def test_valid_images(self):
        for file_type, data in IMAGES.items():
            with self.subTest(file_type):
                self.assertEqual(detect_type(data), file_type)
                self.assertTrue(is_well_formed(data, file_type))

    def test_trailing_data_and_every_truncation_are_rejected(self):
        for file_type, data in IMAGES.items():
            with self.subTest(file_type):
                self.assertFalse(is_well_formed(data + b"PK\x03\x04", file_type))
                for size in range(len(data)):
                    self.assertFalse(is_well_formed(data[:size], file_type), size)

    def test_invalid_structure(self):
        cases = {
            "png checksum": ("png", PNG[:-1] + b"\x00"),
            "png without image data": ("png", PNG_SIGNATURE + HEADER + chunk(b"IEND")),
            "png header not first": ("png", PNG_SIGNATURE + PIXELS + HEADER + chunk(b"IEND")),
            "jpeg without frame": ("jpeg", b"\xff\xd8" + SCAN + b"\xff\xd9"),
            "jpeg without scan": ("jpeg", b"\xff\xd8" + FRAME + b"\xff\xd9"),
            "gif with script": ("gif", b"GIF89a<?php echo 1; ?>"),
            "gif without image": ("gif", GIF_HEADER + b"\x3b"),
            "webp without image": ("webp", webp(b"EXIF" + bytes(4))),
        }
        for name, (file_type, data) in cases.items():
            with self.subTest(name):
                self.assertFalse(is_well_formed(data, file_type))

    def test_jpeg_with_preview_images_or_padding(self):
        self.assertTrue(is_well_formed(JPEG + JPEG, "jpeg"))
        self.assertTrue(is_well_formed(JPEG + bytes(16), "jpeg"))
        self.assertTrue(is_well_formed(GIF + bytes(16), "gif"))
        self.assertFalse(is_well_formed(JPEG + JPEG + b"MZ", "jpeg"))
        self.assertFalse(is_well_formed(JPEG * (MAX_JPEG_IMAGES + 1), "jpeg"))


if __name__ == "__main__":
    unittest.main()
