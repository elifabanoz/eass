import re
import zlib
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIF_SIGNATURES = (b"GIF87a", b"GIF89a")
# Inside JPEG scan data, FF 00 is an escaped byte and FF D0-D7 are restart markers.
JPEG_SCAN_END = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")
MAX_JPEG_IMAGES = 16
MAX_JPEG_SEGMENTS = 10_000
JPEG_FRAMES = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def analyze(path: Path, file_type: str) -> dict:
    return {"status": "complete", "well_formed": is_well_formed(path.read_bytes(), file_type)}


def is_well_formed(data: bytes, file_type: str) -> bool:
    """Check the file structure and reject data stored after the image, except zero padding."""
    try:
        return CHECKS[file_type](data)
    except IndexError:
        return False


def _check_png(data: bytes) -> bool:
    if not data.startswith(PNG_SIGNATURE):
        return False
    offset = len(PNG_SIGNATURE)
    seen = set()
    while offset + 12 <= len(data):
        length = int.from_bytes(data[offset : offset + 4], "big")
        end = offset + 12 + length
        if end > len(data):
            return False
        kind = data[offset + 4 : offset + 8]
        checksum = int.from_bytes(data[end - 4 : end], "big")
        if zlib.crc32(data[offset + 4 : end - 4]) != checksum:
            return False
        if not seen and (kind != b"IHDR" or length != 13):
            return False
        seen.add(kind)
        if kind == b"IEND":
            return length == 0 and b"IDAT" in seen and end == len(data)
        offset = end
    return False


def _jpeg_end(data: bytes, offset: int) -> int | None:
    """Return the position after one JPEG image."""
    if data[offset : offset + 2] != b"\xff\xd8":
        return None
    offset += 2
    has_frame = has_scan = False
    for _ in range(MAX_JPEG_SEGMENTS):
        if data[offset] != 0xFF:
            return None
        while data[offset] == 0xFF:
            offset += 1
        marker = data[offset]
        offset += 1
        if marker == 0xD9:
            return offset if has_scan else None
        if marker < 0xC0 or 0xD0 <= marker <= 0xD8:
            return None
        length = int.from_bytes(data[offset : offset + 2], "big")
        if length < 2 or offset + length > len(data):
            return None
        offset += length
        has_frame = has_frame or marker in JPEG_FRAMES
        if marker == 0xDA:
            scan_end = JPEG_SCAN_END.search(data, offset)
            if not has_frame or scan_end is None:
                return None
            has_scan = True
            offset = scan_end.start()
    return None


def _check_jpeg(data: bytes) -> bool:
    end = 0
    # Phone cameras store previews as more JPEG images after the first one.
    for _ in range(MAX_JPEG_IMAGES):
        end = _jpeg_end(data, end)
        if end is None:
            return False
        if end == len(data):
            return True
        if data[end] == 0:
            return not data[end:].strip(b"\x00")
    return False


def _skip_gif_blocks(data: bytes, offset: int) -> int:
    while size := data[offset]:
        offset += size + 1
    return offset + 1


def _gif_palette(flags: int) -> int:
    return 3 * 2 ** ((flags & 0b111) + 1) if flags & 0x80 else 0


def _check_gif(data: bytes) -> bool:
    if not data.startswith(GIF_SIGNATURES):
        return False
    offset = 13 + _gif_palette(data[10])
    has_image = False
    while True:
        kind = data[offset]
        if kind == 0x3B:
            return has_image and not data[offset + 1 :].strip(b"\x00")
        if kind == 0x21:
            offset = _skip_gif_blocks(data, offset + 2)
        elif kind == 0x2C:
            offset = _skip_gif_blocks(data, offset + 11 + _gif_palette(data[offset + 9]))
            has_image = True
        else:
            return False


def _check_webp(data: bytes) -> bool:
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return False
    if int.from_bytes(data[4:8], "little") + 8 != len(data):
        return False
    offset = 12
    has_image = False
    while offset + 8 <= len(data):
        kind = data[offset : offset + 4]
        size = int.from_bytes(data[offset + 4 : offset + 8], "little")
        has_image = has_image or kind in {b"VP8 ", b"VP8L", b"ANMF"}
        offset += 8 + size + size % 2
    return has_image and offset == len(data)


CHECKS = {"png": _check_png, "jpeg": _check_jpeg, "gif": _check_gif, "webp": _check_webp}


def only_image_gap(layers: dict) -> bool:
    """Tell whether valid images are the only content without full support."""
    if any(layer.get("status") == "error" for layer in layers.values()):
        return False
    if layers.get("image", {}).get("well_formed") is True:
        return True
    archive = layers.get("archive", {})
    return (
        archive.get("status") == "complete"
        and archive["plain_images"] > 0
        and archive["stopped"] is None
        and not (archive["encrypted"] or archive["unreadable"] or archive["unsupported"])
    )
