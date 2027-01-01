import zlib
from pathlib import Path

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def analyze(path: Path) -> dict:
    return {"status": "complete", "well_formed": is_well_formed(path.read_bytes())}


def is_well_formed(data: bytes) -> bool:
    """Check every chunk and reject data stored after the end of the image."""
    if not data.startswith(SIGNATURE):
        return False
    offset = len(SIGNATURE)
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


def only_png_gap(layers: dict) -> bool:
    """Tell whether valid PNG images are the only content without full support."""
    if any(layer.get("status") == "error" for layer in layers.values()):
        return False
    if layers.get("png", {}).get("well_formed") is True:
        return True
    archive = layers.get("archive", {})
    return (
        archive.get("status") == "complete"
        and archive["plain_png"] > 0
        and archive["stopped"] is None
        and not (archive["encrypted"] or archive["unreadable"] or archive["unsupported"])
    )
