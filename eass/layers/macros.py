from pathlib import Path

import olefile

from eass.layers import yara_scan

MAX_SOURCE_BYTES = 4 * 1024 * 1024
# Compressed VBA source starts with 0x01, a chunk header, and the literal text "Attribut".
SOURCE_MARKER = b"\x00Attribut"
CHUNK_BYTES = 4096


def decompress(data: bytes, limit: int = MAX_SOURCE_BYTES) -> bytes:
    """Decompress one VBA source container (MS-OVBA 2.4.1)."""
    if not data or data[0] != 1:
        raise ValueError("invalid VBA container")
    output = bytearray()
    position = 1
    while position + 2 <= len(data) and len(output) < limit:
        header = int.from_bytes(data[position : position + 2], "little")
        if header >> 12 & 0b111 != 0b011:
            break
        end = min(len(data), position + (header & 0x0FFF) + 3)
        position += 2
        if not header >> 15:
            output.extend(data[position : position + CHUNK_BYTES])
            position += CHUNK_BYTES
            continue
        chunk_start = len(output)
        while position < end:
            flags = data[position]
            position += 1
            for bit in range(8):
                if position >= end:
                    break
                if not flags >> bit & 1:
                    output.append(data[position])
                    position += 1
                    continue
                if position + 2 > end or len(output) == chunk_start:
                    raise ValueError("invalid VBA copy token")
                token = int.from_bytes(data[position : position + 2], "little")
                position += 2
                offset_bits = max((len(output) - chunk_start - 1).bit_length(), 4)
                length = (token & (0xFFFF >> offset_bits)) + 3
                offset = (token >> (16 - offset_bits)) + 1
                if offset > len(output) - chunk_start:
                    raise ValueError("invalid VBA copy offset")
                for _ in range(length):
                    output.append(output[-offset])
    return bytes(output[:limit])


def extract_sources(data: bytes) -> list[bytes]:
    sources = []
    position = data.find(SOURCE_MARKER)
    while position >= 0:
        start = position - 3
        if start >= 0 and data[start] == 1:
            sources.append(decompress(data[start:]))
        position = data.find(SOURCE_MARKER, position + 1)
    return sources


def analyze(path: Path, rule_paths: list[Path]) -> dict:
    sources = []
    with olefile.OleFileIO(str(path)) as document:
        streams = document.listdir(streams=True, storages=False)
        encrypted = document.exists("EncryptedPackage")
        has_project = any(stream[-1].upper() == "_VBA_PROJECT" for stream in streams)
        for stream in streams:
            with document.openstream(stream) as content:
                sources.extend(extract_sources(content.read()))
            if sum(map(len, sources)) > MAX_SOURCE_BYTES:
                raise ValueError("VBA source is too large")
    return {
        "status": "complete",
        "encrypted": encrypted,
        "has_macros": has_project or bool(sources),
        "modules": len(sources),
        "matches": yara_scan.match_data(b"\n".join(sources), *rule_paths) if sources else [],
    }
