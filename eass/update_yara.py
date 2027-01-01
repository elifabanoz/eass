"""Build rules/forge.yar from a pinned YARA Forge release.

Only rule sets with a permissive license are kept. Their license texts stay in the output.
"""

import argparse
import hashlib
import io
import os
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yara

from eass.pipeline import FORGE_RULE_PATH

RELEASE = "20261227"
RELEASE_SHA256 = "9c94e3ef2c8308a09574737f51d1a8bb372d52424cb8b9f34a97f57a02b6b72c"
URL = f"https://github.com/YARAHQ/yara-forge/releases/download/{RELEASE}/yara-forge-rules-core.zip"
MEMBER = "packages/core/yara-rules-core.yar"
MAX_COMPRESSED_BYTES = 16 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
SECTION_START = re.compile(r"^/\*\r?\n \* YARA Rule Set\r?\n", re.MULTILINE)
PERMISSIVE_LICENSES = (
    "Detection Rule License",
    "Redistribution and use in source and binary forms",
    "Apache License",
    "MIT License",
)
OTHER_LICENSES = ("GNU GENERAL PUBLIC LICENSE", "GNU AFFERO", "GNU LESSER", "NO LICENSE SET")


def is_permissive(section: str) -> bool:
    header = " ".join(section[: section.index("*/")].replace("*", " ").split())
    upper = header.upper()
    if any(name in upper for name in OTHER_LICENSES):
        return False
    return any(name.upper() in upper for name in PERMISSIVE_LICENSES)


def select_rules(source: str) -> str:
    starts = [match.start() for match in SECTION_START.finditer(source)]
    if not starts:
        raise ValueError("no rule sets found in YARA Forge package")
    sections = [
        source[start:end] for start, end in zip(starts, [*starts[1:], len(source)], strict=True)
    ]
    kept = [section for section in sections if is_permissive(section)]
    if not kept:
        raise ValueError("no permissively licensed rule sets found")
    return source[: starts[0]] + "".join(kept)


def download() -> bytes:
    with urllib.request.urlopen(URL, timeout=60) as response:
        content = response.read(MAX_COMPRESSED_BYTES + 1)
    if hashlib.sha256(content).hexdigest() != RELEASE_SHA256:
        raise ValueError("YARA Forge package SHA-256 mismatch")
    return content


def unpack(content: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if archive.getinfo(MEMBER).file_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("YARA Forge package is too large")
        return archive.read(MEMBER).decode("utf-8")


def write_rules(source: str, target: Path) -> int:
    count = sum(1 for _ in yara.compile(source=source))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=target.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(source)
        temporary.chmod(0o644)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=FORGE_RULE_PATH)
    args = parser.parse_args()
    count = write_rules(select_rules(unpack(download())), args.output)
    print(f"Stored {count} YARA Forge rules from release {RELEASE}")


if __name__ == "__main__":
    main()
