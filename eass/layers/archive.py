import hashlib
import io
import lzma
import time
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from eass.layers.image import only_image_gap
from eass.layers.intake import HEAD_BYTES, detect_type, remove_quarantined

MAX_DEPTH = 3
MAX_FILES = 1000
MAX_MEMBER_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_DIRECTORY_BYTES = 2 * 1024 * 1024
MAX_SECONDS = 15
MAX_REPORTED = 20
END_RECORD = b"PK\x05\x06"
ZIP64_LOCATOR = b"PK\x06\x07"
READ_ERRORS = (
    zipfile.BadZipFile,
    NotImplementedError,
    RuntimeError,
    EOFError,
    OSError,
    ValueError,
    zlib.error,
    lzma.LZMAError,
)


class LimitReached(Exception):
    pass


@dataclass
class Budget:
    """Limits shared by an archive and every archive nested in it."""

    files: int = MAX_FILES
    size: int = MAX_TOTAL_BYTES
    deadline: float = field(default_factory=lambda: time.monotonic() + MAX_SECONDS)

    def take_file(self) -> None:
        if self.files <= 0:
            raise LimitReached("file count limit")
        if time.monotonic() > self.deadline:
            raise LimitReached("time limit")
        self.files -= 1

    def take_bytes(self, count: int) -> None:
        if count > self.size:
            raise LimitReached("unpacked size limit")
        self.size -= count


ScanMember = Callable[[Path, str, str, Budget, int], dict]


def _check_directory(data: bytes) -> None:
    """Reject a large file list before zipfile loads all of it into memory."""
    position = len(data) - 22
    if position < 0 or data[position : position + 4] != END_RECORD or data[-2:] != b"\x00\x00":
        position = data.rfind(END_RECORD, max(0, len(data) - 65557))
    if position < 0 or position + 22 > len(data):
        raise zipfile.BadZipFile("end record is missing")
    if data[max(0, position - 20) : position].startswith(ZIP64_LOCATOR):
        raise NotImplementedError("ZIP64 is not supported")
    if int.from_bytes(data[position + 12 : position + 16], "little") > MAX_DIRECTORY_BYTES:
        raise LimitReached("file list limit")


def _unpack(archive: zipfile.ZipFile, item: zipfile.ZipInfo, budget: Budget) -> bytes:
    if item.file_size > MAX_MEMBER_BYTES:
        raise ValueError("file is too large")
    content = bytearray()
    with archive.open(item) as source:
        # Sizes in the header can be false, so the limits use the bytes that were read.
        while chunk := source.read(1024 * 1024):
            budget.take_bytes(len(chunk))
            content.extend(chunk)
            if len(content) > MAX_MEMBER_BYTES:
                raise ValueError("file is too large")
            if time.monotonic() > budget.deadline:
                raise LimitReached("time limit")
    return bytes(content)


def _display_name(name: str) -> str:
    return "".join(char if char.isprintable() else "_" for char in name)[:120] or "unnamed"


def _scan_content(
    content: bytes, root: Path, scan_member: ScanMember, budget: Budget, depth: int
) -> tuple[str, str, dict]:
    file_type = detect_type(content[:HEAD_BYTES])
    sha256 = hashlib.sha256(content).hexdigest()
    target = root.with_name(f"{root.name[:36]}.member-{uuid4().hex}")
    try:
        target.write_bytes(content)
        target.chmod(0o400)
        return file_type, sha256, scan_member(target, file_type, sha256, budget, depth)
    finally:
        remove_quarantined(target)


def analyze(path: Path, scan_member: ScanMember, budget: Budget, depth: int) -> dict:
    summary = {
        "status": "complete",
        "files": 0,
        "encrypted": 0,
        "unreadable": 0,
        "unsupported": 0,
        "plain_images": 0,
        "stopped": None,
        "flagged": [],
    }
    if depth > MAX_DEPTH:
        return {**summary, "stopped": "nesting limit"}
    flagged = []
    try:
        data = path.read_bytes()
        _check_directory(data)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            items = [
                item for item in archive.infolist() if not (item.is_dir() and not item.file_size)
            ]
            # A second archive placed in front is visible to some tools and hidden from others.
            if min((item.header_offset for item in archive.infolist()), default=0) > 0:
                summary["unreadable"] += 1
            for item in items:
                budget.take_file()
                summary["files"] += 1
                if item.flag_bits & 0x1:
                    summary["encrypted"] += 1
                    continue
                try:
                    content = _unpack(archive, item, budget)
                except READ_ERRORS:
                    summary["unreadable"] += 1
                    continue
                if not content:
                    continue
                file_type, sha256, result = _scan_content(
                    content, path, scan_member, budget, depth + 1
                )
                if result["verdict"] in {"suspicious", "malicious"}:
                    flagged.append(
                        {
                            "name": _display_name(item.filename),
                            "file_type": file_type,
                            "size": len(content),
                            "sha256": sha256,
                            "verdict": result["verdict"],
                            "score": result["score"],
                            "reasons": result["reasons"][:5],
                        }
                    )
                if result["coverage"] == "partial":
                    key = "plain_images" if only_image_gap(result["layers"]) else "unsupported"
                    summary[key] += 1
    except LimitReached as exc:
        summary["stopped"] = str(exc)
    except READ_ERRORS:
        summary["stopped"] = "archive structure is invalid or unsupported"
    flagged.sort(key=lambda entry: entry["score"], reverse=True)
    summary["flagged"] = flagged[:MAX_REPORTED]
    return summary
