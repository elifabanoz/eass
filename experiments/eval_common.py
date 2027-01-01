import sys
from math import comb, sqrt

MAX_SAMPLE_BYTES = 20 * 1024 * 1024
GROUPS = {
    "pe": ("exe", "dll"),
    "script": ("ps1", "vbs", "js", "bat", "hta"),
    "office": ("doc", "docx", "docm", "xls", "xlsx", "xlsm", "ppt", "pptx", "pptm"),
    "pdf": ("pdf",),
}


def require_linux() -> None:
    if not sys.platform.startswith("linux"):
        raise SystemExit("Run this inside an isolated Linux virtual machine")


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% confidence interval of a proportion."""
    if not total:
        return 0.0, 1.0
    rate = hits / total
    scale = 1 + z * z / total
    center = rate + z * z / (2 * total)
    margin = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    low = (center - margin) / scale if hits else 0.0
    high = (center + margin) / scale if hits < total else 1.0
    return low, high


def mcnemar(only_first: int, only_second: int) -> float:
    """Return the exact two-sided p-value for paired detections."""
    total = only_first + only_second
    if not total:
        return 1.0
    tail = sum(comb(total, index) for index in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**total)
