import logging
from pathlib import Path

from eass.config import get_settings
from eass.layers import archive, hashrep, image, macros, ml, pe_static, yara_scan
from eass.scoring import score_layers

logger = logging.getLogger(__name__)
RULE_PATH = Path(__file__).resolve().parent.parent / "rules" / "eass.yar"
FORGE_RULE_PATH = RULE_PATH.with_name("forge.yar")


def rule_paths() -> list[Path]:
    return [path for path in (RULE_PATH, FORGE_RULE_PATH) if path.exists() or path == RULE_PATH]


def _check_malwarebazaar(sha256: str, depth: int) -> dict:
    if depth > 1:
        return {"status": "skipped", "reason": "archive members use the local hash list"}
    return hashrep.check_malwarebazaar(sha256, get_settings().malwarebazaar_key)


def _run_layers(
    path: Path, file_type: str, sha256: str, budget: archive.Budget, depth: int
) -> dict:
    skipped = {"status": "skipped"}
    layers = {}
    for name, action in (
        ("hash", lambda: hashrep.check_local(sha256, get_settings().hash_list_path)),
        ("malwarebazaar", lambda: _check_malwarebazaar(sha256, depth)),
        ("yara", lambda: yara_scan.scan(path, *rule_paths())),
        (
            "image",
            lambda: image.analyze(path, file_type) if file_type in image.CHECKS else skipped,
        ),
        ("macros", lambda: macros.analyze(path, rule_paths()) if file_type == "ole" else skipped),
        ("pe", lambda: pe_static.analyze(path) if file_type == "pe" else skipped),
        (
            "ml",
            lambda: (
                ml.analyze(path, get_settings().model_dir)
                if file_type == "pe"
                else {"status": "skipped", "reason": "not a PE file"}
            ),
        ),
        (
            "archive",
            lambda: (
                archive.analyze(path, _run_layers, budget, depth) if file_type == "zip" else skipped
            ),
        ),
    ):
        try:
            layers[name] = action()
        except Exception as exc:
            logger.warning("%s layer failed: %s", name, type(exc).__name__)
            layers[name] = {"status": "error", "error": type(exc).__name__}
    return {"layers": layers, **score_layers(file_type, layers)}


def run_scan(path: Path, file_type: str, sha256: str) -> dict:
    return _run_layers(path, file_type, sha256, archive.Budget(), depth=1)
