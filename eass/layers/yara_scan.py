from functools import lru_cache
from pathlib import Path

import yara

# Third-party licenses require the author and source to stay with each match.
META_FIELDS = (
    "confidence",
    "category",
    "description",
    "score",
    "author",
    "reference",
    "source_url",
    "license_url",
)


@lru_cache(maxsize=4)
def compile_rules(*paths: Path) -> yara.Rules:
    return yara.compile(filepaths={path.stem: str(path) for path in paths})


def _describe(matches: list[yara.Match]) -> list[dict]:
    return [
        {
            "rule": match.rule,
            "ruleset": match.namespace,
            "meta": {key: match.meta[key] for key in META_FIELDS if key in match.meta},
        }
        for match in matches
    ]


def match_data(data: bytes, *rule_paths: Path) -> list[dict]:
    return _describe(compile_rules(*rule_paths).match(data=data, timeout=10))


def scan(path: Path, *rule_paths: Path) -> dict:
    return {
        "status": "complete",
        "rulesets": [rule_path.stem for rule_path in rule_paths],
        "matches": _describe(compile_rules(*rule_paths).match(filepath=str(path), timeout=10)),
    }
