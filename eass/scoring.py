IMAGE_TYPES = {"png", "jpeg", "gif", "webp"}
SUSPICIOUS_SCORE = 30
MALICIOUS_SCORE = 80
MAX_ENTROPY_POINTS = 30
INJECTION_IMPORTS = {"CreateRemoteThread", "VirtualAllocEx", "WriteProcessMemory"}


def _yara_points(meta: dict) -> int:
    if meta.get("confidence") == "high":
        return 100
    # YARA Forge rules carry a 0-100 score instead of a confidence label.
    forge_score = meta.get("score")
    if "confidence" not in meta and isinstance(forge_score, int) and forge_score >= 80:
        return 100
    return 40


def _archive_gaps(archive: dict) -> list[str]:
    if archive.get("status") != "complete":
        return ["Archive contents were not analyzed"]
    gaps = []
    if archive["encrypted"]:
        gaps.append(f"Password-protected archive files: {archive['encrypted']}")
    if archive["unreadable"]:
        gaps.append(f"Unreadable archive parts: {archive['unreadable']}")
    if archive["stopped"]:
        gaps.append(f"Archive scan stopped: {archive['stopped']}")
    if limited := archive["unsupported"] + archive["plain_images"]:
        gaps.append(f"Archive files without full support: {limited}")
    return gaps


def _coverage_gaps(file_type: str, layers: dict) -> list[str]:
    gaps = []
    if file_type == "zip":
        gaps = _archive_gaps(layers.get("archive", {}))
    elif file_type == "ole":
        if layers.get("macros", {}).get("encrypted"):
            gaps.append("Document is password-protected")
        gaps.append("Only hash, YARA and macro checks support this file type")
    elif file_type in {"pdf", "elf", *IMAGE_TYPES}:
        gaps = ["Only hash and YARA checks support this file type"]
    elif file_type == "unknown":
        gaps = ["File type is unsupported"]
    if not gaps and any(result.get("status") == "error" for result in layers.values()):
        gaps = ["One or more analysis layers failed"]
    return gaps


def score_layers(file_type: str, layers: dict) -> dict:
    reasons = []
    score = 0
    hash_result = layers.get("hash", {})
    bazaar_result = layers.get("malwarebazaar", {})
    yara_result = layers.get("yara", {})
    pe_result = layers.get("pe", {})
    ml_result = layers.get("ml", {})

    if hash_result.get("matched"):
        score = 100
        source = hash_result.get("source", "local-list")
        reasons.append(f"SHA-256 matched {source}")

    if bazaar_result.get("matched"):
        score = 100
        reasons.append("SHA-256 found in MalwareBazaar")

    counted_imports = set()
    matches = [*yara_result.get("matches", []), *layers.get("macros", {}).get("matches", [])]
    for match in matches:
        meta = match.get("meta", {})
        score = max(score, _yara_points(meta))
        if meta.get("category") == "process-injection-indicators":
            counted_imports = INJECTION_IMPORTS
        reasons.append(f"YARA rule matched: {match['rule']}")

    if ml_result.get("status") == "complete":
        probability = ml_result["probability"]
        threshold = ml_result["threshold"]
        if probability >= threshold:
            score = min(100, score + 50)
            model_name = {
                "ember_full_v2": "EMBER full v2 model",
                "byte_histogram_entropy_strings_v1": "EMBER byte, entropy and strings model",
            }.get(ml_result.get("feature_set"), "EMBER histogram model")
            reasons.append(f"{model_name} {probability:.3f} >= {threshold:.3f}")
        else:
            score = min(100, score + round(probability * 20))

    if pe_result.get("status") == "complete":
        entropy_points = 0
        for section in pe_result["sections"]:
            if section["entropy"] > 7.2 and section["raw_size"] >= 1024:
                entropy_points += 15
                reasons.append(f"section {section['name']} entropy {section['entropy']} > 7.2")
        score = min(100, score + min(MAX_ENTROPY_POINTS, entropy_points))
        if pe_result["upx_sections"]:
            score = min(100, score + 20)
            reasons.append("UPX section names: " + ", ".join(pe_result["upx_sections"]))
        imports = pe_result["suspicious_imports"]
        if imports:
            # The injection YARA rule already scored these names.
            new_imports = [name for name in imports if name not in counted_imports]
            score = min(100, score + min(30, len(new_imports) * 10))
            reasons.append("imports " + ", ".join(imports))
        if pe_result["timestamp_anomaly"]:
            score = min(100, score + 5)
            reasons.append("PE timestamp is absent or in the future")

    for member in layers.get("archive", {}).get("flagged", []):
        score = max(score, member["score"])
        reasons.append(f"Archive file {member['name']}: {member['reasons'][0]}")

    gaps = _coverage_gaps(file_type, layers)
    coverage = "partial" if gaps else "complete"
    if gaps and score < SUSPICIOUS_SCORE:
        return {"verdict": None, "score": None, "reasons": gaps, "coverage": coverage}
    verdict = (
        "malicious"
        if score >= MALICIOUS_SCORE
        else "suspicious"
        if score >= SUSPICIOUS_SCORE
        else "clean"
    )
    reasons.extend(gaps)
    if not reasons:
        reasons.append("No indicators found in the completed checks")
    return {"verdict": verdict, "score": score, "reasons": reasons, "coverage": coverage}
