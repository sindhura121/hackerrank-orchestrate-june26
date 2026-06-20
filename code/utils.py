"""
utils.py - CSV helpers and schema validators.
"""

import csv
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Union

# ── Allowed output values ──────────────────────────────────────────────────────
CLAIM_STATUS_ALLOWED    = ["supported", "contradicted", "not_enough_information"]
ISSUE_TYPE_ALLOWED      = ["dent", "scratch", "crack", "glass_shatter", "broken_part",
                            "missing_part", "torn_packaging", "crushed_packaging",
                            "water_damage", "stain", "none", "unknown"]
CAR_PARTS_ALLOWED       = ["front_bumper", "rear_bumper", "door", "hood", "windshield",
                            "side_mirror", "headlight", "taillight", "fender",
                            "quarter_panel", "body", "unknown"]
LAPTOP_PARTS_ALLOWED    = ["screen", "keyboard", "trackpad", "hinge", "lid", "corner",
                            "port", "base", "body", "unknown"]
PACKAGE_PARTS_ALLOWED   = ["box", "package_corner", "package_side", "seal", "label",
                            "contents", "item", "unknown"]
RISK_FLAGS_ALLOWED      = ["none", "blurry_image", "cropped_or_obstructed",
                            "low_light_or_glare", "wrong_angle", "wrong_object",
                            "wrong_object_part", "damage_not_visible", "claim_mismatch",
                            "possible_manipulation", "non_original_image",
                            "text_instruction_present", "user_history_risk",
                            "manual_review_required"]
SEVERITY_ALLOWED        = ["none", "low", "medium", "high", "unknown"]

REQUIRED_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
    "issue_type", "object_part", "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]


def load_csv(filepath: Union[str, Path]) -> pd.DataFrame:
    return pd.read_csv(filepath, encoding="utf-8")


def save_csv(df: pd.DataFrame, filepath: Union[str, Path]) -> None:
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df[REQUIRED_COLUMNS].to_csv(filepath, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8")


def _closest(value: str, allowed: List[str], default: str = "unknown") -> str:
    if not value or not isinstance(value, str):
        return default
    v = value.strip().lower().replace(" ", "_").replace("-", "_")
    if v in allowed:
        return v
    for a in allowed:
        if v in a or a in v:
            return a
    return default


def _bool_str(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    s = str(val).strip().lower()
    return "true" if s in ("true", "1", "yes") else "false"


def _clean_risk_flags(val: str) -> str:
    if not val or val.strip().lower() == "none":
        return "none"
    items = [f.strip() for f in val.split(";") if f.strip()]
    cleaned = []
    seen: set = set()
    for item in items:
        matched = _closest(item, RISK_FLAGS_ALLOWED, default="")
        if matched and matched not in seen:
            seen.add(matched)
            cleaned.append(matched)
    if "none" in seen and len(seen) > 1:
        cleaned = [c for c in cleaned if c != "none"]
    return ";".join(cleaned) if cleaned else "none"


def validate_and_clean(row: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # Pass-through identity fields
    out["user_id"]       = str(row.get("user_id", "")).strip()
    out["image_paths"]   = str(row.get("image_paths", "")).strip()
    out["user_claim"]    = str(row.get("user_claim", "")).strip()
    out["claim_object"]  = str(row.get("claim_object", "")).strip().lower()

    out["evidence_standard_met"]        = _bool_str(row.get("evidence_standard_met", False))
    out["valid_image"]                  = _bool_str(row.get("valid_image", False))
    out["evidence_standard_met_reason"] = str(row.get("evidence_standard_met_reason", "Evaluation complete.")).strip() or "Evaluation complete."
    out["claim_status_justification"]   = str(row.get("claim_status_justification", "Review complete.")).strip() or "Review complete."

    out["claim_status"] = _closest(row.get("claim_status", "not_enough_information"),
                                    CLAIM_STATUS_ALLOWED, "not_enough_information")
    out["issue_type"]   = _closest(row.get("issue_type", "unknown"), ISSUE_TYPE_ALLOWED, "unknown")

    obj = out["claim_object"]
    part_allowed = CAR_PARTS_ALLOWED if obj == "car" else (
        LAPTOP_PARTS_ALLOWED if obj == "laptop" else PACKAGE_PARTS_ALLOWED
    )
    out["object_part"] = _closest(row.get("object_part", "unknown"), part_allowed, "unknown")

    out["risk_flags"]          = _clean_risk_flags(str(row.get("risk_flags", "none")))
    out["severity"]             = _closest(row.get("severity", "unknown"), SEVERITY_ALLOWED, "unknown")
    out["supporting_image_ids"] = str(row.get("supporting_image_ids", "none")).strip() or "none"

    return out
