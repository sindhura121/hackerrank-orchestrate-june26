"""
rules.py - Rules engine: loads user_history.csv and evidence_requirements.csv.
Provides lookup helpers consumed by DecisionEngine in models.py.
"""

import csv
from pathlib import Path
from typing import Dict, Any, List

import config


class RulesEngine:
    """Loads and exposes user history and evidence requirement data."""

    def __init__(self, dataset_dir: Path = config.DATASET_DIR):
        self.dataset_dir = dataset_dir
        self.user_history: Dict[str, Dict[str, str]] = {}
        self.evidence_requirements: List[Dict[str, str]] = []
        self._load_user_history()
        self._load_evidence_requirements()

    def _load_user_history(self) -> None:
        path = self.dataset_dir / "user_history.csv"
        if not path.exists():
            print(f"[Rules] Warning: {path} not found.")
            return
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                uid = row.get("user_id", "").strip()
                if uid:
                    self.user_history[uid] = {
                        k: v.strip() for k, v in row.items()
                    }
        print(f"[Rules] Loaded {len(self.user_history)} user history records.")

    def _load_evidence_requirements(self) -> None:
        path = self.dataset_dir / "evidence_requirements.csv"
        if not path.exists():
            print(f"[Rules] Warning: {path} not found.")
            return
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.evidence_requirements.append({k: v.strip() for k, v in row.items()})
        print(f"[Rules] Loaded {len(self.evidence_requirements)} evidence requirements.")

    def get_user_history_summary(self, user_id: str) -> str:
        hist = self.user_history.get(user_id)
        if not hist:
            return "New user with no prior claim history."
        return (
            f"Summary: {hist.get('history_summary', '')}. "
            f"Stats: {hist.get('past_claim_count', 0)} past claims "
            f"({hist.get('accept_claim', 0)} accepted, "
            f"{hist.get('manual_review_claim', 0)} manual reviews, "
            f"{hist.get('rejected_claim', 0)} rejected). "
            f"Flags: {hist.get('history_flags', 'none')}."
        )

    def get_evidence_requirements_text(self, claim_object: str) -> str:
        reqs = []
        for r in self.evidence_requirements:
            obj = r.get("claim_object", "").lower()
            if obj in ("all", claim_object.lower()):
                reqs.append(
                    f"- [{r.get('requirement_id', '')}] "
                    f"Applies to: {r.get('applies_to', '')}. "
                    f"Required: {r.get('minimum_image_evidence', '')}"
                )
        return "\n".join(reqs) if reqs else "No specific requirements found."
