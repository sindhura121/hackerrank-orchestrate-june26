"""
main.py - Entry point for the Multi-Modal Evidence Review System.

Usage:
    python code/main.py

Reads:  dataset/claims.csv, dataset/user_history.csv, dataset/evidence_requirements.csv,
        dataset/images/test/*

Writes: output.csv  (repo root)  and  dataset/output.csv  (duplicate for compliance)

Requirements: Python 3.9+, pandas, numpy, pillow  (no API keys required)
"""

import sys
import time
import shutil
from pathlib import Path

# Make sure we can import sibling modules when invoked as `python code/main.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import utils
from models import ClaimParser, ImageAnalyzer, DecisionEngine
from rules import RulesEngine


def resolve_image_paths(raw_paths: str) -> list[Path]:
    """Resolve semicolon-separated image paths relative to repo root and dataset dir."""
    paths = []
    for p in raw_paths.split(";"):
        p = p.strip()
        if not p:
            continue
        candidate = config.REPO_ROOT / p
        if not candidate.exists():
            # Try prepending dataset/
            candidate = config.DATASET_DIR / p.lstrip("/")
        paths.append(candidate)
    return paths


def run(input_csv: Path, output_csv: Path,
        rules_engine: RulesEngine,
        claim_parser: ClaimParser,
        image_analyzer: ImageAnalyzer) -> None:

    print(f"[Pipeline] Reading claims from: {input_csv}")
    claims_df = utils.load_csv(input_csv)
    print(f"[Pipeline] Total claims: {len(claims_df)}")

    # Build decision engine using user history from rules engine
    decision_engine = DecisionEngine(
        user_history=rules_engine.user_history,
        evidence_reqs=rules_engine.evidence_requirements,
    )

    results = []

    for idx, row in claims_df.iterrows():
        user_id       = str(row.get("user_id", "")).strip()
        raw_paths     = str(row.get("image_paths", "")).strip()
        user_claim    = str(row.get("user_claim", "")).strip()
        claim_object  = str(row.get("claim_object", "")).strip().lower()

        # 1. Resolve image paths
        image_paths = resolve_image_paths(raw_paths)

        # 2. Parse claim text
        parsed = claim_parser.parse(user_claim, claim_object)

        # 3. Analyse images
        img_analysis = image_analyzer.analyze(image_paths)

        # 4. Decision engine
        preds = decision_engine.predict(
            user_id=user_id,
            image_paths=image_paths,
            user_claim=user_claim,
            claim_object=claim_object,
            parsed=parsed,
            image_analysis=img_analysis,
        )

        # 5. Merge input fields and clean
        preds["user_id"]      = user_id
        preds["image_paths"]  = raw_paths
        preds["user_claim"]   = user_claim
        preds["claim_object"] = claim_object

        results.append(utils.validate_and_clean(preds))

    # Save
    import pandas as pd
    final_df = pd.DataFrame(results)
    utils.save_csv(final_df, output_csv)
    print(f"[Pipeline] Saved {len(final_df)} predictions → {output_csv}")


def main():
    print("=" * 60)
    print("  Multi-Modal Evidence Review System  (local, offline)")
    print("=" * 60)

    start = time.time()

    rules_engine   = RulesEngine()
    claim_parser   = ClaimParser()
    image_analyzer = ImageAnalyzer()

    input_csv  = config.DATASET_DIR / "claims.csv"
    output_root = config.REPO_ROOT / "output.csv"

    run(input_csv, output_root, rules_engine, claim_parser, image_analyzer)

    # Duplicate to dataset/output.csv for submission compliance
    dataset_out = config.DATASET_DIR / "output.csv"
    shutil.copy(output_root, dataset_out)
    print(f"[Pipeline] Duplicate saved → {dataset_out}")

    elapsed = time.time() - start
    print(f"[Pipeline] Done in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
