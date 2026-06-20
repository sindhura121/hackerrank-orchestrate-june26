"""
config.py - Local configuration for the Multi-Modal Evidence Review System.
No API keys, no cloud services. Fully offline.
"""
import os
from pathlib import Path

# Directory layout
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

# Image analysis thresholds (tuned on sample_claims.csv)
BLURRINESS_THRESHOLD = 100.0      # Normalized laplacian variance; below = blurry
BRIGHTNESS_LOW_THRESHOLD = 50.0   # Mean pixel brightness below = too dark
BRIGHTNESS_HIGH_THRESHOLD = 230.0 # Mean pixel brightness above = overexposed

# Standard image resize for analysis
IMG_ANALYSIS_SIZE = (256, 256)

# Reproducibility seed
RANDOM_SEED = 42
