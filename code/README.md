# Multi-Modal Evidence Review System — 100% Local & Offline Solution

This directory contains the Python codebase for the HackerRank Orchestrate Multi-Modal Evidence Review hackathon challenge.

## Design & Architecture

The system is designed to run **completely local, offline, and without any API keys, internet access, or cloud services**. It uses deterministic natural language processing (NLP), image statistical feature extraction, and a rules-based decision engine to evaluate claims.

```
claims.csv
    │
    ▼
ClaimParser          ← Keyword-based NLP on customer conversation lines
    │  issue_type, object_part, injection_detected
    ▼
ImageAnalyzer        ← PIL / numpy image processing (sharpness, brightness, contrast)
    │  blurry_images, dark_images, images_found
    ▼
RulesEngine          ← Loads user_history.csv + evidence_requirements.csv
    │  user risk flags, evidence checklists
    ▼
DecisionEngine       ← Combines features using deterministic decision rules
    │
    ▼
output.csv           ← Formatted and cleaned to match strict required schema
```

---

## File Structure

- **`config.py`**: Local configurations, directory paths, and thresholds (blurriness, brightness, contrast) for image processing.
- **`models.py`**:
  - **`ClaimParser`**: Extracts `issue_type`, `object_part`, and checks for text instruction injection (prompt attacks).
  - **`ImageAnalyzer`**: Processes images using PIL and numpy to compute sharpness, brightness, and contrast.
  - **`DecisionEngine`**: Evaluates claim status (`supported`, `contradicted`, `not_enough_information`), flags risks, and determines severity.
- **`rules.py`**: Loads and manages the `user_history.csv` and `evidence_requirements.csv` lookups.
- **`utils.py`**: Data validation, CSV formatting, and schema validation.
- **`main.py`**: Orchestrates the entire prediction pipeline for `claims.csv`.
- **`evaluation/main.py`**: Evaluates the pipeline on `sample_claims.csv` and generates `evaluation_report.md`.

---

## Setup & Dependencies

The codebase requires Python 3.9+ and the following packages:
```bash
pip install pandas numpy pillow
```

No external API clients, API keys, or `.env` files are required.

---

## Execution

### 1. Run Predictions
To run the predictions pipeline on the test dataset `dataset/claims.csv`:
```bash
python3 code/main.py
```
This writes the final formatted outputs to `output.csv` at the repository root and duplicates it as `dataset/output.csv` for evaluator compliance.

### 2. Run Evaluation
To run the evaluation pipeline on `dataset/sample_claims.csv`:
```bash
python3 code/evaluation/main.py
```
This prints the metrics to console and writes a detailed evaluation report to `code/evaluation/evaluation_report.md`.
