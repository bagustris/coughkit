# Repository Guidelines

## Project Structure & Module Organization

This is a Python audio-processing repository for cough detection and cough segmentation, packaged as an installable `src`-layout package named `coughkit`. The reusable library lives in `src/coughkit/`: `dsp.py` handles preprocessing and classification, `features.py` computes audio features, `segmentation.py` splits cough events, `models.py` loads the classifier/scaler, and `audio_io.py` converts dataset audio and records from the microphone. User-facing CLIs are in `src/coughkit/cli/` (`detect.py`, `segment.py`, `count.py`), exposed as the `cough-detect`, `cough-segment`, and `cough-count` console commands. Offline tooling lives in `scripts/` (`train_classifier.py`, `convert_model_to_json.py`). Keep bundled model artifacts in `models/`, small smoke-test audio in `data/sample_recordings/`, exploratory examples in `notebooks/`, and paper/reference material in `research/`.

## Build, Test, and Development Commands

`coughkit` depends on `audiokit`, a local sibling package that is not on PyPI. Check it out next to this repository and install it first; plain pip ignores the `[tool.uv.sources]` path in `pyproject.toml`. In a virtual environment:

```bash
# Prerequisite (skip the clone if ../audiokit already exists):
git clone git@github.com:bagustris/audiokit.git ../audiokit
pip install -e ../audiokit

# Minimal (inference-only):
pip install -e .

# Development + testing:
pip install -e '.[dev]'

# Training (requires COUGHVID dataset):
pip install -e '.[train]'
# or, with uv (also needs the ../audiokit checkout):
uv pip install -e '.[train]'
```

Run the main workflows with sample data:

```bash
cough-detect  -f data/sample_recordings/cough.wav
cough-segment -f data/sample_recordings/cough.wav -o output_segments/
cough-count   -f data/sample_recordings/cough.wav
```

`pyproject.toml` is the source of truth for dependencies; `requirements.txt` is kept for plain-pip users but omits `audiokit`, so also run `pip install -e ../audiokit` when using it.

### Model Training & Conversion

**Warning:** by default, both scripts overwrite tracked files in `models/`, including the JSON artifacts loaded at runtime, which can change detection results. Do not run them as smoke tests. Write to another directory unless you intend to replace the bundled models:

```bash
mkdir -p /tmp/coughkit-models

# Requires the full COUGHVID dataset and the [train] extra:
python3 scripts/train_classifier.py --coughvid-dir /path/to/coughvid_wav/ \
  --out-model /tmp/coughkit-models/cough_classifier \
  --out-scaler /tmp/coughkit-models/cough_classification_scaler \
  --out-scaler-json /tmp/coughkit-models/cough_classification_scaler.json \
  --out-json /tmp/coughkit-models/cough_classifier_migrated.json

# Converts the original legacy pickle to JSON (requires uv on PATH):
python3 scripts/convert_model_to_json.py --out-dir /tmp/coughkit-converted
```

Training already writes the runtime JSON files, so do not run the converter on its output: the converter is only for the original legacy pickle.

## Coding Style & Naming Conventions

Use standard Python style: 4-space indentation, `snake_case` for functions and variables, `PascalCase` only for classes, and clear module-level constants for model paths or fixed feature lists. Prefer `pathlib.Path` for new file-path code unless modifying an existing `os.path` flow. Preserve the 68-feature extraction order in `src/coughkit/dsp.py` and `scripts/train_classifier.py`; the scaler and classifier depend on that exact layout.

## Testing Guidelines

Tests live under `tests/` and run with `pytest` (configured via `pyproject.toml`, which puts `src` on the path). Run the whole suite with `.venv/bin/python -m pytest`, or a single file/class like `pytest tests/test_segmentation.py`. Fixtures use the small WAVs in `data/sample_recordings/`; keep any new fixtures small. Add tests alongside the existing `test_dsp.py`, `test_features.py`, `test_segmentation.py`, and `test_count_cough.py`.

## Commit & Pull Request Guidelines

Recent history uses short imperative or descriptive commits such as `Update README.md`, `prettify`, and `update code`. Keep commits focused and mention the touched workflow, for example `Update segmentation output handling`. Pull requests should include a brief purpose, the commands run for validation, any model or dependency compatibility notes, and linked issues when applicable. Include screenshots only for notebook or documentation rendering changes.

## Security & Configuration Tips

Do not commit large COUGHVID dataset downloads, generated segment outputs, virtual environments, or local credentials. Treat legacy pickled model files as provenance artifacts; prefer the migrated JSON model for modern runtime compatibility.
