# Repository Guidelines

## Project Structure & Module Organization

`src/lab3/chinese/` holds the Chinese (HCTR) pipeline; the package-level `main()` is still a starter entry point. The English (HETR) work lives in self-contained Kaggle notebooks under `notebook/HETR/`; `notebook/HCTR/` drives the Chinese package. `external/Fast-Writer-Adaptation/` contains the research implementation used as a reference for the lab. Keep local adaptations in `src/lab3/` where practical, and document any necessary changes to the external code. `requirement/` holds the assignment and paper PDFs. The report source and PDF live in `report/`. `output/` holds result bundles and local checkpoints (see `output/README.md`). Keep project documentation in `docs/` (index: `docs/README.md`). Read `docs/PLAN.md` for project scope and `docs/PAPER_CODE_AUDIT.md` for known gaps between the paper and imported code.

`Application/` contains the OCR demo. Read `Application/README.md` when configuring, running, or testing the demo.

## Build, Test, and Development Commands

Use Python 3.12 or newer. Run the Chinese pipeline commands below from the repository root. Run demo commands from `Application/`, which has its own `pyproject.toml` and lockfile.

- `uv sync`: create or update the local environment from the project metadata.
- `uv run lab3`: run the current package entry point.
- `uv build`: build a distributable package.
- `uv run python -m compileall src/lab3`: check local Python files for syntax errors.
- `uv run python scripts/package_chinese_dataset.py`: build and verify the Chinese Kaggle source bundle in `dist/`.

The imported training and evaluation scripts are not ready to run unchanged; consult `docs/PAPER_CODE_AUDIT.md` before using them. Run demo tests with `uv run --extra ocr pytest` from `Application/`.

## Coding Style & Naming Conventions

Use four spaces for Python indentation, `snake_case` for modules and functions, and `PascalCase` for classes. Add type hints to new local interfaces. Keep paths, seeds, and experiment settings explicit so runs can be reproduced. No formatter or linter is configured; avoid claiming that one is required until the project adds it.

## Testing Guidelines

Put demo tests in `Application/tests/` as `test_*.py`, and add a test for data parsing, metrics, or model behavior when changing those paths. For experiments, record dataset and writer split, seed, checkpoint, and CER/WER. Select checkpoints on validation data; do not tune on the test split.

## Commit & Pull Request Guidelines

Use short, imperative subjects describing the change. In pull requests, summarize the change, link the relevant task, list verification commands, and include experiment settings and results when applicable. Attach report figures or sample predictions when they help reviewers check an output change. Keep new datasets and checkpoints out of commits unless their inclusion is intentional and documented.
