# Repository Guidelines

## Project Structure & Module Organization

`Application/` contains the OCR demo. See `Application/README.md` when building, running, or changing the demo. `external/Fast-Writer-Adaptation/` contains the research implementation used as a reference for the lab. Keep demo code in `Application/src/lab3/`, and document any necessary changes to the external code. `requirement/` holds the assignment and paper PDFs. `IEEE_Conference_Template/` holds the report source and assets. Keep project documentation in `docs/`. Read `docs/PLAN.md` for project scope and `docs/PAPER_CODE_AUDIT.md` for known gaps between the paper and imported code.

## Build, Test, and Development Commands

The project requires Python 3.12 or newer and uses `uv_build` in `Application/pyproject.toml`. Run the following commands from `Application/`.

- `uv sync`: create or update the local environment from the project metadata.
- `uv run lab3`: start the demo server.
- `uv build`: build a distributable package.
- `uv run python -m compileall src/lab3`: check local Python files for syntax errors.

The imported training and evaluation scripts are not ready to run unchanged; consult `docs/PAPER_CODE_AUDIT.md` before using them. Run the demo tests with `uv run --extra ocr pytest` from `Application/`.

## Coding Style & Naming Conventions

Use four spaces for Python indentation, `snake_case` for modules and functions, and `PascalCase` for classes. Add type hints to new local interfaces. Keep paths, seeds, and experiment settings explicit so runs can be reproduced. No formatter or linter is configured; avoid claiming that one is required until the project adds it.

## Testing Guidelines

Put demo tests in `Application/tests/` as `test_*.py`, and add a test for data parsing, metrics, or model behavior when changing those paths. For experiments, record dataset and writer split, seed, checkpoint, and CER/WER. Select checkpoints on validation data; do not tune on the test split.

## Commit & Pull Request Guidelines

The enclosing course repository has no commits, so no commit-message convention is established. Use short, imperative subjects describing the change. In pull requests, summarize the change, link the relevant task, list verification commands, and include experiment settings and results when applicable. Attach report figures or sample predictions when they help reviewers check an output change. Keep new datasets and checkpoints out of commits unless their inclusion is intentional and documented.
