# Chinese HTR profiles

All profiles use seed 42 and separate raw `data_root` from writable `artifact_root`.
`smoke` is CPU-only and capped at a few synthetic samples. `preflight` exercises
real input in a short session. `pilot` caps work and preserves resume artifacts.
`full.toml` has an uncapped budget and `mode = "train"`, so training notebooks
keep it locked until `allow_full_run = true` and a reviewed `pilot_report` path
are supplied. Notebook 01 loads this profile for `data_preparation` and uses
`mode = "full"` only to build full-corpus manifests; this does not unlock model
training.

`budget.max_ram_fraction` and `max_vram_fraction` default to 0.8, retaining the
20% headroom specified by the quickstart. `max_session_seconds` is a per-session
limit. A sample/line/frame cap of `-1` means uncapped; for training it is
allowed only after the pilot gate. Pilot caps are initial reproduction choices (R);
adjust them from the preflight inventory and record the resolved config/hash in
the run manifest.

`hmm.state_tying_chunk_pairs` bounds exact pairwise scoring scratch; it does not
change the state-tying criterion. `sen.decay_unit` may be changed to
`images_seen` only for the dev sensitivity run. `fast` defaults to the P1/P2 core
configuration `connection_2`, `tau=3`, full local window, and replicate boundary.

On Kaggle, use the dependency versions already installed in the notebook runtime
for PyTorch/CUDA. Run the package preflight and record Python, NumPy, SciPy,
Pillow, PyTorch, CUDA, and device versions before a neural preflight.

For local preprocessing and data tests, install only the lightweight notebook
dependencies with `uv sync --extra chinese-notebooks`. PyTorch is in the separate
`chinese-neural` extra so a local install does not pull a large CUDA runtime.
For local CPU neural checks, install a CPU wheel with
`UV_CACHE_DIR=.cache/uv uv pip install --python .venv/bin/python --torch-backend=cpu torch`.
Kaggle notebooks should keep the runtime's compatible PyTorch/CUDA build.
