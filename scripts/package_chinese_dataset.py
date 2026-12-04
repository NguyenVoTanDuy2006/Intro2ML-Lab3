"""Build and verify the source-only FAST Chinese Kaggle release bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any


LICENSE_IDS = {
    "CC0-1.0", "CC-BY-SA-3.0", "CC-BY-SA-4.0", "CC-BY-NC-SA-4.0",
    "GPL-2.0", "ODbL-1.0", "DbCL-1.0", "copyright-authors", "other",
    "unknown", "CC-BY-4.0", "CC-BY-NC-4.0", "PDDL", "CC-BY-3.0",
    "CC-BY-3.0-IGO", "US-Government-Works", "CC-BY-NC-SA-3.0-IGO",
    "CDLA-Permissive-1.0", "CDLA-Sharing-1.0", "CC-BY-ND-4.0",
    "CC-BY-NC-ND-4.0", "ODC-BY-1.0", "LGPL-3.0", "AGPL-3.0",
    "FDL-1.3", "EU-ODP-Legal-Notice", "apache-2.0", "GPL-3.0",
}
NOTEBOOKS = (
    "01_prepare_casia.ipynb",
    "02_train_hmm_phmm.ipynb",
    "03_train_cnn_phmm.ipynb",
    "04_train_sen.ipynb",
    "05_train_fast.ipynb",
    "06_evaluate_chinese.ipynb",
)
PACKAGE_MODULES = (
    "lab3.chinese.config",
    "lab3.chinese.artifacts",
    "lab3.chinese.data.gnt",
    "lab3.chinese.hmm.decoder",
    "lab3.chinese.models.fast",
    "lab3.chinese.training.fast_matrix",
    "lab3.chinese.evaluation.evaluate",
)


class BundleError(ValueError):
    """Raised when the source bundle fails an allowlist or integrity check."""


def allowed_files(repo_root: str | Path) -> list[Path]:
    """Return the complete, deterministic release allowlist."""
    root = Path(repo_root).resolve()
    paths: set[Path] = set()
    for notebook in NOTEBOOKS:
        path = root / "notebook" / "HCTR" / notebook
        if not path.is_file():
            raise BundleError(f"required release notebook is missing: {path.relative_to(root)}")
        paths.add(path)
    for path in (root / "src" / "lab3" / "chinese").rglob("*.py"):
        if "__pycache__" not in path.parts:
            paths.add(path)
    package_init = root / "src" / "lab3" / "__init__.py"
    if not package_init.is_file():
        raise BundleError("src/lab3/__init__.py is missing")
    paths.add(package_init)
    for pattern in ("*.toml", "README.md"):
        paths.update((root / "configs" / "chinese").glob(pattern))
    for name in ("pyproject.toml", "uv.lock"):
        path = root / name
        if not path.is_file():
            raise BundleError(f"required dependency declaration is missing: {name}")
        paths.add(path)
    notebook_readme = root / "notebook" / "HCTR" / "README.md"
    if not notebook_readme.is_file():
        raise BundleError("notebook/HCTR/README.md is missing")
    paths.add(notebook_readme)
    expected_readme = root / "docs" / "chinese" / "KAGGLE_FAST_CHINESE_SOURCE.md"
    if not expected_readme.is_file():
        raise BundleError("docs/chinese/KAGGLE_FAST_CHINESE_SOURCE.md is missing")
    paths.add(expected_readme)
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


def build_bundle(
    repo_root: str | Path,
    output_zip: str | Path,
    *,
    license_id: str = "other",
) -> dict[str, Any]:
    """Create a reproducible allowlist ZIP with clean notebooks and hash manifest."""
    if license_id not in LICENSE_IDS:
        raise ValueError(f"unsupported Kaggle license ID: {license_id!r}")
    root = Path(repo_root).resolve()
    output = Path(output_zip).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = allowed_files(root)
    manifest_files: dict[str, dict[str, Any]] = {}
    for path in selected:
        relative = path.relative_to(root).as_posix()
        release_path = "README.md" if relative == "docs/chinese/KAGGLE_FAST_CHINESE_SOURCE.md" else relative
        if release_path.startswith(("data/", "artifacts/", ".aws/")) or path.name in {"kaggle.json", ".env"}:
            raise BundleError(f"blocked path appeared in allowlist: {relative}")
        if path.suffix == ".ipynb":
            _assert_clean_notebook(path.read_bytes(), release_path)
        payload = path.read_bytes()
        manifest_files[release_path] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
    revision, tree_clean = _source_revision(root)
    manifest = {
        "bundle_format": 1,
        "source_revision": revision,
        "source_tree_clean": tree_clean,
        "file_count": len(manifest_files),
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")

    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9,
            strict_timestamps=True,
        ) as archive:
            for path in selected:
                relative = path.relative_to(root).as_posix()
                release_path = "README.md" if relative == "docs/chinese/KAGGLE_FAST_CHINESE_SOURCE.md" else relative
                _write_zip_entry(archive, release_path, path.read_bytes())
            _write_zip_entry(archive, "bundle-manifest.json", manifest_bytes)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "file_count": len(manifest_files),
        "files": manifest_files,
        "bundle_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "zip_sha256": sha256_file(output),
        "zip_path": str(output),
        "license_id": license_id,
    }


def create_release_staging(
    repo_root: str | Path,
    output_dir: str | Path,
    *,
    license_id: str = "other",
    dataset_id: str = "nvtd1796/fast-chinese-source",
) -> dict[str, Any]:
    """Write Kaggle metadata, README, ZIP and duplicate manifest to staging."""
    if license_id not in LICENSE_IDS:
        raise ValueError(f"unsupported Kaggle license ID: {license_id!r}")
    if not dataset_id or "/" not in dataset_id:
        raise ValueError("dataset_id must have the form owner/slug")
    root = Path(repo_root).resolve()
    stage = Path(output_dir).resolve()
    stage.mkdir(parents=True, exist_ok=True)
    readme_source = root / "docs" / "chinese" / "KAGGLE_FAST_CHINESE_SOURCE.md"
    readme = stage / "README.md"
    shutil.copyfile(readme_source, readme)
    bundle_result = build_bundle(root, stage / "fast-chinese-source.zip", license_id=license_id)
    revision, tree_clean = _source_revision(root)
    manifest = {
        "dataset_id": dataset_id,
        "dataset_version": None,
        "source_revision": revision,
        "source_tree_clean": tree_clean,
        "zip_sha256": bundle_result["zip_sha256"],
        "bundle_manifest_sha256": bundle_result["bundle_manifest_sha256"],
        "file_count": bundle_result["file_count"],
        "files": bundle_result["files"],
        "license_id": license_id,
        "release_status": "local_bundle_verified_pending_kaggle_upload",
    }
    metadata = {
        "title": "FAST Chinese HTR Source Bundle",
        "id": dataset_id,
        "subtitle": "Python notebooks, configs and code for Chinese HTR",
        "description": (
            "Source code and notebooks for the FAST Chinese handwriting recognition reproduction. "
            "CASIA/ICDAR data and training artifacts are excluded. The Kaggle license is 'other': "
            "no open-source license is granted by this upload; copyright remains with the respective authors."
        ),
        "licenses": [{"name": license_id}],
    }
    (stage / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (stage / "bundle-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def verify_extracted_bundle(bundle_zip: str | Path) -> dict[str, Any]:
    """Verify ZIP hashes and import the source/config from its extracted root."""
    archive_path = Path(bundle_zip).resolve()
    if archive_path.is_dir():
        return verify_extracted_layout(archive_path)
    with tempfile.TemporaryDirectory(prefix="fast-chinese-bundle-") as temp_dir:
        extracted = Path(temp_dir)
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            _assert_safe_zip_names(names)
            archive.extractall(extracted)
        result = verify_extracted_layout(extracted)
        result["zip_sha256"] = sha256_file(archive_path)
        return result


def verify_extracted_layout(source_root: str | Path) -> dict[str, Any]:
    """Validate a Kaggle-mounted/extracted source directory and import it cleanly."""
    extracted = Path(source_root).resolve()
    manifest_path = extracted / "bundle-manifest.json"
    if not manifest_path.is_file():
        raise BundleError("bundle-manifest.json is missing from extracted source root")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if manifest.get("file_count") != len(files):
        raise BundleError("bundle manifest file_count does not match files")
    _assert_safe_zip_names(list(files))
    for relative, expected in files.items():
        path = extracted / PurePosixPath(relative)
        if not path.is_file():
            raise BundleError(f"manifest file is missing after extraction: {relative}")
        payload = path.read_bytes()
        if len(payload) != expected["size_bytes"] or hashlib.sha256(payload).hexdigest() != expected["sha256"]:
            raise BundleError(f"SHA-256 mismatch after extraction: {relative}")
        if path.suffix == ".ipynb":
            _assert_clean_notebook(payload, relative)

    import_script = (
        "import importlib; "
        + "; ".join(f"importlib.import_module({name!r})" for name in PACKAGE_MODULES)
        + "; from pathlib import Path; from lab3.chinese.config import load_config; "
        + "config = load_config(Path('configs/chinese/smoke.toml')); "
        + "assert Path(config['source_root']).resolve() == Path.cwd().resolve()"
    )
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(extracted / "src")
    child = subprocess.run(
        [sys.executable, "-c", import_script], cwd=extracted, env=child_env,
        capture_output=True, text=True, check=False,
    )
    if child.returncode != 0:
        raise BundleError(f"extracted-bundle import/config smoke failed: {child.stderr.strip()}")
    return {
        "status": "passed",
        "file_count": manifest["file_count"],
        "imported_modules": list(PACKAGE_MODULES),
        "config_profile": "smoke",
        "layout": "extracted source root",
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _source_revision(repo_root: Path) -> tuple[str, bool]:
    revision_result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
        text=True, check=False,
    )
    revision = revision_result.stdout.strip() if revision_result.returncode == 0 else "unknown"
    status_result = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True,
        text=True, check=False,
    )
    tree_clean = status_result.returncode == 0 and not status_result.stdout.strip()
    return revision, tree_clean


def _assert_clean_notebook(payload: bytes, label: str) -> None:
    try:
        notebook = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise BundleError(f"invalid notebook JSON: {label}") from exc
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") == "code" and (cell.get("outputs") or cell.get("execution_count") is not None):
            raise BundleError(f"notebook has saved outputs/execution count: {label} cell {index}")


def _assert_safe_zip_names(names: list[str]) -> None:
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise BundleError(f"unsafe ZIP path: {name!r}")


def _write_zip_entry(archive: zipfile.ZipFile, name: str, payload: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    archive.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1], type=Path)
    parser.add_argument("--output-dir", default=Path("dist/kaggle/fast-chinese-source"), type=Path)
    parser.add_argument("--dataset-id", default="nvtd1796/fast-chinese-source")
    parser.add_argument("--license-id", default="other", choices=sorted(LICENSE_IDS))
    args = parser.parse_args()
    result = create_release_staging(
        args.repo_root, args.output_dir, license_id=args.license_id, dataset_id=args.dataset_id
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
