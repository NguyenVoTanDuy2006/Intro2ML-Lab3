from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.package_chinese_dataset import build_bundle, create_release_staging, verify_extracted_bundle


ROOT = Path(__file__).resolve().parents[2]


class KaggleBundleTests(unittest.TestCase):
    def test_allowlist_excludes_data_checkpoints_and_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "bundle.zip"
            result = build_bundle(ROOT, output)
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
                self.assertIn("README.md", names)
                self.assertIn("notebook/chinese/01_prepare_casia.ipynb", names)
                self.assertIn("src/lab3/chinese/config.py", names)
                self.assertNotIn("data/sample.gnt", names)
                self.assertFalse(any("checkpoint" in name.lower() for name in names))
                self.assertFalse(any(name.endswith("kaggle.json") for name in names))
            self.assertEqual(result["file_count"], len(result["files"]))

    def test_archived_notebooks_are_clean_and_hash_manifest_matches(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "bundle.zip"
            result = build_bundle(ROOT, output)
            with zipfile.ZipFile(output) as archive:
                manifest = json.loads(archive.read("bundle-manifest.json"))
                self.assertEqual(manifest["files"], result["files"])
                for name in manifest["files"]:
                    if name.endswith(".ipynb"):
                        notebook = json.loads(archive.read(name))
                        self.assertTrue(all(not cell.get("outputs") for cell in notebook["cells"]))
                        self.assertTrue(all(cell.get("execution_count") is None for cell in notebook["cells"]))

    def test_license_must_be_explicitly_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "bundle.zip"
            with self.assertRaises(ValueError):
                build_bundle(ROOT, output, license_id="")

    def test_staging_metadata_and_extracted_bundle_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp) / "fast-chinese-source"
            manifest = create_release_staging(ROOT, stage, dataset_id="nvtd1796/fast-chinese-source")
            metadata = json.loads((stage / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["id"], "nvtd1796/fast-chinese-source")
            self.assertEqual(metadata["licenses"], [{"name": "other"}])
            self.assertTrue((stage / "README.md").is_file())
            self.assertEqual(manifest["release_status"], "local_bundle_verified_pending_kaggle_upload")
            smoke = verify_extracted_bundle(stage / "fast-chinese-source.zip")
            self.assertEqual(smoke["status"], "passed")
            self.assertGreater(smoke["file_count"], 0)

    def test_notebook_bootstraps_kaggles_nested_extracted_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp_root = Path(temp)
            bundle_zip = temp_root / "fast-chinese-source.zip"
            build_bundle(ROOT, bundle_zip)
            input_root = temp_root / "input" / "fast-chinese-source"
            extracted_root = input_root / "fast-chinese-source"
            extracted_root.mkdir(parents=True)
            with zipfile.ZipFile(bundle_zip) as archive:
                archive.extractall(extracted_root)
            work_root = temp_root / "working"
            work_root.mkdir()

            for notebook_path in sorted((ROOT / "notebook/chinese").glob("0[1-6]_*.ipynb")):
                notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
                bootstrap = next(
                    "".join(cell["source"])
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code" and "mounted_source = Path(" in "".join(cell["source"])
                )
                bootstrap = bootstrap.replace(
                    'Path("/kaggle/input/fast-chinese-source")', f"Path({str(input_root)!r})"
                )
                child_env = dict(os.environ)
                child_env.pop("LAB3_SOURCE_ROOT", None)
                child_env["PYTHONPATH"] = ""
                child = subprocess.run(
                    [sys.executable, "-c", bootstrap], cwd=work_root, env=child_env,
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(child.returncode, 0, f"{notebook_path.name}: {child.stderr}")
                self.assertIn(str(extracted_root), child.stdout, notebook_path.name)


if __name__ == "__main__":
    unittest.main()
