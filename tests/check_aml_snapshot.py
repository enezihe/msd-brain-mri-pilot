import argparse
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SnapshotScopeTests(unittest.TestCase):
    def test_actual_sdk_upload_contains_only_runtime_code_schema_and_selected_tests(self):
        from azure.ai.ml._utils._asset_utils import get_ignore_file, get_upload_files_from_folder

        uploaded = get_upload_files_from_folder(ROOT, ignore_file=get_ignore_file(ROOT))
        actual = {relative for _, relative in uploaded}
        self.assertEqual(actual, {
            ".amlignore", "cpu_prepare.py", "gpu_probe.py", "smoke_train.py", "mri_contract.py",
            "split_pilot.py", "transfer.py", "schemas/prediction-result.schema.json",
            "tests/test_cpu_prepare.py", "tests/test_gpu_probe.py", "tests/test_mri_contract.py",
            "tests/test_smoke_train.py",
            "prediction.py", "tests/test_prediction.py",
        })

    def test_reincluded_directories_do_not_admit_unapproved_nested_files(self):
        from azure.ai.ml._utils._asset_utils import get_ignore_file

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ".amlignore").write_bytes((ROOT / ".amlignore").read_bytes())
            ignore = get_ignore_file(root)
            for relative in (
                "tests/test_workspace_setup.py", "tests/test_transfer.py",
                "tests/test_smoke_cpu_runtime.py",
                "tests/test_prediction_cpu_runtime.py",
                "recovery_watch.py", "tests/test_recovery_watch.py",
                "tests/data/unexpected.nii.gz", "tests/__pycache__/test_cpu_prepare.pyc",
                "schemas/unapproved.json", "schemas/private/unapproved.json",
                ".venv/site-packages/package.py", "Data/imagesTr/unexpected.nii.gz",
                ".venv/Lib/site-packages/vendor/tests/test_mri_contract.py",
                ".venv/Lib/site-packages/vendor/schemas/private.json",
                ".venv-smoke-cpu/Lib/site-packages/vendor/tests/test_smoke_train.py",
                "nested/cpu_prepare.py",
            ):
                with self.subTest(path=relative):
                    self.assertTrue(ignore.is_file_excluded(root.joinpath(*relative.split("/"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-dir", type=Path, required=True,
                        help="Directory of the already-installed isolated Azure ML CLI extension")
    args = parser.parse_args()
    sys.path.insert(0, str(args.sdk_dir.resolve()))
    unittest.main(argv=[sys.argv[0]], verbosity=2)
