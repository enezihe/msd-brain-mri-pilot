import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import gpu_probe as probe
from cpu_prepare import DATASET, dataset_json
from split_pilot import json_bytes
from transfer import IntegrityError


class GPUProbeContractTests(unittest.TestCase):
    def test_exact_planned_batch_uses_image_only_center_crop_and_zero_padding(self):
        x, y, z = np.indices((3, 7, 5))
        data = np.stack([1000 * c + 100 * x + 10 * y + z for c in range(4)]).astype(np.float32)
        original = data.copy()
        batch = probe.make_batch(data, (5, 3, 7), 3)
        expected = np.zeros((4, 5, 3, 7), dtype=np.float32)
        expected[:, 1:4, :, 1:6] = data[:, :, 2:5, :]
        self.assertEqual(batch.shape, (3, 4, 5, 3, 7))
        for item in batch:
            np.testing.assert_array_equal(item, expected)
        np.testing.assert_array_equal(data, original)
        with self.assertRaises(IntegrityError):
            probe.make_batch(data * np.nan, (5, 3, 7), 3)

    def test_plan_geometry_is_used_exactly_without_memory_fallbacks(self):
        plans = {"configurations": {"3d_fullres": {
            "patch_size": [32, 48, 64], "batch_size": 2,
            "data_identifier": "nnUNetPlans_3d_fullres",
        }}}
        self.assertEqual(probe.plan_geometry(plans, dataset_json(20)), ((32, 48, 64), 2))
        for mutate in (
            lambda p: p["configurations"]["3d_fullres"].update(batch_size=0),
            lambda p: p["configurations"]["3d_fullres"].update(patch_size=[32, 48]),
            lambda p: p["configurations"]["3d_fullres"].update(patch_size=[32, 48, -1]),
        ):
            changed = copy.deepcopy(plans)
            mutate(changed)
            with self.assertRaises(IntegrityError):
                probe.plan_geometry(changed, dataset_json(20))
        wrong_labels = dataset_json(20)
        wrong_labels["labels"]["enhancing_tumour"] = 2
        with self.assertRaises(IntegrityError):
            probe.plan_geometry(plans, wrong_labels)

    def test_only_hash_bound_prepared_training_case_can_enter_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {name: root / name for name in ("case.npz", "plans.json", "dataset.json",
                                                   "preparation.json", "artifacts.json")}
            np.savez_compressed(files["case.npz"], data=np.zeros((4, 3, 4, 5), dtype=np.float32),
                                seg=np.zeros((1, 3, 4, 5), dtype=np.int8))
            plans = {"configurations": {"3d_fullres": {
                "patch_size": [32, 48, 64], "batch_size": 2,
                "data_identifier": "nnUNetPlans_3d_fullres",
            }}}
            files["plans.json"].write_bytes(json_bytes(plans))
            files["dataset.json"].write_bytes(json_bytes(dataset_json(20)))
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            report = {"status": "success", "dataset": DATASET, "configuration": "3d_fullres",
                      "input_manifest_sha256": probe.PILOT_MANIFEST_SHA256,
                      "fingerprint_cases": 16, "preprocessed_cases": 20,
                      "plans_unchanged_after_validation": True,
                      "planning_hashes": {"nnUNetPlans.json": digest(files["plans.json"])},
                      "folds": [{"train": [f"BRATS_{n:03}" for n in range(1, 17)],
                                 "val": [f"BRATS_{n:03}" for n in range(17, 21)]}]}
            files["preparation.json"].write_bytes(json_bytes(report))
            prefix = f"nnUNet_preprocessed/{DATASET}/"
            files["artifacts.json"].write_bytes(json_bytes({"files": [
                {"path": prefix + relative, "bytes": files[name].stat().st_size,
                 "sha256": digest(files[name])}
                for name, relative in (
                    ("case.npz", "nnUNetPlans_3d_fullres/BRATS_001.npz"),
                    ("plans.json", "nnUNetPlans.json"), ("dataset.json", "dataset.json"))]}))
            args = (files["case.npz"], files["plans.json"], files["dataset.json"],
                    files["preparation.json"], files["artifacts.json"],
                    digest(files["preparation.json"]), digest(files["artifacts.json"]))
            checked_plans, checked_dataset = probe.verify_inputs(*args, "BRATS_001")
            self.assertEqual(checked_plans, plans)
            self.assertEqual(checked_dataset, dataset_json(20))
            with self.assertRaises(IntegrityError):
                probe.verify_inputs(*args[:5], "0" * 64, args[-1], "BRATS_001")
            with self.assertRaises(IntegrityError):
                probe.verify_inputs(*args[:6], "0" * 64, "BRATS_001")
            with self.assertRaises(IntegrityError):
                probe.verify_inputs(*args, "BRATS_017")
            files["case.npz"].write_bytes(b"corrupt")
            with self.assertRaises(IntegrityError):
                probe.verify_inputs(*args, "BRATS_001")
