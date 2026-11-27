import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import cpu_prepare as cpu
from split_pilot import DATA_CONTRACT, json_bytes
from transfer import IntegrityError


class CPUPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "input"
        self.output = self.root / "output"
        self.data.mkdir()
        self.rows = []
        for number in range(1, 21):
            case_id = f"BRATS_{number:03}"
            row = {"case_id": case_id, "partition": "train" if number <= 16 else "dev_validation"}
            for kind, folder in (("image", "imagesTr"), ("mask", "labelsTr")):
                body = f"{kind}{number}".encode()
                relative = f"{folder}/{case_id}.nii.gz"
                path = self.data.joinpath(*relative.split("/"))
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(body)
                row[kind] = {"relative_path": relative, "bytes": len(body),
                             "sha256": hashlib.sha256(body).hexdigest()}
            self.rows.append(row)
        self.write_manifest()
        body = json_bytes(DATA_CONTRACT)
        (self.data / "data_contract.json").write_bytes(body)
        (self.data / "data_contract.json.sha256").write_text(hashlib.sha256(body).hexdigest() + "\n")

    def write_manifest(self):
        body = json_bytes({"version": "pilot-20-v1", "split_manifest_sha256": "a" * 64,
                           "cases": self.rows})
        (self.data / "pilot_manifest.json").write_bytes(body)
        self.digest = hashlib.sha256(body).hexdigest()
        (self.data / "pilot_manifest.json.sha256").write_text(self.digest + "\n")

    def test_verifies_frozen_membership_and_content_before_writing_outputs(self):
        manifest = cpu.verify_pilot(self.data, self.digest)
        self.assertEqual(len(manifest["cases"]), 20)
        (self.data / "imagesTr" / "BRATS_001.nii.gz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(IntegrityError, "Source"):
            cpu.prepare(self.data, self.output, self.digest)
        self.assertFalse(self.output.exists())

    def test_rejects_locked_challenge_duplicate_and_traversal_membership(self):
        for mutate in (
            lambda: self.rows[0].update(partition="locked_test"),
            lambda: self.rows[0].update(case_id="BRATS_485"),
            lambda: self.rows[0].update(case_id=self.rows[1]["case_id"]),
            lambda: self.rows[0]["image"].update(relative_path="../imagesTs/BRATS_001.nii.gz"),
        ):
            original = json.loads(json.dumps(self.rows))
            with self.subTest(mutate=mutate):
                mutate()
                self.write_manifest()
                with self.assertRaises(IntegrityError):
                    cpu.verify_pilot(self.data, self.digest)
            self.rows = original
        self.write_manifest()
        (self.data / "unadmitted.nii.gz").write_bytes(b"extra")
        with self.assertRaises(IntegrityError):
            cpu.verify_pilot(self.data, self.digest)

    def fake_convert(self, image, mask, raw):
        case_id = image.name.removesuffix(".nii.gz")
        for index in range(4):
            path = raw / "imagesTr" / f"{case_id}_{index:04}.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic-converted-channel")
        path = raw / "labelsTr" / f"{case_id}.nii.gz"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"synthetic-converted-mask")

    def preprocessed_case(self, destination, case_id):
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / (case_id + ".npz"),
                            data=np.ones((4, 2, 3, 4), dtype=np.float32),
                            seg=np.zeros((1, 2, 3, 4), dtype=np.int8))
        (destination / (case_id + ".pkl")).write_bytes(b"owned-test-properties")

    def fake_plan(self, raw, preprocessed):
        self.assertEqual(len(list((raw / "imagesTr").glob("*.nii.gz"))), 64)
        self.assertEqual(len(list((raw / "labelsTr").glob("*.nii.gz"))), 16)
        self.assertEqual(json.loads((raw / "dataset.json").read_text())["numTraining"], 16)
        preprocessed.mkdir(parents=True)
        (preprocessed / "dataset_fingerprint.json").write_text('{"training_only":true}')
        (preprocessed / "nnUNetPlans.json").write_text(json.dumps({
            "configurations": {"3d_fullres": {
                "data_identifier": "nnUNetPlans_3d_fullres",
                "normalization_schemes": ["ZScoreNormalization"] * 4,
            }},
        }))
        (preprocessed / "gt_segmentations").mkdir()
        for row in self.rows[:16]:
            self.preprocessed_case(preprocessed / "nnUNetPlans_3d_fullres", row["case_id"])
            (preprocessed / "gt_segmentations" / (row["case_id"] + ".nii.gz")).write_bytes(b"mask")

    def fake_validation(self, cases, raw, preprocessed, dataset_json, plans):
        self.assertEqual({row["partition"] for row in cases}, {"dev_validation"})
        self.assertEqual(len(cases), 4)
        self.assertEqual(dataset_json["numTraining"], 20)
        for row in cases:
            self.preprocessed_case(preprocessed / "nnUNetPlans_3d_fullres", row["case_id"])
            (preprocessed / "gt_segmentations" / (row["case_id"] + ".nii.gz")).write_bytes(b"mask")

    def test_train_only_planning_then_validation_with_frozen_plans_and_exact_fold(self):
        with patch.object(cpu, "check_runtime", return_value={"nnunetv2": "2.5.1"}), \
                patch.object(cpu, "convert_case", side_effect=self.fake_convert), \
                patch.object(cpu, "run_planner", side_effect=self.fake_plan), \
                patch.object(cpu, "preprocess_validation", side_effect=self.fake_validation):
            report = cpu.prepare(self.data, self.output, self.digest)
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["fingerprint_cases"], 16)
        self.assertEqual(report["preprocessed_cases"], 20)
        self.assertTrue(report["plans_unchanged_after_validation"])
        preprocessed = self.output / "nnUNet_preprocessed" / cpu.DATASET
        folds = json.loads((preprocessed / "splits_final.json").read_text())
        self.assertEqual(folds, [{"train": [row["case_id"] for row in self.rows[:16]],
                                 "val": [row["case_id"] for row in self.rows[16:]]}])
        self.assertEqual(json.loads((preprocessed / "dataset.json").read_text())["numTraining"], 20)
        self.assertTrue((self.output / "artifact_manifest.json").is_file())
        with self.assertRaises(FileExistsError):
            cpu.prepare(self.data, self.output, self.digest)

    def test_planning_artifact_change_during_validation_cannot_report_success(self):
        def mutate(*args):
            self.fake_validation(*args)
            (args[2] / "dataset_fingerprint.json").write_text('{"leaked":true}')
        with patch.object(cpu, "check_runtime", return_value={}), \
                patch.object(cpu, "convert_case", side_effect=self.fake_convert), \
                patch.object(cpu, "run_planner", side_effect=self.fake_plan), \
                patch.object(cpu, "preprocess_validation", side_effect=mutate):
            with self.assertRaisesRegex(IntegrityError, "Planning artifacts changed"):
                cpu.prepare(self.data, self.output, self.digest)
        self.assertFalse((self.output / "preparation_report.json").exists())
