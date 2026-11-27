import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import nibabel as nib
import numpy as np

import prediction


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shape = (7, 9, 11)
        self.affine = np.eye(4)
        self.affine[:3, 3] = [11, -7, 4]
        x, y, z = np.indices(self.shape)
        self.data = np.stack([x + 10 * y + 100 * z + 1000 * c for c in range(4)], -1).astype(np.float32)
        self.source = self.root / "source.nii.gz"
        self.save(self.data, self.source)

    def save(self, data, path, affine=None):
        affine = self.affine if affine is None else affine
        image = nib.Nifti1Image(data, affine)
        image.header.set_xyzt_units("mm")
        image.set_qform(affine, 1)
        image.set_sform(affine, 1)
        nib.save(image, path)

    def test_four_channel_io_restores_native_axes_and_deterministic_mask_files(self):
        calls = []

        class Predictor:
            device = SimpleNamespace(type="cpu")

            def predict_single_npy_array(inner, data, properties, **kwargs):
                calls.append(data.copy())
                self.assertEqual(data.shape, (4, 11, 9, 7))
                self.assertEqual(tuple(properties["spacing"]), (1, 1, 1))
                return (data[0].astype(np.int64) % 4).astype(np.uint16)

        reports = []
        for name in ("first", "replay"):
            reports.append(prediction.predict_case(
                "BRATS_029", self.source, self.root / name, prediction.MODEL,
                lambda: Predictor(), spatial_shape=self.shape))
        self.assertEqual(len(calls), 4)
        np.testing.assert_array_equal(calls[0][0], self.data[..., 0].transpose(2, 1, 0))
        expected = (self.data[..., 0].astype(np.int64) % 4).astype(np.uint8)
        for report, name in zip(reports, ("first", "replay")):
            self.assertEqual(report["status"], "success")
            mask = nib.load(self.root / name / "masks" / "BRATS_029.nii.gz")
            np.testing.assert_array_equal(np.asanyarray(mask.dataobj), expected)
            np.testing.assert_array_equal(mask.affine, self.affine)
            self.assertTrue(report["grid_verification"]["shape_verified"])
            self.assertTrue(report["grid_verification"]["affine_verified"])
            self.assertTrue(report["grid_verification"]["region_subset_verified"])
            self.assertEqual(report["mask_sha256"], hashlib.sha256(expected.tobytes()).hexdigest())
            self.assertGreater(report["timings"]["cold_seconds"], 0)
            self.assertGreater(report["timings"]["warm_seconds"], 0)
            self.assertEqual(report["model"], prediction.MODEL)
        self.assertEqual(reports[0]["mask_file_sha256"], reports[1]["mask_file_sha256"])
        self.assertEqual(reports[0]["volumes_ml"], reports[1]["volumes_ml"])

    def test_three_channel_fixture_abstains_before_model_and_writes_no_mask(self):
        self.save(self.data[..., :3], self.source)
        factory = Mock(side_effect=AssertionError("Malformed input must not initialize the model"))
        result = prediction.predict_case(
            "BRATS_999", self.source, self.root / "broken", prediction.MODEL, factory,
            case_kind="synthetic_fixture", spatial_shape=self.shape)
        factory.assert_not_called()
        self.assertEqual(result["status"], "abstained")
        self.assertIsNone(result["volumes_ml"])
        self.assertIsNone(result["mask_sha256"])
        self.assertIsNone(result["mask_file_sha256"])
        self.assertIsNone(result["timings"]["cold_seconds"])
        self.assertIsNone(result["timings"]["warm_seconds"])
        self.assertEqual(result["source_image_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertFalse((self.root / "broken" / "masks" / "BRATS_999.nii.gz").exists())
        self.assertIn("four", result["error"])

    def test_invalid_label_or_cold_warm_disagreement_never_produces_a_mask(self):
        for predictions in ((4, 4), (1, 2)):
            with self.subTest(predictions=predictions):
                model = SimpleNamespace(device=SimpleNamespace(type="cpu"))
                model.predict_single_npy_array = Mock(side_effect=[
                    np.full(self.shape[::-1], label, np.uint8) for label in predictions])
                destination = self.root / str(predictions[0])
                result = prediction.predict_case(
                    "BRATS_029", self.source, destination, prediction.MODEL,
                    lambda: model, spatial_shape=self.shape)
                self.assertEqual(result["status"], "failed")
                self.assertIsNone(result["volumes_ml"])
                self.assertFalse((destination / "masks" / "BRATS_029.nii.gz").exists())

    def test_dice_empty_rules_and_grid_mismatch(self):
        reference = self.root / "reference.nii.gz"
        predicted = self.root / "predicted.nii.gz"
        labels = np.zeros(self.shape, np.uint8)
        labels[0, 0, 0] = 1
        labels[1, 1, 1] = 2
        self.save(labels, reference)
        self.save(labels, predicted)
        same = prediction.dice_case("BRATS_029", predicted, reference, spatial_shape=self.shape)
        self.assertEqual(same["dice"], {"WT": 1.0, "TC": 1.0, "ET": 1.0})
        self.assertEqual(same["reference_empty_regions"], ["ET"])
        labels[2, 2, 2] = 3
        self.save(labels, predicted)
        one_empty = prediction.dice_case("BRATS_029", predicted, reference, spatial_shape=self.shape)
        self.assertEqual(one_empty["dice"]["ET"], 0.0)
        self.assertEqual(one_empty["dice"]["WT"], 0.8)
        shifted = self.affine.copy()
        shifted[0, 3] += 1
        self.save(labels, predicted, shifted)
        with self.assertRaises(prediction.ContractError):
            prediction.dice_case("BRATS_029", predicted, reference, spatial_shape=self.shape)

    def test_gpu_contract_rejects_reference_metadata_other_cases_and_recovery_model(self):
        contract = {
            "version": 1, "mode": "predict", "job_name": "msd-pilot-predict-001",
            "run_id": "pilot-predict-001", "model": copy.deepcopy(prediction.MODEL),
            "cases": [{"case_id": case, "image": copy.deepcopy(image)}
                      for case, image in sorted(prediction.VALIDATION_IMAGES.items())],
            "fixture": {"case_id": "BRATS_999", "image": {"bytes": 1, "sha256": "f" * 64}},
        }
        prediction.validate_gpu_contract(contract)
        for mutate in (
            lambda c: c["cases"][0].update(reference_mask={"sha256": "a" * 64}),
            lambda c: c["cases"][0].update(case_id="BRATS_034"),
            lambda c: c["model"].update(checkpoint_sha256="b" * 64),
        ):
            with self.subTest(mutate=mutate):
                invalid = copy.deepcopy(contract)
                mutate(invalid)
                with self.assertRaises(prediction.ContractError):
                    prediction.validate_gpu_contract(invalid)

    def test_cpu_dice_contract_admits_only_four_frozen_dev_references(self):
        contract = {
            "version": 1, "mode": "dice", "job_name": "msd-pilot-dice-001",
            "run_id": "pilot-dice-001", "prediction_run_id": "pilot-predict-001",
            "cases": [{
                "case_id": case, "reference": copy.deepcopy(reference),
                "prediction": {"bytes": 100, "sha256": "a" * 64},
            } for case, reference in sorted(prediction.REFERENCE_MASKS.items())],
        }
        prediction.validate_dice_contract(contract)
        for mutate in (
            lambda c: c.update(raw_masks="not-admitted"),
            lambda c: c["cases"][0].update(case_id="BRATS_034"),
            lambda c: c["cases"][0]["reference"].update(sha256="b" * 64),
            lambda c: c["cases"][0]["prediction"].update(sha256=None),
        ):
            invalid = copy.deepcopy(contract)
            mutate(invalid)
            with self.assertRaises(prediction.ContractError):
                prediction.validate_dice_contract(invalid)

    def test_input_bindings_reject_duplicates_unadmitted_cases_and_shared_files(self):
        expected = {"BRATS_029", "BRATS_146"}
        bindings = ["BRATS_029=first.nii.gz", "BRATS_146=second.nii.gz"]
        self.assertEqual(set(prediction.parse_bindings(bindings, expected)), expected)
        for invalid in (
            bindings + [bindings[0]], bindings[:1],
            ["BRATS_029=first.nii.gz", "BRATS_334=second.nii.gz"],
            ["BRATS_029=first.nii.gz", "BRATS_146=first.nii.gz"],
        ):
            with self.assertRaises(prediction.ContractError):
                prediction.parse_bindings(invalid, expected)

    def test_synthetic_fixture_is_deterministic_and_always_three_channels(self):
        paths = [self.root / name for name in ("fixture.nii.gz", "same-fixture.nii.gz")]
        descriptors = [prediction.create_broken_fixture(path) for path in paths]
        self.assertEqual(descriptors[0], descriptors[1])
        self.assertEqual(nib.load(paths[0]).shape[-1], 3)
        with self.assertRaises(FileExistsError):
            prediction.create_broken_fixture(paths[0])


if __name__ == "__main__":
    unittest.main()
