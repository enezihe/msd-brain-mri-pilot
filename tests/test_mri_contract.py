import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from jsonschema import ValidationError

import mri_contract as contract


class MRIContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shape = (5, 6, 7)
        self.affine = np.eye(4)
        self.affine[:3, 3] = [11, -7, 4]
        x, y, z = np.indices(self.shape)
        self.voxels = np.stack([x + 10 * y + 100 * z + 1000 * c
                                for c in range(4)], axis=-1).astype(np.float32)
        self.labels = np.zeros(self.shape, dtype=np.uint8)
        self.labels[0, 1, 2] = 1
        self.labels[3, 2, 1] = 2
        self.labels[1, 4, 5] = 3
        self.image = self.root / "BRATS_001.nii.gz"
        self.mask = self.root / "prediction.nii.gz"
        self.save(self.voxels, self.image)
        self.save(self.labels, self.mask)

    def save(self, data, path, affine=None, units="mm"):
        affine = self.affine if affine is None else affine
        image = nib.Nifti1Image(data, affine)
        image.header.set_xyzt_units(units)
        image.set_qform(affine, code=1)
        image.set_sform(affine, code=1)
        nib.save(image, path)

    def test_channels_and_asymmetric_geometry_survive_conversion_and_reopening(self):
        paths = contract.convert_case(self.image, self.mask, self.root / "converted",
                                      spatial_shape=self.shape)
        self.assertEqual(len(paths), 5)
        for channel in range(4):
            path = next(p for p in paths if p.name.endswith(f"_{channel:04}.nii.gz"))
            reopened = nib.load(path)
            np.testing.assert_array_equal(np.asanyarray(reopened.dataobj), self.voxels[..., channel])
            np.testing.assert_array_equal(reopened.affine, self.affine)
            self.assertEqual(reopened.header.get_xyzt_units()[0], "mm")
        restored = nib.load(next(p for p in paths if p.parent.name == "labelsTr"))
        np.testing.assert_array_equal(np.asanyarray(restored.dataobj), self.labels)
        np.testing.assert_array_equal(restored.affine, self.affine)
        with self.assertRaises(FileExistsError):
            contract.convert_case(self.image, self.mask, self.root / "converted",
                                  spatial_shape=self.shape)

    def test_task01_regions_use_label_three_as_et_and_absolute_affine_determinant(self):
        affine = np.array([[0, -3, 0, 12], [2, 0, 0, -5],
                           [0, 0, -4, 8], [0, 0, 0, 1]], dtype=float)
        volumes = contract.region_volumes(self.labels, affine)
        self.assertAlmostEqual(volumes["WT"], 0.072)
        self.assertAlmostEqual(volumes["TC"], 0.048)
        self.assertAlmostEqual(volumes["ET"], 0.024)
        self.labels[self.labels == 3] = 0
        self.assertEqual(contract.region_volumes(self.labels, affine)["ET"], 0)
        with self.assertRaises(contract.ContractError):
            contract.region_volumes(self.labels, np.zeros((4, 4)))

    def test_wrong_labels_fractional_values_and_nan_cannot_become_no_tumour(self):
        for invalid in (4, 1.5, np.nan):
            with self.subTest(invalid=invalid):
                labels = self.labels.astype(np.float32)
                labels[0, 0, 0] = invalid
                self.save(labels, self.mask)
                report = contract.evaluate_mask("BRATS_001", self.image, self.mask,
                                                spatial_shape=self.shape)
                contract.validate_result(report)
                self.assertEqual(report["status"], "failed")
                self.assertIsNone(report["volumes_ml"])
                self.assertIsNone(report["mask_sha256"])
                self.assertTrue(report["error"])

    def test_source_grid_flips_shifts_units_and_qform_conflicts_fail_explicitly(self):
        for change in ("shift", "flip", "units", "qform"):
            with self.subTest(change=change):
                affine = self.affine.copy()
                if change == "shift":
                    affine[0, 3] += 1
                if change == "flip":
                    affine[0, 0] = -1
                self.save(self.labels, self.mask, affine, "meter" if change == "units" else "mm")
                if change == "qform":
                    image = nib.load(self.mask)
                    other = self.affine.copy()
                    other[2, 3] += 2
                    image.set_qform(other, code=1)
                    nib.save(image, self.mask)
                report = contract.evaluate_mask("BRATS_001", self.image, self.mask,
                                                spatial_shape=self.shape)
                self.assertEqual(report["status"], "failed")
                self.assertIsNone(report["volumes_ml"])
                contract.validate_result(report)

    def test_invalid_channel_count_shape_and_nonfinite_image_fail_before_conversion(self):
        for data in (self.voxels[..., :3], self.voxels[:4], self.voxels * np.nan):
            with self.subTest(shape=data.shape):
                self.save(data, self.image)
                destination = self.root / "must-not-exist"
                with self.assertRaises(contract.ContractError):
                    contract.convert_case(self.image, self.mask, destination, spatial_shape=self.shape)
                self.assertFalse(destination.exists())

    def test_success_empty_mask_and_replay_schema_and_voxel_hashes(self):
        first = contract.evaluate_mask("BRATS_001", self.image, self.mask, spatial_shape=self.shape)
        contract.validate_result(first)
        self.assertEqual(first["status"], "success")
        self.assertEqual(first["volumes_ml"], {"WT": 0.003, "TC": 0.002, "ET": 0.001})
        self.assertEqual(first["mask_sha256"], hashlib.sha256(self.labels.tobytes()).hexdigest())
        self.save(self.labels, self.mask)
        replay = contract.evaluate_mask("BRATS_001", self.image, self.mask, spatial_shape=self.shape)
        self.assertEqual(first["mask_sha256"], replay["mask_sha256"])
        self.assertEqual(first["volumes_ml"], replay["volumes_ml"])
        self.save(np.zeros(self.shape, dtype=np.uint8), self.mask)
        empty = contract.evaluate_mask("BRATS_001", self.image, self.mask, spatial_shape=self.shape)
        self.assertEqual(empty["status"], "success")
        self.assertEqual(empty["volumes_ml"], dict.fromkeys(("WT", "TC", "ET"), 0))
        contract.validate_result(empty)

    def test_json_rejects_success_shaped_failures_nonfinite_or_inconsistent_volumes(self):
        valid = contract.evaluate_mask("BRATS_001", self.image, self.mask, spatial_shape=self.shape)
        for mutate in (
            lambda r: r.update(status="failed"),
            lambda r: r["volumes_ml"].update(ET=100),
            lambda r: r["volumes_ml"].update(WT=float("nan")),
            lambda r: r.update(mask_sha256=None),
            lambda r: r.update(unrecognized="not permitted"),
        ):
            with self.subTest(mutate=mutate):
                invalid = copy.deepcopy(valid)
                mutate(invalid)
                with self.assertRaises((ValidationError, contract.ContractError)):
                    contract.validate_result(invalid)
        abstained = contract.failure_result("BRATS_001", "Missing sequence", status="abstained")
        contract.validate_result(abstained)
        self.assertIsNone(abstained["volumes_ml"])

    def test_unreadable_input_returns_failure_not_an_empty_success_mask(self):
        self.mask.write_bytes(b"not-a-nifti-file")
        report = contract.evaluate_mask("BRATS_001", self.image, self.mask, spatial_shape=self.shape)
        self.assertEqual(report["status"], "failed")
        contract.validate_result(report)
