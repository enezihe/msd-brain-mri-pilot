import copy
import hashlib
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from cpu_prepare import dataset_json
from prediction import MODEL, initialize_predictor, predict_case
from test_smoke_cpu_runtime import synthetic_plans


class RealPredictionCPUTests(unittest.TestCase):
    def test_project_checkpoint_manual_initialization_and_two_native_grid_predictions(self):
        import torch
        import nnunetv2.inference.predict_from_raw_data as predictor_module
        import nnunetv2.utilities.get_network_from_plans as network_module

        files = [Path(inspect.getsourcefile(module)) for module in (predictor_module, network_module)]
        before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]), patch.dict(
                os.environ, {"nnUNet_compile": "false", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
            ):
                root = Path(directory)
                plans = synthetic_plans()
                plans.update({
                    "image_reader_writer": "SimpleITKIO",
                    "foreground_intensity_properties_per_channel": {str(i): {} for i in range(4)},
                })
                config = plans["configurations"]["3d_fullres"]
                config.update({
                    "preprocessor_name": "DefaultPreprocessor",
                    "normalization_schemes": ["ZScoreNormalization"] * 4,
                    "use_mask_for_norm": [True] * 4,
                })
                for suffix, is_seg, order in (("data", False, 3), ("seg", True, 1), ("probabilities", False, 1)):
                    config["resampling_fn_" + suffix] = "resample_data_or_seg_to_shape"
                    config["resampling_fn_" + suffix + "_kwargs"] = {
                        "is_seg": is_seg, "order": order, "order_z": 0, "force_separate_z": None,
                    }
                architecture = config["architecture"]
                network = network_module.get_network_from_plans(
                    architecture["network_class_name"],
                    {**architecture["arch_kwargs"], "deep_supervision": True},
                    architecture["_kw_requires_import"], 4, 4, deep_supervision=True)
                checkpoint = root / "synthetic-project-format.pth"
                torch.save({
                    "network_weights": network.state_dict(), "trainer_name": "nnUNetTrainerPilotSmoke10",
                    "init_args": {"configuration": "3d_fullres", "fold": 0},
                    "inference_allowed_mirroring_axes": (0, 1, 2),
                }, checkpoint)
                plans_path, dataset_path = root / "plans.json", root / "dataset.json"
                plans_path.write_text(json.dumps(plans))
                dataset_path.write_text(json.dumps(dataset_json(20)))
                expected = copy.deepcopy(MODEL)
                for path, key in ((checkpoint, "checkpoint_sha256"), (plans_path, "plans_sha256"),
                                  (dataset_path, "dataset_sha256")):
                    expected[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                shape = (16, 18, 20)
                data = np.random.default_rng(23).normal(size=shape + (4,)).astype(np.float32)
                source = root / "synthetic-source.nii.gz"
                image = nib.Nifti1Image(data, np.eye(4))
                image.header.set_xyzt_units("mm")
                image.set_qform(np.eye(4), 1)
                image.set_sform(np.eye(4), 1)
                nib.save(image, source)

                def factory():
                    predictor = initialize_predictor(
                        checkpoint, plans_path, dataset_path, expected=expected, device="cpu")
                    self.assertFalse(predictor.use_mirroring)
                    self.assertEqual(len(predictor.list_of_parameters), 1)
                    for key, weights in network.state_dict().items():
                        torch.testing.assert_close(predictor.network.state_dict()[key], weights, rtol=0, atol=0)
                    return predictor

                report = predict_case("BRATS_029", source, root / "result", expected, factory,
                                      spatial_shape=shape)
                self.assertEqual(report["status"], "success")
                self.assertTrue(report["grid_verification"]["shape_verified"])
                self.assertTrue(report["grid_verification"]["affine_verified"])
                self.assertEqual(before, {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
                print(json.dumps({
                    "event": "real_local_prediction_cpu_gate_passed",
                    "synthetic_only": True, "real_nnunet_predictor": True,
                    "manual_project_trainer_initialization": True, "warm_mask_matches_cold": True,
                    "source_grid_restored": True, "test_time_mirroring": False,
                    "training_deep_supervision_disabled_for_inference": True,
                    "installed_sources_unchanged": before,
                }), flush=True)
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic)


if __name__ == "__main__":
    unittest.main()
