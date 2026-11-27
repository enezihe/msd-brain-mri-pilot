import hashlib
import importlib.metadata
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cpu_prepare import dataset_json
from smoke_train import CONTRACT, make_trainer_class, tree_hash
from transfer import IntegrityError


def synthetic_plans():
    return {
        "dataset_name": "Dataset599_SyntheticCPUGate", "plans_name": "nnUNetPlans",
        "transpose_forward": [0, 1, 2], "transpose_backward": [0, 1, 2],
        "configurations": {"3d_fullres": {
            "data_identifier": "synthetic_only", "batch_size": 2, "patch_size": [16, 16, 16],
            "batch_dice": True, "spacing": [1, 1, 1],
            "architecture": {
                "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
                "arch_kwargs": {
                    "n_stages": 3, "features_per_stage": [4, 8, 16],
                    "conv_op": "torch.nn.modules.conv.Conv3d",
                    "kernel_sizes": [[3, 3, 3]] * 3, "strides": [[1, 1, 1], [2, 2, 2], [2, 2, 2]],
                    "n_conv_per_stage": [1, 1, 1], "n_conv_per_stage_decoder": [1, 1],
                    "conv_bias": True, "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
                    "norm_op_kwargs": {"eps": 1e-5, "affine": True},
                    "dropout_op": None, "dropout_op_kwargs": None,
                    "nonlin": "torch.nn.LeakyReLU", "nonlin_kwargs": {"inplace": True},
                },
                "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
            },
        }},
    }


class RealSmokeCPURuntimeTests(unittest.TestCase):
    def test_two_real_cpu_optimizer_steps_scheduler_and_full_checkpoint_reload(self):
        import torch
        import nnunetv2.paths as paths
        import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as trainer_module
        import nnunetv2.training.lr_scheduler.polylr as scheduler_module

        self.assertEqual(torch.__version__.split("+")[0], "2.7.1")
        self.assertEqual(importlib.metadata.version("nnunetv2"), "2.5.1")
        source_files = [Path(inspect.getsourcefile(module))
                        for module in (trainer_module, scheduler_module)]
        before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
        original_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory(prefix="msd-smoke-cpu-") as directory, (
                torch.random.fork_rng(devices=[])
            ):
                root = Path(directory)
                environment = {
                    "nnUNet_raw": str(root / "raw"), "nnUNet_preprocessed": str(root / "prepared"),
                    "nnUNet_results": str(root / "results"), "nnUNet_compile": "false",
                }
                with patch.dict(os.environ, environment), (
                    patch.multiple(paths, **{key: value for key, value in environment.items()
                                            if key != "nnUNet_compile"})
                ), patch.multiple(
                    trainer_module, **{key: value for key, value in environment.items()
                                       if key in ("nnUNet_preprocessed", "nnUNet_results")}
                ):
                    trainer_class = make_trainer_class({**CONTRACT, "run_id": "pilot-recovery-001"})

                    def build():
                        trainer = trainer_class(synthetic_plans(), "3d_fullres", 0, dataset_json(20),
                                                device=torch.device("cpu"))
                        trainer.num_epochs = 10
                        trainer.initialize()
                        trainer.smoke_rows = []
                        trainer.initial_weights_hash = tree_hash(dict(trainer.network.named_parameters()))
                        return trainer

                    torch.manual_seed(20261121)
                    trainer = build()
                    self.assertIsNone(trainer.grad_scaler)
                    self.assertTrue(all(parameter.device.type == "cpu"
                                        for parameter in trainer.network.parameters()))
                    initial = tree_hash(dict(trainer.network.named_parameters()))
                    inputs = torch.randn(2, 4, 16, 16, 16)
                    target = torch.randint(0, 4, (2, 1, 16, 16, 16))
                    coarse = torch.nn.functional.interpolate(target.float(), scale_factor=0.5,
                                                             mode="nearest").long()
                    batch = {"data": inputs, "target": [target, coarse]}
                    step_count = []
                    hook = trainer.optimizer.register_step_post_hook(lambda *_: step_count.append(1))
                    outputs = [trainer.train_step(batch) for _ in range(2)]
                    hook.remove()
                    self.assertEqual(len(step_count), 2)
                    losses = [float(output["loss"]) for output in outputs]
                    self.assertTrue(np.isfinite(losses).all())
                    changed = tree_hash(dict(trainer.network.named_parameters()))
                    self.assertNotEqual(initial, changed)
                    self.assertTrue(trainer.optimizer.state)
                    trainer.lr_scheduler.step(1)
                    expected_lr = trainer.initial_lr * (1 - 1 / 10) ** 0.9
                    self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], expected_lr)
                    trainer.on_train_epoch_end(outputs)
                    trainer.smoke_rows = [{"epoch": 1, "synthetic_cpu_gate": True,
                                           "optimizer_steps": 2, "train_losses": losses}]
                    checkpoint = root / "synthetic_checkpoint.pth"
                    trainer.save_checkpoint(checkpoint)
                    trainer.current_epoch = 1
                    expected_state = trainer.training_state_hash()
                    restored = build()
                    restored.load_checkpoint(checkpoint)
                    self.assertEqual(restored.current_epoch, 1)
                    self.assertEqual(expected_state, restored.training_state_hash())
                    self.assertEqual(restored.resume_state_proof["expected"],
                                     restored.resume_state_proof["actual"])
                    self.assertEqual(trainer.training_hashes(), restored.training_hashes())
                    trainer.network.eval()
                    restored.network.eval()
                    with torch.no_grad():
                        expected = trainer.network(inputs)
                        actual = restored.network(inputs)
                    for left, right in zip(expected, actual):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    trainer.network.train()
                    restored.network.train()
                    trainer.lr_scheduler.step(2)
                    restored.lr_scheduler.step(2)
                    left_loss = float(trainer.train_step(batch)["loss"])
                    right_loss = float(restored.train_step(batch)["loss"])
                    self.assertEqual(left_loss, right_loss)
                    self.assertEqual(trainer.training_hashes(), restored.training_hashes())
                    corrupted = torch.load(checkpoint, map_location="cpu", weights_only=False)
                    corrupted["optimizer_state"]["param_groups"][0]["momentum"] = 0.5
                    corrupt_path = root / "tampered_optimizer.pth"
                    torch.save(corrupted, corrupt_path)
                    with self.assertRaises(IntegrityError):
                        build().load_checkpoint(corrupt_path)
                    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
                    self.assertEqual(before, after)
                    print(json.dumps({
                        "event": "real_local_cpu_gate_passed", "torch": torch.__version__,
                        "nnunetv2": importlib.metadata.version("nnunetv2"),
                        "device": "cpu", "synthetic_input_shape": list(inputs.shape),
                        "optimizer_steps": len(step_count), "losses": losses,
                        "scheduler_lr": expected_lr, "full_reload_state_sha256": expected_state,
                        "checkpoint_bytes": checkpoint.stat().st_size,
                        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        "installed_sources_unchanged": before, "weights_changed": True,
                        "reloaded_predictions_exact": True, "mri_data_used": False,
                        "next_optimizer_step_after_resume_exact": True,
                        "optimizer_scheduler_full_state_hashes_match": True,
                        "tampered_optimizer_checkpoint_rejected": True,
                    }), flush=True)
        finally:
            torch.set_num_threads(original_threads)


if __name__ == "__main__":
    unittest.main()
