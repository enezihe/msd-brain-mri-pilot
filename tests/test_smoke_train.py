import copy
import hashlib
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import smoke_train as smoke
from transfer import IntegrityError


class Download:
    def __init__(self, value):
        self.value = value
        self.properties = SimpleNamespace(etag="test-etag")

    def chunks(self):
        yield self.value

    def readall(self):
        return self.value


class MemoryContainer:
    def __init__(self):
        self.data = {}
        self.deleted = []
        self.fail_uploads = 0
        self.corrupt_reads = set()

    def list_blobs(self, name_starts_with):
        return [SimpleNamespace(name=name, size=len(body), metadata={})
                for name, body in self.data.items() if name.startswith(name_starts_with)]

    def upload_blob(self, name, data, **kwargs):
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise OSError("test transient upload failure")
        if name in self.data and not kwargs.get("overwrite", False):
            raise AssertionError("Unexpected overwrite")
        self.data[name] = data.read() if hasattr(data, "read") else data

    def download_blob(self, name, **kwargs):
        body = self.data[name]
        return Download(body + b"corrupt" if name in self.corrupt_reads else body)

    def delete_blob(self, name, **kwargs):
        self.deleted.append(name)
        del self.data[name]

    def get_blob_client(self, name):
        return SimpleNamespace(
            download_blob=lambda: Download(self.data[name]),
            upload_blob=lambda data, **kwargs: self.upload_blob(name, data, **kwargs),
        )


class SmokeContractTests(unittest.TestCase):
    def test_recovery_scope_is_explicit_and_never_uses_smoke_outputs(self):
        for attempt in (1, 2):
            settings = smoke.run_settings(attempt)
            self.assertEqual(settings["run_id"], "pilot-recovery-001")
            self.assertEqual(settings["job_name"], f"msd-pilot-recovery-{attempt:03}")
            self.assertEqual(settings["contract"]["patch_size"], [128, 128, 128])
        for attempt in (0, 3, True, "2"):
            with self.subTest(attempt=attempt), self.assertRaises(IntegrityError):
                smoke.run_settings(attempt)
        container = MemoryContainer()
        container.data[smoke.OUTPUT_PREFIX + "protected"] = b"unchanged"
        settings = smoke.run_settings(1)
        store = smoke.CheckpointStore(container, run_id=settings["run_id"],
                                      attempt_number=1, contract=settings["contract"])
        hashes = {"full": "a" * 64, "optimizer": "b" * 64, "scheduler": "c" * 64}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pth"
            path.write_bytes(b"synthetic recovery checkpoint")
            for epoch in range(1, 4):
                row = {"epoch": epoch, "train_loss": -epoch / 10, "validation_loss": -0.2,
                       "checkpoint_write_seconds": 0.1}
                store.publish(path, epoch, settings["contract"],
                              evidence={"state_hashes": hashes, "epoch_metrics": row})
            selected = store.latest(settings["contract"], Path(temp))
            self.assertEqual(selected["manifest"]["state_hashes"], hashes)
            self.assertEqual(selected["manifest"]["epoch"], 3)
            self.assertEqual(container.data[smoke.OUTPUT_PREFIX + "protected"], b"unchanged")
            self.assertTrue(all(name.startswith("runs/pilot-recovery-001/") for name in container.deleted))
            key = "runs/pilot-recovery-001/manifests/epoch-003.json"
            manifest = json.loads(container.data[key])
            del manifest["state_hashes"]
            container.data[key] = json.dumps(manifest).encode()
            with self.assertRaises(IntegrityError):
                store.latest(settings["contract"], Path(temp))

    def test_recovery_reconciles_manifest_commit_before_ledger_event_without_duplicate_epochs(self):
        container = MemoryContainer()
        settings = smoke.run_settings(1)
        first = smoke.CheckpointStore(container, run_id=settings["run_id"],
                                      attempt_number=1, contract=settings["contract"])
        with patch.dict("os.environ", {"AZUREML_RUN_ID": "msd-pilot-recovery-001"}):
            first.event("started")
            first.event("epoch_complete", epoch=1, train_loss=-0.2, validation_loss=-0.3,
                        checkpoint_write_seconds=0.1, checkpoint_upload={"epoch": 1})
        second = smoke.CheckpointStore(container, run_id=settings["run_id"],
                                       attempt_number=2, contract=settings["contract"])
        checkpoint_rows = [{"epoch": 1, "train_loss": -0.2, "validation_loss": -0.3},
                           {"epoch": 2, "train_loss": -0.4, "validation_loss": -0.5}]
        manifest = {"epoch": 2, "epoch_metrics": {**checkpoint_rows[-1], "checkpoint_write_seconds": 0.1},
                    "checkpoint": "runs/pilot-recovery-001/checkpoints/synthetic.pth",
                    "attempt_number": 1}
        with patch.dict("os.environ", {"AZUREML_RUN_ID": "msd-pilot-recovery-002"}):
            result = second.reconcile_epochs(checkpoint_rows, manifest)
            again = second.reconcile_epochs(checkpoint_rows, manifest)
        self.assertEqual(result, again)
        self.assertEqual([row["epoch"] for row in result], [1, 2])
        self.assertTrue(result[-1]["reconciled_after_cancel"])
        self.assertIsNone(result[-1]["checkpoint_upload"]["upload_seconds"])
        events = second.read_events()
        self.assertEqual(len([row for row in events if row["event"] == "epoch_complete"]), 2)
        wrong = copy.deepcopy(checkpoint_rows)
        wrong[0]["train_loss"] = 0.9
        with self.assertRaises(IntegrityError):
            second.reconcile_epochs(wrong, manifest)
        with patch.dict("os.environ", {"AZUREML_RUN_ID": "msd-pilot-recovery-002"}):
            second.event("epoch_complete", **checkpoint_rows[0])
        with self.assertRaises(IntegrityError):
            second.reconcile_epochs(checkpoint_rows, manifest)

    def test_bad_recovery_evidence_is_rejected_before_publication(self):
        settings = smoke.run_settings(1)
        hashes = {"full": "a" * 64, "optimizer": "b" * 64, "scheduler": "c" * 64}
        for evidence in (
            {"state_hashes": {**hashes, "optimizer": "invalid"}, "epoch_metrics": {"epoch": 1}},
            {"state_hashes": hashes, "epoch_metrics": {"epoch": 2}},
        ):
            container = MemoryContainer()
            store = smoke.CheckpointStore(container, run_id=settings["run_id"],
                                          attempt_number=1, contract=settings["contract"])
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "checkpoint.pth"
                path.write_bytes(b"synthetic checkpoint")
                with self.assertRaises(IntegrityError):
                    store.publish(path, 1, settings["contract"], evidence=evidence)
                self.assertEqual(container.data, {})

    def test_scheduler_uses_current_torch_api_preserving_sgd_polynomial_curve_and_resume_state(self):
        class ModernScheduler:
            def __init__(self, optimizer, last_epoch=-1):
                self.optimizer, self.last_epoch = optimizer, last_epoch
                self.step()

            def state_dict(self):
                return {key: value for key, value in vars(self).items() if key != "optimizer"}

            def load_state_dict(self, value):
                vars(self).update(value)

        class LegacyPoly(ModernScheduler):
            def __init__(self, optimizer, initial_lr, max_steps, exponent=0.9, current_step=None):
                self.optimizer, self.initial_lr = optimizer, initial_lr
                self.max_steps, self.exponent, self.ctr = max_steps, exponent, 0
                super().__init__(optimizer, -1 if current_step is None else current_step, False)

            def step(self, current_step=None):
                if current_step is None or current_step == -1:
                    current_step = self.ctr
                    self.ctr += 1
                lr = self.initial_lr * (1 - current_step / self.max_steps) ** self.exponent
                for group in self.optimizer.param_groups:
                    group["lr"] = lr

        def sgd(parameters, lr, **kwargs):
            return SimpleNamespace(param_groups=[{"lr": lr}], settings=kwargs)

        class BaseTrainer:
            def configure_optimizers(self):
                optimizer = sgd(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                momentum=0.99, nesterov=True)
                return optimizer, LegacyPoly(optimizer, self.initial_lr, self.num_epochs)

        modules = {
            "torch": SimpleNamespace(optim=SimpleNamespace(
                SGD=sgd, lr_scheduler=SimpleNamespace(LRScheduler=ModernScheduler,
                                                    _LRScheduler=ModernScheduler))),
            "torch.optim.lr_scheduler": SimpleNamespace(_LRScheduler=ModernScheduler),
            "nnunetv2.training.nnUNetTrainer.nnUNetTrainer": SimpleNamespace(nnUNetTrainer=BaseTrainer),
            "nnunetv2.training.lr_scheduler.polylr": SimpleNamespace(PolyLRScheduler=LegacyPoly),
        }
        with patch.dict(sys.modules, modules):
            trainer = smoke.make_trainer_class()()
            trainer.network = SimpleNamespace(parameters=lambda: ())
            trainer.initial_lr, trainer.weight_decay, trainer.num_epochs = 0.01, 3e-5, 10
            optimizer, scheduler = trainer.configure_optimizers()
            self.assertEqual(optimizer.settings, {"weight_decay": 3e-5, "momentum": 0.99, "nesterov": True})
            for epoch in range(10):
                scheduler.step(epoch)
                self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.01 * (1 - epoch / 10) ** 0.9)
            saved = scheduler.state_dict()
            reloaded_optimizer, reloaded = trainer.configure_optimizers()
            reloaded.load_state_dict(saved)
            self.assertEqual(reloaded.state_dict(), saved)
            scheduler.step(6)
            reloaded.step(6)
            self.assertEqual(optimizer.param_groups, reloaded_optimizer.param_groups)

    def test_loss_gate_accepts_negative_decrease_and_informational_validation(self):
        rows = [{"epoch": n, "train_loss": -0.1 * n,
                 "validation_loss": n / 10, "pseudo_dice": None} for n in range(1, 11)]
        result = smoke.acceptance(rows, "a" * 64, "b" * 64, True)
        self.assertTrue(result["passed"])
        for mutate in (
            lambda x: x[-1].update(train_loss=0.1),
            lambda x: x[4].update(validation_loss=float("nan")),
            lambda x: x[3].update(train_loss=float("inf")),
            lambda x: x.pop(),
            lambda x: x[1].update(epoch=1),
        ):
            changed = copy.deepcopy(rows)
            mutate(changed)
            self.assertFalse(smoke.acceptance(changed, "a" * 64, "b" * 64, True)["passed"])
        self.assertFalse(smoke.acceptance(rows, "a" * 64, "a" * 64, True)["passed"])
        self.assertFalse(smoke.acceptance(rows, "a" * 64, "b" * 64, False)["passed"])

    def test_warm_timing_excludes_first_five_per_phase_not_first_five_per_epoch(self):
        clock = smoke.IterationTiming()
        for _ in range(5):
            clock.add("train", 99)
        clock.add("train", 2)
        self.assertEqual(clock.summary("train")["warm_mean_seconds"], 2)
        self.assertEqual(clock.summary("validation")["warm_iterations"], 0)
        clock.new_epoch()
        clock.add("train", 4)
        clock.add("validation", 100)
        self.assertEqual(clock.summary("train")["warm_mean_seconds"], 4)
        self.assertEqual(clock.summary("validation")["warm_iterations"], 0)
        with self.assertRaises(IntegrityError):
            clock.add("train", float("nan"))

    def test_attempt_ledger_preserves_events_and_distinguishes_process_restarts_of_same_job(self):
        container = MemoryContainer()
        with patch.dict("os.environ", {"AZUREML_RUN_ID": "msd-pilot-smoke-001"}):
            first = smoke.CheckpointStore(container)
            first.event("started")
            first.event("epoch_complete", epoch=1)
            smoke.CheckpointStore(container).event("started")
        rows = [json.loads(line) for line in
                container.data[smoke.OUTPUT_PREFIX + "attempts.jsonl"].splitlines()]
        self.assertEqual([row["event"] for row in rows], ["started", "epoch_complete", "started"])
        self.assertEqual(rows[0]["attempt"], rows[1]["attempt"])
        self.assertNotEqual(rows[0]["attempt"], rows[2]["attempt"])
        self.assertEqual({row["job"] for row in rows}, {"msd-pilot-smoke-001"})
        self.assertEqual({row["run_id"] for row in rows}, {"pilot-smoke-001"})
        self.assertEqual({row["attempt_number"] for row in rows}, {2})

    def test_system_snapshots_archive_legacy_and_never_overwrite_an_attempt(self):
        container = MemoryContainer()
        legacy = b'{"gpu": "attempt-one"}'
        container.data[smoke.OUTPUT_PREFIX + "system_before.json"] = legacy
        store = smoke.CheckpointStore(container)
        relative = store.write_system_snapshot({"gpu": "attempt-two"})
        self.assertEqual(container.data[smoke.OUTPUT_PREFIX + "system_before.json"], legacy)
        self.assertEqual(container.data[smoke.OUTPUT_PREFIX + "attempt-001/system_before.json"], legacy)
        self.assertTrue(relative.startswith("attempt-002/system_before-"))
        first = container.data[smoke.OUTPUT_PREFIX + relative]
        second = smoke.CheckpointStore(container).write_system_snapshot({"gpu": "new-process"})
        self.assertNotEqual(relative, second)
        self.assertEqual(container.data[smoke.OUTPUT_PREFIX + relative], first)

    def test_checkpoint_pairs_are_hash_verified_retained_and_resumable(self):
        container = MemoryContainer()
        store = smoke.CheckpointStore(container, sleep=lambda _: None)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = smoke.CONTRACT
            self.assertIsNone(store.latest(contract, root))
            for epoch in range(1, 11):
                path = root / "checkpoint.pth"
                path.write_bytes(b"checkpoint epoch " + str(epoch).encode())
                store.publish(path, epoch, contract)
            self.assertEqual(len(container.deleted), 16)
            self.assertTrue(all(name.startswith(smoke.OUTPUT_PREFIX) for name in container.deleted))
            self.assertFalse(any("epoch-001" in name for name in container.data))
            resume = store.latest(contract, root)
            self.assertEqual(resume["manifest"]["epoch"], 10)
            self.assertEqual(resume["path"].read_bytes(), b"checkpoint epoch 10")
            store.publish(path, 10, contract, final=True)
            self.assertEqual(len([n for n in container.data if "/manifests/" in n]), 3)
            incompatible = {**contract, "batch_size": 1}
            with self.assertRaises(IntegrityError):
                store.latest(incompatible, root)
            manifest_name = smoke.OUTPUT_PREFIX + "manifests/final.json"
            manifest = json.loads(container.data[manifest_name])
            container.corrupt_reads.add(manifest["checkpoint"])
            with self.assertRaises(IntegrityError):
                store.latest(contract, root)

    def test_incomplete_upload_is_not_resumed_but_corrupt_manifest_is_not_ignored(self):
        container = MemoryContainer()
        store = smoke.CheckpointStore(container, sleep=lambda _: None)
        container.data[smoke.OUTPUT_PREFIX + "checkpoints/orphan.pth"] = b"incomplete"
        with tempfile.TemporaryDirectory() as temp:
            self.assertIsNone(store.latest(smoke.CONTRACT, Path(temp)))
            container.data[smoke.OUTPUT_PREFIX + "manifests/epoch-001.json"] = b"{}"
            with self.assertRaises(IntegrityError):
                store.latest(smoke.CONTRACT, Path(temp))

    def test_checkpoint_upload_has_three_retries_then_fails_without_manifest(self):
        container = MemoryContainer()
        delays = []
        store = smoke.CheckpointStore(container, sleep=delays.append)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pth"
            path.write_bytes(b"model")
            container.fail_uploads = 3
            result = store.publish(path, 1, smoke.CONTRACT)
            self.assertEqual(result["upload_attempts"], 4)
            self.assertEqual(result["checkpoint_bytes"], 5)
            self.assertEqual(len(delays), 3)
            container.fail_uploads = 4
            with self.assertRaises(OSError):
                store.publish(path, 2, smoke.CONTRACT)
            self.assertNotIn(smoke.OUTPUT_PREFIX + "manifests/epoch-002.json", container.data)

    def test_remote_hash_must_match_before_completion_manifest_is_written(self):
        container = MemoryContainer()
        store = smoke.CheckpointStore(container, sleep=lambda _: None)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pth"
            path.write_bytes(b"model")
            digest = hashlib.sha256(b"model").hexdigest()
            name = smoke.OUTPUT_PREFIX + f"checkpoints/epoch-001-{digest}.pth"
            container.corrupt_reads.add(name)
            with self.assertRaises(IntegrityError):
                store.publish(path, 1, smoke.CONTRACT)
            self.assertNotIn(smoke.OUTPUT_PREFIX + "manifests/epoch-001.json", container.data)

    def test_invalid_publication_is_rejected_before_any_remote_write(self):
        container = MemoryContainer()
        store = smoke.CheckpointStore(container, sleep=lambda _: None)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pth"
            path.write_bytes(b"model")
            for epoch, final in ((0, False), (11, False), (True, False), (3, True)):
                with self.subTest(epoch=epoch, final=final):
                    with self.assertRaises(IntegrityError):
                        store.publish(path, epoch, smoke.CONTRACT, final=final)
                    self.assertEqual(container.data, {})

    def test_manifest_cannot_escape_prefix_or_delete_unrelated_objects(self):
        container = MemoryContainer()
        store = smoke.CheckpointStore(container, sleep=lambda _: None)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pth"
            path.write_bytes(b"model")
            store.publish(path, 1, smoke.CONTRACT)
            key = smoke.OUTPUT_PREFIX + "manifests/epoch-001.json"
            row = json.loads(container.data[key])
            row["checkpoint"] = "prepared/pilot-prepare-002/protected.pth"
            container.data[key] = json.dumps(row).encode()
            with self.assertRaises(IntegrityError):
                store.latest(smoke.CONTRACT, Path(temp))
            self.assertEqual(container.deleted, [])

    def test_real_checkpoint_hooks_preserve_next_epoch_and_training_state(self):
        class State:
            def __init__(self, value):
                self.value = value

            def state_dict(self):
                return {"value": self.value}

            def load_state_dict(self, value, **kwargs):
                self.value = value["value"]

        class Logger:
            def get_checkpoint(self):
                return {"train_losses": [-0.5]}

            def load_checkpoint(self, value):
                self.restored = value

        rng = SimpleNamespace(get_rng_state_all=lambda: [], set_rng_state_all=lambda _: None)
        fake_torch = SimpleNamespace(
            save=pickle.dump, load=lambda path, **kwargs: pickle.loads(Path(path).read_bytes()),
            get_rng_state=lambda: b"rng", set_rng_state=lambda _: None, cuda=rng,
        )
        fake_base = SimpleNamespace(nnUNetTrainer=object)
        with patch.dict(sys.modules, {
            "torch": fake_torch,
            "nnunetv2.training.nnUNetTrainer.nnUNetTrainer": fake_base,
        }):
            trainer_class = smoke.make_trainer_class()
            source = trainer_class()
            source.network, source.optimizer = State(4), State(5)
            source.grad_scaler, source.lr_scheduler = State(6), State(7)
            source.logger, source._best_ema = Logger(), 0.6
            source.my_init_kwargs, source.inference_allowed_mirroring_axes = {}, (0, 1, 2)
            source.initial_weights_hash = "a" * 64
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "checkpoint.pth"
                for completed in (1, 10):
                    source.current_epoch = completed - 1
                    source.smoke_rows = [{"epoch": n} for n in range(1, completed + 1)]
                    source.save_checkpoint(path)
                    target = trainer_class()
                    target.was_initialized = True
                    target.network, target.optimizer = State(0), State(0)
                    target.grad_scaler, target.lr_scheduler = State(0), State(0)
                    target.logger = Logger()
                    target.load_checkpoint(path)
                    self.assertEqual(target.current_epoch, completed)
                    self.assertEqual(target.initial_weights_hash, "a" * 64)
                    self.assertEqual([x.value for x in (
                        target.network, target.optimizer, target.grad_scaler, target.lr_scheduler
                    )], [4, 5, 6, 7])
                    self.assertEqual(target.logger.restored, {"train_losses": [-0.5]})
                source.grad_scaler = None
                source.save_checkpoint(path)
                target.grad_scaler = None
                target.load_checkpoint(path)
                self.assertIsNone(target.grad_scaler)
                payload = pickle.loads(path.read_bytes())
                payload["pilot"]["contract"] = {**smoke.CONTRACT, "fold": 1}
                path.write_bytes(pickle.dumps(payload))
                with self.assertRaises(IntegrityError):
                    target.load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
