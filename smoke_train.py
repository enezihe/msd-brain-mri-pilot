import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from uuid import uuid4

import numpy as np

from cpu_prepare import DATASET, check_runtime
from gpu_probe import PREFIX, plan_geometry, system_report, verify_inputs
from split_pilot import json_bytes
from transfer import IntegrityError, local_digest


OUTPUT_PREFIX = "runs/pilot-smoke-001/"
RUN_ID = "pilot-smoke-001"
JOB_NAME = "msd-pilot-smoke-002"
ATTEMPT_NUMBER = 2
TRAINER_CHANGE = {
    "torch": "2.7.1+cu118", "nnunetv2": "2.5.1",
    "scope": "Project trainer subclass only; no installed-source edits or image rebuild",
    "scheduler": "Omit removed verbose constructor argument; inherit nnU-Net polynomial step, exponent 0.9",
    "optimizer": "Unchanged SGD, lr0.01, momentum0.99, nesterov, weight_decay0.00003",
}
PREPARATION_SHA = "7d75d991c33494fcca3ea76bdd000b74dd7021b52330271bbee62b7c150b7641"
ARTIFACTS_SHA = "9fbb76440d6b2bc2486ecfebf086ad8e34631b52c4dadcb9b9d8b72ab1e59c26"
SPLIT_SHA = "13505b030abe7126f1b64aa25b4de6ab8dbdb65674816b91ebe00f10c1cbe6a0"
CONTRACT = {
    "version": 1, "dataset": DATASET, "configuration": "3d_fullres", "fold": 0,
    "epochs": 10, "train_iterations_per_epoch": 250, "validation_iterations_per_epoch": 50,
    "patch_size": [128, 128, 128], "batch_size": 2, "trainer": "nnUNetTrainerPilotSmoke10",
    "preparation_sha256": PREPARATION_SHA, "artifacts_sha256": ARTIFACTS_SHA,
    "split_sha256": SPLIT_SHA, "seed": 20261121, "torch_compile": False,
    "runtime": "azureml:msd-brain-runtime:1",
}

def run_settings(recovery_attempt=None):
    if recovery_attempt is None:
        return {"run_id": RUN_ID, "attempt_number": ATTEMPT_NUMBER, "job_name": JOB_NAME,
                "contract": CONTRACT}
    if type(recovery_attempt) is not int or recovery_attempt not in (1, 2):
        raise IntegrityError("Only recovery attempts 001 and 002 are authorized.")
    return {
        "run_id": "pilot-recovery-001", "attempt_number": recovery_attempt,
        "job_name": f"msd-pilot-recovery-{recovery_attempt:03}",
        "contract": {**CONTRACT, "run_id": "pilot-recovery-001"},
    }


def validate_recovery_evidence(evidence, epoch):
    if not isinstance(evidence, dict):
        raise IntegrityError("Recovery completion evidence is missing.")
    hashes, metrics = evidence.get("state_hashes"), evidence.get("epoch_metrics")
    if (not isinstance(hashes, dict) or set(hashes) != {"full", "optimizer", "scheduler"}
            or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
                   for value in hashes.values())
            or not isinstance(metrics, dict) or type(metrics.get("epoch")) is not int
            or metrics["epoch"] != epoch):
        raise IntegrityError("Recovery completion evidence lacks valid state hashes or epoch metrics.")


def acceptance(rows, initial_hash, final_hash, checkpoint_reloaded):
    complete = [row["epoch"] for row in rows] == list(range(1, 11))
    finite = bool(rows) and all(
        math.isfinite(row[key]) for row in rows for key in ("train_loss", "validation_loss")
    )
    decreased = complete and finite and rows[-1]["train_loss"] < rows[0]["train_loss"]
    changed = initial_hash != final_hash
    return {
        "passed": complete and finite and decreased and changed and checkpoint_reloaded,
        "ten_epochs": complete, "all_epoch_losses_finite": finite,
        "epoch_10_training_loss_lower_than_epoch_1": decreased, "weights_changed": changed,
        "checkpoint_reloaded": checkpoint_reloaded,
        "validation_trend_and_pseudo_dice_informational_only": True,
    }


class IterationTiming:
    def __init__(self):
        self.seen = {"train": 0, "validation": 0}
        self.new_epoch()

    def new_epoch(self):
        self.elapsed = {"train": [], "validation": []}
        self.warm = {"train": [], "validation": []}

    def add(self, phase, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise IntegrityError("Iteration timing must be positive and finite.")
        self.elapsed[phase].append(seconds)
        if self.seen[phase] >= 5:
            self.warm[phase].append(seconds)
        self.seen[phase] += 1

    def summary(self, phase):
        warm = self.warm[phase]
        return {
            "iterations": len(self.elapsed[phase]), "warm_iterations": len(warm),
            "warm_mean_seconds": statistics.mean(warm) if warm else None,
            "warm_median_seconds": statistics.median(warm) if warm else None,
            "warm_p95_seconds": float(np.percentile(warm, 95)) if warm else None,
            "warm_seconds_per_iteration": list(warm),
            "total_iteration_seconds": sum(self.elapsed[phase]),
        }


class CheckpointStore:
    def __init__(self, container, sleep=time.sleep, retry_errors=(OSError,),
                 run_id=RUN_ID, attempt_number=ATTEMPT_NUMBER, contract=CONTRACT):
        expected = run_settings(attempt_number if run_id == "pilot-recovery-001" else None)
        if (run_id != expected["run_id"] or attempt_number != expected["attempt_number"]
                or contract != expected["contract"]):
            raise IntegrityError("Checkpoint store is outside the approved run/attempt scope.")
        self.container, self.sleep, self.retry_errors = container, sleep, retry_errors
        self.attempt_id = uuid4().hex
        self.run_id, self.attempt_number, self.contract = run_id, attempt_number, contract
        self.output_prefix = f"runs/{run_id}/"

    def names(self, suffix):
        return {row.name for row in self.container.list_blobs(name_starts_with=self.output_prefix + suffix)}

    def remote_digest(self, name, destination=None):
        digest, size = hashlib.sha256(), 0
        for chunk in self.container.download_blob(name, max_concurrency=1).chunks():
            digest.update(chunk)
            size += len(chunk)
            if destination is not None:
                destination.write(chunk)
        return size, digest.hexdigest()

    def manifests(self, contract):
        rows = []
        for name in sorted(self.names("manifests/")):
            match = re.fullmatch(re.escape(self.output_prefix) + r"manifests/(epoch-(\d{3})|final)\.json", name)
            if not match:
                raise IntegrityError("Unrecognized object in checkpoint manifest directory.")
            row = json.loads(self.container.download_blob(name).readall())
            required = {"epoch", "contract", "checkpoint", "checkpoint_bytes", "checkpoint_sha256", "final"}
            if not isinstance(row, dict) or not required <= row.keys():
                raise IntegrityError("Incomplete checkpoint completion manifest.")
            epoch, digest = row["epoch"], row["checkpoint_sha256"]
            if (row["contract"] != contract or type(epoch) is not int or not 1 <= epoch <= 10
                    or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                    or type(row["checkpoint_bytes"]) is not int or row["checkpoint_bytes"] <= 0
                    or type(row["final"]) is not bool
                    or row["final"] != (match[1] == "final")
                    or (row["final"] and epoch != 10)
                    or (not row["final"] and epoch != int(match[2]))):
                raise IntegrityError("Checkpoint is incompatible with the frozen smoke contract.")
            stem = "final" if row["final"] else f"epoch-{epoch:03}"
            expected = self.output_prefix + f"checkpoints/{stem}-{digest}.pth"
            if row["checkpoint"] != expected:
                raise IntegrityError("Checkpoint path is outside the exact content-addressed run scope.")
            if self.run_id == "pilot-recovery-001":
                validate_recovery_evidence(row, epoch)
                if type(row.get("attempt_number")) is not int or row["attempt_number"] not in (1, 2):
                    raise IntegrityError("Recovery completion manifest lacks state or epoch evidence.")
            rows.append((name, row))
        return rows

    def latest(self, contract, scratch):
        rows = self.manifests(contract)
        if not rows:
            return None
        _, row = max(rows, key=lambda pair: (pair[1]["epoch"], pair[1]["final"]))
        path = scratch / "resume.pth"
        with path.open("wb") as target:
            descriptor = self.remote_digest(row["checkpoint"], target)
        if descriptor != (row["checkpoint_bytes"], row["checkpoint_sha256"]):
            raise IntegrityError("Remote resume checkpoint failed its full-stream SHA-256 verification.")
        return {"manifest": row, "path": path}

    def publish(self, path, epoch, contract, final=False, evidence=None):
        if (type(epoch) is not int or not 1 <= epoch <= 10 or type(final) is not bool
                or (final and epoch != 10) or contract != self.contract):
            raise IntegrityError("Publication is outside the approved ten-epoch smoke contract.")
        recovery = self.run_id == "pilot-recovery-001"
        if recovery and (not isinstance(evidence, dict) or set(evidence) != {"state_hashes", "epoch_metrics"}):
            raise IntegrityError("Recovery publication requires checkpoint state and epoch evidence.")
        if recovery:
            validate_recovery_evidence(evidence, epoch)
        size, digest = local_digest(path)
        stem = "final" if final else f"epoch-{epoch:03}"
        checkpoint = self.output_prefix + f"checkpoints/{stem}-{digest}.pth"
        manifest_name = self.output_prefix + f"manifests/{stem}.json"
        row = {
            "epoch": epoch, "contract": contract, "checkpoint": checkpoint,
            "checkpoint_bytes": size, "checkpoint_sha256": digest, "final": final,
        }
        if recovery:
            row.update(json.loads(json_bytes(evidence)))
            row["attempt_number"] = self.attempt_number
        body = json_bytes(row)
        started = time.perf_counter()
        for attempt in range(1, 5):
            try:
                if checkpoint not in self.names("checkpoints/"):
                    with path.open("rb") as source:
                        self.container.upload_blob(checkpoint, source, length=size, overwrite=False,
                                                   max_concurrency=1)
                if self.remote_digest(checkpoint) != (size, digest):
                    raise IntegrityError("Uploaded checkpoint SHA-256 does not match local bytes.")
                if manifest_name in self.names("manifests/"):
                    if self.container.download_blob(manifest_name).readall() != body:
                        raise IntegrityError("A different complete checkpoint already exists for this epoch.")
                else:
                    self.container.upload_blob(manifest_name, body, overwrite=False)
                if self.container.download_blob(manifest_name).readall() != body:
                    raise IntegrityError("Checkpoint completion manifest readback differs.")
                break
            except self.retry_errors as error:
                print(json.dumps({"event": "checkpoint_upload_error", "attempt": attempt,
                                  "epoch": epoch, "error": str(error)}), flush=True)
                if attempt == 4:
                    raise
                self.sleep(2 ** attempt)
        uploaded_seconds = time.perf_counter() - started
        # Delete only admitted, complete epoch pairs, after a newer verified pair exists.
        pairs = [(name, item) for name, item in self.manifests(contract) if not item["final"]]
        for name, item in sorted(pairs, key=lambda pair: pair[1]["epoch"])[:-2]:
            if self.remote_digest(item["checkpoint"]) != (item["checkpoint_bytes"], item["checkpoint_sha256"]):
                raise IntegrityError("Refusing retention deletion of a corrupt checkpoint pair.")
            self.container.delete_blob(name)
            self.container.delete_blob(item["checkpoint"])
        return {**row, "upload_attempts": attempt, "upload_seconds": uploaded_seconds,
                "upload_includes_remote_sha256_readback": True}

    def write_json(self, relative, value):
        if relative != "smoke_report.json":
            raise IntegrityError("Unapproved report output path.")
        self.container.upload_blob(self.output_prefix + relative, json_bytes(value), overwrite=True)

    def write_system_snapshot(self, value):
        legacy = self.output_prefix + "system_before.json"
        if legacy in self.names("system_before.json"):
            original = self.container.download_blob(legacy).readall()
            archived = self.output_prefix + "attempt-001/system_before.json"
            if archived in self.names("attempt-001/"):
                if self.container.download_blob(archived).readall() != original:
                    raise IntegrityError("Attempt-1 system snapshot archive differs; refusing overwrite.")
            else:
                self.container.upload_blob(archived, original, overwrite=False)
        relative = f"attempt-{self.attempt_number:03}/system_before-{self.attempt_id}.json"
        self.container.upload_blob(self.output_prefix + relative, json_bytes(value), overwrite=False)
        return relative

    def read_events(self):
        name = self.output_prefix + "attempts.jsonl"
        if name not in self.names("attempts.jsonl"):
            return []
        rows = [json.loads(line) for line in self.container.download_blob(name).readall().splitlines()]
        if self.run_id == "pilot-recovery-001" and any(
            row.get("run_id") != self.run_id or row.get("attempt_number") not in (1, 2)
            or row.get("job") != f"msd-pilot-recovery-{row['attempt_number']:03}"
            for row in rows
        ):
            raise IntegrityError("Recovery ledger contains an unauthorized run or attempt.")
        return rows

    def reconcile_epochs(self, checkpoint_rows, manifest):
        events = [row for row in self.read_events() if row["event"] == "epoch_complete"]
        epochs = [row["epoch"] for row in events]
        completed = manifest["epoch"]
        if (len(set(epochs)) != len(epochs) or epochs not in
                (list(range(1, completed)), list(range(1, completed + 1)))
                or [row["epoch"] for row in checkpoint_rows] != list(range(1, completed + 1))):
            raise IntegrityError("Recovery epoch history is missing, duplicated or ahead of its checkpoint.")
        by_epoch = {row["epoch"]: row for row in events}
        result = []
        for saved in checkpoint_rows:
            epoch = saved["epoch"]
            if epoch not in by_epoch:
                metrics = manifest["epoch_metrics"]
                if any(metrics.get(key) != value for key, value in saved.items()
                       if key not in {"checkpoint_upload", "checkpoint_write_seconds"}):
                    raise IntegrityError("Completion-manifest metrics differ from the checkpoint.")
                recovered = {**metrics, "checkpoint_upload": {
                    **{key: value for key, value in manifest.items() if key != "epoch_metrics"},
                    "upload_seconds": None, "upload_attempts": None,
                    "timing_unavailable_reason": "Canceled after manifest commit but before ledger event",
                }, "reconciled_after_cancel": True, "checkpoint_origin_attempt": manifest["attempt_number"]}
                self.event("epoch_complete", **recovered)
                by_epoch[epoch] = recovered
            actual = by_epoch[epoch]
            if any(actual.get(key) != value for key, value in saved.items()
                   if key not in {"checkpoint_upload", "checkpoint_write_seconds"}):
                raise IntegrityError("Recovery checkpoint and epoch ledger disagree.")
            result.append({key: value for key, value in actual.items()
                           if key not in {"observed_utc", "job", "run_id", "attempt_number", "attempt", "event"}})
        return result

    def event(self, event, **fields):
        from azure.core import MatchConditions

        name = self.output_prefix + "attempts.jsonl"
        row = {"observed_utc": datetime.now(timezone.utc).isoformat(),
               "job": os.environ.get("AZUREML_RUN_ID", "local-unset"),
               "run_id": self.run_id, "attempt_number": self.attempt_number,
               "attempt": self.attempt_id, "event": event, **fields}
        line = json_bytes(row).decode().replace("\n", "") + "\n"
        blob = self.container.get_blob_client(name)
        if name in self.names("attempts.jsonl"):
            download = blob.download_blob()
            body = download.readall() + line.encode()
            blob.upload_blob(body, overwrite=True, etag=download.properties.etag,
                             match_condition=MatchConditions.IfNotModified)
        else:
            blob.upload_blob(line.encode(), overwrite=False)
        print(json.dumps(row, allow_nan=False), flush=True)


def verify_prepared(root):
    report_path, artifacts_path = root / "preparation_report.json", root / "artifact_manifest.json"
    base = root.joinpath(*PREFIX.rstrip("/").split("/"))
    report = json.loads(report_path.read_bytes())
    case = report["folds"][0]["train"][0]
    plans, description = verify_inputs(
        base / "nnUNetPlans_3d_fullres" / (case + ".npz"),
        base / "nnUNetPlans.json", base / "dataset.json", report_path, artifacts_path,
        PREPARATION_SHA, ARTIFACTS_SHA, case,
    )
    if plan_geometry(plans, description) != ((128, 128, 128), 2):
        raise IntegrityError("Smoke requires the frozen 128-cubed/batch-2 plan.")
    if (local_digest(base / "splits_final.json")[1] != SPLIT_SHA
            or json.loads((base / "splits_final.json").read_bytes()) != report["folds"]):
        raise IntegrityError("Fold 0 differs from the frozen 16/4 split.")
    rows = json.loads(artifacts_path.read_bytes())["files"]
    for row in rows:
        relative = PurePosixPath(row["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in row["path"]:
            raise IntegrityError("Prepared inventory contains an unsafe path.")
        if local_digest(root.joinpath(*relative.parts)) != (row["bytes"], row["sha256"]):
            raise IntegrityError("Prepared artifact failed full bytes/SHA-256 verification.")
    keys = set(report["folds"][0]["train"] + report["folds"][0]["val"])
    folder = base / "nnUNetPlans_3d_fullres"
    for extension in (".npz", ".pkl"):
        if {path.stem for path in folder.glob("*" + extension)} != keys:
            raise IntegrityError("Prepared cases are not exactly the frozen 20.")
    return plans, description, base


def tree_hash(value):
    import torch

    digest = hashlib.sha256()

    def visit(item):
        digest.update(type(item).__name__.encode())
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str(item.dtype).encode())
            digest.update(str(item.shape).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def checkpoint_state_hashes(checkpoint):
    return {
        "full": tree_hash({
            "weights": checkpoint["network_weights"], "optimizer": checkpoint["optimizer_state"],
            "scaler": checkpoint["grad_scaler_state"], "scheduler": checkpoint["lr_scheduler_state"],
            "current_epoch": checkpoint["current_epoch"], "logging": checkpoint["logging"],
            "_best_ema": checkpoint["_best_ema"],
        }),
        "optimizer": tree_hash(checkpoint["optimizer_state"]),
        "scheduler": tree_hash(checkpoint["lr_scheduler_state"]),
    }


def make_trainer_class(contract=CONTRACT):
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    class nnUNetTrainerPilotSmoke10(nnUNetTrainer):
        def configure_optimizers(self):
            from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
            from torch.optim.lr_scheduler import _LRScheduler

            class PilotPolyLRScheduler(PolyLRScheduler):
                def __init__(self, optimizer, initial_lr, max_steps):
                    self.optimizer = optimizer
                    self.initial_lr = initial_lr
                    self.max_steps = max_steps
                    self.exponent = 0.9
                    self.ctr = 0
                    # Preserve nnU-Net's step() but omit the verbose argument removed by Torch 2.7.
                    _LRScheduler.__init__(self, optimizer, last_epoch=-1)

            optimizer = torch.optim.SGD(
                self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                momentum=0.99, nesterov=True,
            )
            return optimizer, PilotPolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)

        @staticmethod
        def build_network_architecture(architecture_class_name, arch_init_kwargs,
                                       arch_init_kwargs_req_import, num_input_channels,
                                       num_output_channels, enable_deep_supervision=True):
            return nnUNetTrainer.build_network_architecture(
                architecture_class_name,
                {**arch_init_kwargs, "deep_supervision": enable_deep_supervision},
                arch_init_kwargs_req_import, num_input_channels, num_output_channels,
                enable_deep_supervision,
            )

        def do_split(self):
            actual = super().do_split()
            expected = self.smoke_folds[0]
            if self.fold != 0 or list(actual[0]) != expected["train"] or list(actual[1]) != expected["val"]:
                raise IntegrityError("Trainer attempted to change the frozen fold 0 split.")
            return actual

        def save_checkpoint(self, filename):
            started = time.perf_counter()
            checkpoint = {
                "network_weights": self.network.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "grad_scaler_state": self.grad_scaler.state_dict() if self.grad_scaler else None,
                "lr_scheduler_state": self.lr_scheduler.state_dict(),
                "logging": self.logger.get_checkpoint(), "_best_ema": self._best_ema,
                "current_epoch": self.current_epoch + 1, "init_args": self.my_init_kwargs,
                "trainer_name": self.__class__.__name__,
                "inference_allowed_mirroring_axes": self.inference_allowed_mirroring_axes,
                "pilot": {"contract": contract, "trainer_change": TRAINER_CHANGE,
                          "initial_weights_sha256": self.initial_weights_hash,
                          "epochs": self.smoke_rows},
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                        "numpy": np.random.get_state(), "random": random.getstate()},
            }
            if contract.get("run_id") == "pilot-recovery-001":
                checkpoint["pilot"]["state_hashes"] = checkpoint_state_hashes(checkpoint)
            with open(filename, "wb") as target:
                torch.save(checkpoint, target)
                target.flush()
                os.fsync(target.fileno())
            self.last_write_seconds = time.perf_counter() - started

        def load_checkpoint(self, filename):
            # Only called after full SHA-256 verification of this run's own checkpoint.
            checkpoint = torch.load(str(filename), map_location="cpu", weights_only=False)
            pilot = checkpoint["pilot"]
            if (pilot["contract"] != contract or checkpoint["trainer_name"] != contract["trainer"]
                    or not 1 <= checkpoint["current_epoch"] <= 10
                    or [row["epoch"] for row in pilot["epochs"]]
                    != list(range(1, checkpoint["current_epoch"] + 1))):
                raise IntegrityError("Checkpoint payload is incompatible with the approved smoke run.")
            recovery = contract.get("run_id") == "pilot-recovery-001"
            if recovery and pilot.get("state_hashes") != checkpoint_state_hashes(checkpoint):
                raise IntegrityError("Recovery checkpoint's serialized training-state hashes differ.")
            if not self.was_initialized:
                self.initialize()
            self.network.load_state_dict(checkpoint["network_weights"], strict=True)
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
            self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state"])
            scaler_state = checkpoint["grad_scaler_state"]
            if self.grad_scaler is None:
                if scaler_state is not None:
                    raise IntegrityError("Cannot restore CUDA scaler state into a CPU training checkpoint.")
            else:
                if scaler_state is None:
                    raise IntegrityError("CUDA training checkpoint is missing scaler state.")
                self.grad_scaler.load_state_dict(scaler_state)
            self.logger.load_checkpoint(checkpoint["logging"])
            self._best_ema = checkpoint["_best_ema"]
            self.current_epoch = checkpoint["current_epoch"]
            self.inference_allowed_mirroring_axes = checkpoint["inference_allowed_mirroring_axes"]
            self.initial_weights_hash = pilot["initial_weights_sha256"]
            self.smoke_rows = pilot["epochs"]
            torch.set_rng_state(checkpoint["rng"]["torch"])
            torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
            np.random.set_state(checkpoint["rng"]["numpy"])
            random.setstate(checkpoint["rng"]["random"])
            if recovery:
                self.resume_state_proof = {"expected": pilot["state_hashes"], "actual": self.training_hashes()}
                if self.resume_state_proof["expected"] != self.resume_state_proof["actual"]:
                    raise IntegrityError("Optimizer, scheduler or full training state was not restored exactly.")

        def training_state_hash(self):
            return tree_hash({
                "weights": self.network.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scaler": self.grad_scaler.state_dict() if self.grad_scaler is not None else None,
                "scheduler": self.lr_scheduler.state_dict(),
                "current_epoch": self.current_epoch, "logging": self.logger.get_checkpoint(),
                "_best_ema": self._best_ema,
            })

        def training_hashes(self):
            return {"full": self.training_state_hash(), "optimizer": tree_hash(self.optimizer.state_dict()),
                    "scheduler": tree_hash(self.lr_scheduler.state_dict())}

        def run_training(self):
            self.on_train_start()
            timer = IterationTiming()
            for epoch in range(self.current_epoch, self.num_epochs):
                timer.new_epoch()
                self.on_epoch_start()
                self.on_train_epoch_start()
                train_outputs = []
                for _ in range(self.num_iterations_per_epoch):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    result = self.train_step(next(self.dataloader_train))
                    torch.cuda.synchronize()
                    timer.add("train", time.perf_counter() - started)
                    if not np.isfinite(result["loss"]).all():
                        raise IntegrityError("Nonfinite training iteration loss.")
                    train_outputs.append(result)
                self.on_train_epoch_end(train_outputs)
                with torch.no_grad():
                    self.on_validation_epoch_start()
                    val_outputs = []
                    for _ in range(self.num_val_iterations_per_epoch):
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                        result = self.validation_step(next(self.dataloader_val))
                        torch.cuda.synchronize()
                        timer.add("validation", time.perf_counter() - started)
                        if not np.isfinite(result["loss"]).all():
                            raise IntegrityError("Nonfinite validation iteration loss.")
                        val_outputs.append(result)
                    self.on_validation_epoch_end(val_outputs)
                log = self.logger.my_fantastic_logging
                dice = log["mean_fg_dice"][-1]
                per_class = log["dice_per_class_or_region"][-1]
                row = {
                    "epoch": epoch + 1, "train_loss": float(log["train_losses"][-1]),
                    "validation_loss": float(log["val_losses"][-1]),
                    "pseudo_dice": float(dice) if math.isfinite(dice) else None,
                    "pseudo_dice_per_class": [float(x) if math.isfinite(x) else None for x in per_class],
                    "train_timing": timer.summary("train"), "validation_timing": timer.summary("validation"),
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
                self.smoke_rows.append(row)
                self.on_epoch_end()
                checkpoint = Path(self.output_folder) / "pilot_epoch.pth"
                # nnU-Net serializes current_epoch + 1; on_epoch_end already incremented it.
                self.current_epoch -= 1
                try:
                    self.save_checkpoint(checkpoint)
                finally:
                    self.current_epoch += 1
                row["checkpoint_write_seconds"] = self.last_write_seconds
                evidence = ({"state_hashes": self.training_hashes(), "epoch_metrics": row}
                            if contract.get("run_id") == "pilot-recovery-001" else None)
                publication = self.store.publish(checkpoint, epoch + 1, contract, evidence=evidence)
                row["checkpoint_upload"] = publication
                self.store.event("epoch_complete", **row)
            self.on_train_end()

    return nnUNetTrainerPilotSmoke10


def run_smoke(args):
    import torch
    from azure.core.exceptions import AzureError
    from azure.identity import ManagedIdentityCredential
    from azure.storage.blob import BlobServiceClient

    settings = run_settings(getattr(args, "recovery_attempt", None))
    contract = settings["contract"]
    recovery = settings["run_id"] == "pilot-recovery-001"
    versions = check_runtime()
    if os.environ.get("AZUREML_RUN_ID") != settings["job_name"]:
        raise IntegrityError("The Azure job identity does not match the explicitly approved attempt.")
    plans, description, prepared_base = verify_prepared(args.prepared)
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "T4" not in torch.cuda.get_device_properties(0).name):
        raise IntegrityError("Exactly one approved CUDA T4 is required.")
    credential = ManagedIdentityCredential()
    service = BlobServiceClient(
        "https://stmsdbrainpilotcc01.blob.core.windows.net", credential=credential,
        retry_total=0, retry_connect=0, retry_read=0, retry_status=0,
        connection_timeout=30, read_timeout=60,
    )
    store = CheckpointStore(
        service.get_container_client("outputs"), retry_errors=(OSError, AzureError),
        run_id=settings["run_id"], attempt_number=settings["attempt_number"], contract=contract,
    )
    store.event("started", contract=contract, runtime_packages=versions, trainer_change=TRAINER_CHANGE)
    try:
        with tempfile.TemporaryDirectory(prefix="msd-smoke-") as directory:
            scratch = Path(directory)
            preprocessed = scratch / "preprocessed"
            shutil.copytree(prepared_base, preprocessed / DATASET)
            os.environ["nnUNet_preprocessed"] = str(preprocessed)
            os.environ["nnUNet_results"] = str(scratch / "results")
            os.environ["nnUNet_raw"] = str(scratch / "unused_raw")
            os.environ["nnUNet_compile"] = "false"
            os.environ["nnUNet_n_proc_DA"] = "2"
            torch.set_num_threads(2)
            torch.backends.cudnn.benchmark = False
            torch.manual_seed(CONTRACT["seed"])
            torch.cuda.manual_seed_all(CONTRACT["seed"])
            np.random.seed(CONTRACT["seed"])
            random.seed(CONTRACT["seed"])
            trainer_class = make_trainer_class(contract)
            folds = json.loads((prepared_base / "splits_final.json").read_bytes())

            def create():
                trainer = trainer_class(plans, "3d_fullres", 0, description, device=torch.device("cuda"))
                trainer.num_epochs, trainer.save_every = 10, 1
                trainer.num_iterations_per_epoch, trainer.num_val_iterations_per_epoch = 250, 50
                trainer.smoke_folds, trainer.store, trainer.smoke_rows = folds, store, []
                trainer.initialize()
                trainer.initial_weights_hash = tree_hash(dict(trainer.network.named_parameters()))
                return trainer

            initial_system = system_report(scratch)
            system_snapshot_path = store.write_system_snapshot(initial_system)
            trainer = create()
            resume = store.latest(contract, scratch)
            if recovery:
                starts = [row for row in store.read_events() if row["event"] == "started"]
                if ([row["attempt_number"] for row in starts] != list(range(1, settings["attempt_number"] + 1))
                        or (settings["attempt_number"] == 1 and resume is not None)
                        or (settings["attempt_number"] == 2 and
                            (resume is None or not 1 <= resume["manifest"]["epoch"] < 10))):
                    raise IntegrityError("Recovery requires exactly one fresh attempt followed by one incomplete-run resume.")
            resume_proof = None
            if resume:
                trainer.load_checkpoint(resume["path"])
                if trainer.current_epoch != resume["manifest"]["epoch"]:
                    raise IntegrityError("Checkpoint payload epoch differs from its manifest.")
                if recovery:
                    resume_proof = trainer.resume_state_proof
                    if resume["manifest"]["state_hashes"] != resume_proof["actual"]:
                        raise IntegrityError("Restored state differs from the last complete manifest.")
                    trainer.smoke_rows = store.reconcile_epochs(trainer.smoke_rows, resume["manifest"])
                    store.event("resume_restored", epoch=trainer.current_epoch,
                                checkpoint=resume["manifest"]["checkpoint"], **resume_proof)
            resumed_epoch = trainer.current_epoch
            store.event("training_start", resume_from_epoch=resumed_epoch,
                        resume_bitwise_reproducibility_claimed=False)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            if resumed_epoch < 10:
                trainer.run_training()
            elapsed = time.perf_counter() - started
            training_peak_allocated = torch.cuda.max_memory_allocated()
            training_peak_reserved = torch.cuda.max_memory_reserved()
            final = (Path(trainer.output_folder) / "checkpoint_final.pth"
                     if resumed_epoch < 10 else resume["path"])
            final_evidence = ({"state_hashes": trainer.training_hashes(), "epoch_metrics": trainer.smoke_rows[-1]}
                              if recovery else None)
            final_publication = store.publish(final, 10, contract, final=True, evidence=final_evidence)
            downloaded = store.latest(contract, scratch)
            expected_state = trainer.training_state_hash()
            final_weights = tree_hash(dict(trainer.network.named_parameters()))
            reloaded = create()
            reloaded.load_checkpoint(downloaded["path"])
            restored_state = reloaded.training_state_hash()
            reload_ok = (expected_state == restored_state and reloaded.current_epoch == 10
                         and final_weights == tree_hash(dict(reloaded.network.named_parameters())))
            result = acceptance(trainer.smoke_rows, trainer.initial_weights_hash, final_weights, reload_ok)
            report = {
                "status": "passed" if result["passed"] else "failed", "acceptance": result,
                "contract": contract, "runtime_packages": versions, "trainer_change": TRAINER_CHANGE,
                "run_id": settings["run_id"], "attempt_number": settings["attempt_number"],
                "system_snapshot_path": system_snapshot_path, "epochs": trainer.smoke_rows,
                "initial_weights_sha256": trainer.initial_weights_hash, "final_weights_sha256": final_weights,
                "training_state_sha256": expected_state, "reloaded_training_state_sha256": restored_state,
                "reloaded_epoch": reloaded.current_epoch, "resumed_from_epoch": resumed_epoch,
                "resume_state_proof": resume_proof,
                "training_elapsed_seconds": elapsed, "final_checkpoint": final_publication,
                "peak_training_cuda_allocated_bytes": training_peak_allocated,
                "peak_training_cuda_reserved_bytes": training_peak_reserved,
                "timing_scope": "CUDA-synchronized next(batch), transfer, forward/loss, "
                                "backward and optimizer for train; next(batch), transfer and forward/loss "
                                "for validation. First five iterations per phase per attempt excluded from warm stats.",
                "resume_semantics": "Epoch-boundary model/optimizer/scaler/scheduler/logger and main-process RNG. "
                                    "Augmentation worker RNG is not restored; not bitwise replay.",
                "checkpoint_retention": "Latest two complete epoch pairs plus final pair. "
                                        "Storage soft-delete may retain deleted bytes for seven days.",
                "clinical_claim": "Research smoke only; pseudo-Dice is patch-based, not clinical or full-volume accuracy.",
                "recovery_test_performed": recovery, "additional_job_authorized": False,
            }
            store.write_json("smoke_report.json", report)
            args.report.mkdir(parents=True, exist_ok=True)
            (args.report / "smoke_report.json").write_bytes(json_bytes(report))
            store.event("finished", acceptance=result)
            if not result["passed"]:
                raise IntegrityError("Smoke acceptance failed; see persisted report. No automatic retry.")
            return report
    except Exception as error:
        print(json.dumps({"event": "smoke_failed", "type": type(error).__name__, "error": str(error)}), flush=True)
        store.event("failed", error_type=type(error).__name__, message=str(error))
        raise
    finally:
        service.close()
        credential.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--recovery-attempt", type=int, choices=(1, 2))
    run_smoke(parser.parse_args())


if __name__ == "__main__":
    main()
