import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cpu_prepare import DATASET, check_runtime, dataset_json, memory_metrics
from split_pilot import json_bytes
from transfer import IntegrityError, local_digest


PILOT_MANIFEST_SHA256 = "4d8e79117ec79c8e25e502fc2acaf3a23da55fae87f002db4610fba2db54a5fc"
PREFIX = f"nnUNet_preprocessed/{DATASET}/"


def plan_geometry(plans, description):
    if description != dataset_json(20):
        raise IntegrityError("Probe dataset must preserve the prepared four-channel Task01 contract.")
    configuration = plans["configurations"]["3d_fullres"]
    patch, batch = configuration["patch_size"], configuration["batch_size"]
    if (len(patch) != 3 or any(type(value) is not int or value <= 0 for value in patch)
            or type(batch) is not int or batch <= 0
            or configuration["data_identifier"] != "nnUNetPlans_3d_fullres"):
        raise IntegrityError("Invalid planned patch/batch size; no automatic reduction is allowed.")
    return tuple(patch), batch


def make_batch(data, patch_size, batch_size):
    if (data.ndim != 4 or data.shape[0] != 4 or not np.isfinite(data).all()
            or len(patch_size) != 3 or any(value <= 0 for value in patch_size)
            or batch_size <= 0):
        raise IntegrityError("Invalid preprocessed image or probe dimensions.")
    patch = np.zeros((4,) + tuple(patch_size), dtype=np.float32)
    source, target = [slice(None)], [slice(None)]
    for available, wanted in zip(data.shape[1:], patch_size):
        length = min(available, wanted)
        source.append(slice((available - length) // 2, (available - length) // 2 + length))
        target.append(slice((wanted - length) // 2, (wanted - length) // 2 + length))
    patch[tuple(target)] = data[tuple(source)]
    return np.repeat(patch[None], batch_size, axis=0)


def verify_inputs(case, plans_path, dataset_path, preparation_path, artifacts_path,
                  expected_preparation_sha, expected_artifacts_sha, case_id):
    if (local_digest(preparation_path)[1] != expected_preparation_sha
            or local_digest(artifacts_path)[1] != expected_artifacts_sha):
        raise IntegrityError("Prepared provenance hash mismatch.")
    preparation = json.loads(preparation_path.read_bytes())
    if (preparation["status"] != "success" or preparation["dataset"] != DATASET
            or preparation["configuration"] != "3d_fullres"
            or preparation["input_manifest_sha256"] != PILOT_MANIFEST_SHA256
            or preparation["fingerprint_cases"] != 16 or preparation["preprocessed_cases"] != 20
            or preparation["plans_unchanged_after_validation"] is not True):
        raise IntegrityError("CPU preparation has not passed the frozen pilot contract.")
    folds = preparation["folds"]
    if (len(folds) != 1 or len(folds[0]["train"]) != 16 or len(folds[0]["val"]) != 4
            or len(set(folds[0]["train"]) | set(folds[0]["val"])) != 20
            or case_id not in folds[0]["train"]):
        raise IntegrityError("Probe must use one admitted prepared training case, never the holdout.")
    plans = json.loads(plans_path.read_bytes())
    description = json.loads(dataset_path.read_bytes())
    plan_geometry(plans, description)
    rows = json.loads(artifacts_path.read_bytes())["files"]
    inventory = {row["path"]: row for row in rows}
    if len(inventory) != len(rows):
        raise IntegrityError("Duplicate prepared artifact paths.")
    for path, relative in (
        (case, "nnUNetPlans_3d_fullres/" + case_id + ".npz"),
        (plans_path, "nnUNetPlans.json"), (dataset_path, "dataset.json"),
    ):
        descriptor = inventory[PREFIX + relative]
        if local_digest(path) != (descriptor["bytes"], descriptor["sha256"]):
            raise IntegrityError("Prepared input bytes/hash mismatch.")
    if local_digest(plans_path)[1] != preparation["planning_hashes"]["nnUNetPlans.json"]:
        raise IntegrityError("Plans differ from the frozen training-only planning hash.")
    return plans, description


def system_report(output):
    df = subprocess.run(["df", "-hT"], capture_output=True, text=True, check=True, timeout=30)
    nvidia = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True, timeout=30)
    query = subprocess.run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ], capture_output=True, text=True, check=True, timeout=30)
    paths = {tempfile.gettempdir(), "/mnt", str(output.resolve())}
    disks = {}
    for path in sorted(paths):
        usage = shutil.disk_usage(path)
        disks[path] = {"total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free}
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
            meminfo[name + "_kib"] = int(value.strip().split()[0])
    cgroup = {}
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current",
                 "/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                 "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        file = Path(path)
        if file.is_file():
            cgroup[path] = file.read_text().strip()
    return {
        "nvidia_smi": nvidia.stdout, "nvidia_smi_query_mib": query.stdout,
        "df_hT": df.stdout, "container_visible_disks": disks,
        "proc_meminfo": meminfo, "cgroup_memory": cgroup, "process_memory": memory_metrics(),
    }


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def run_probe(args):
    import torch
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    versions = check_runtime()
    plans, description = verify_inputs(
        args.case, args.plans, args.dataset, args.preparation, args.artifacts,
        args.preparation_sha256, args.artifacts_sha256, args.case_id,
    )
    patch_size, batch_size = plan_geometry(plans, description)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Probe output is not empty; no overwrite or implicit rerun.")
    args.output.mkdir(parents=True, exist_ok=True)
    initial = system_report(args.output)
    (args.output / "system_before.json").write_bytes(json_bytes(initial))
    print(initial["nvidia_smi"], flush=True)
    print(initial["df_hT"], flush=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise IntegrityError("Exactly one CUDA GPU is required; no CPU or multi-GPU fallback.")
    properties = torch.cuda.get_device_properties(0)
    if "T4" not in properties.name:
        raise IntegrityError(f"Unapproved GPU model: {properties.name}")
    torch.manual_seed(20261121)
    torch.cuda.manual_seed_all(20261121)
    test = torch.tensor([1.0, 2.0, 3.0], device="cuda").square()
    torch.cuda.synchronize()
    if test.cpu().tolist() != [1.0, 4.0, 9.0]:
        raise IntegrityError("CUDA tensor operation returned incorrect values.")
    with np.load(args.case, allow_pickle=False) as archive:
        batch = make_batch(archive["data"], patch_size, batch_size)
    manager = PlansManager(plans)
    configuration = manager.get_configuration("3d_fullres")
    labels = manager.get_label_manager(description)
    # nnU-Net 2.5.1 copies kwargs before applying its deep-supervision argument.
    architecture_kwargs = {**configuration.network_arch_init_kwargs, "deep_supervision": True}
    model = get_network_from_plans(
        configuration.network_arch_class_name, architecture_kwargs,
        configuration.network_arch_init_kwargs_req_import, 4,
        labels.num_segmentation_heads, allow_init=True, deep_supervision=True,
    )
    original_hash = state_hash(model)
    model = model.to("cuda")
    model.train()
    inputs = torch.from_numpy(batch).to("cuda")
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        predictions = model(inputs)
    if (not isinstance(predictions, (tuple, list)) or len(predictions) < 2
            or tuple(predictions[0].shape) != (batch_size, 4) + patch_size):
        raise IntegrityError("Model did not produce the planned four-head deep-supervision outputs.")
    loss = sum(prediction.float().square().mean() for prediction in predictions) / len(predictions)
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if (not torch.isfinite(loss).item() or not gradients
            or any(not torch.isfinite(gradient).all().item() for gradient in gradients)
            or not any(torch.count_nonzero(gradient).item() for gradient in gradients)):
        raise IntegrityError("Forward/backward produced nonfinite or missing gradients.")
    unchanged = state_hash(model) == original_hash
    if not unchanged:
        raise IntegrityError("Model weights or buffers changed; probe must not update them.")
    report = {
        "status": "success", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_packages": versions, "case_id": args.case_id,
        "preparation_report_sha256": args.preparation_sha256,
        "artifact_manifest_sha256": args.artifacts_sha256,
        "case_sha256": local_digest(args.case)[1], "cuda_available": True,
        "gpu_name": properties.name, "gpu_total_bytes": properties.total_memory, "gpu_device_count": 1,
        "torch_cuda_runtime": torch.version.cuda, "tensor_op_passed": True,
        "configuration": "3d_fullres", "planned_patch_size": list(patch_size),
        "planned_batch_size": batch_size, "actual_input_shape": list(inputs.shape),
        "case_repeated_to_fill_planned_batch": True,
        "crop": "Image-only deterministic center crop and zero pad; no reference mask used",
        "precision": "CUDA float16 autocast; float32 surrogate output loss",
        "deep_supervision": True, "torch_compile": False,
        "network_architecture": configuration.network_arch_class_name,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "forward_calls": 1, "backward_calls": 1, "optimizer_steps": 0,
        "optimizer_created": False, "gradient_tensor_count": len(gradients),
        "gradients_finite": True, "nonzero_gradient_present": True,
        "weights_and_buffers_unchanged": unchanged, "initial_state_sha256": original_hash,
        "forward_backward_seconds": elapsed, "surrogate_loss": float(loss.detach().cpu()),
        "peak_cuda_allocated_bytes": peak_allocated, "peak_cuda_reserved_bytes": peak_reserved,
        "measurement": "First eager model pass after CUDA tensor check; surrogate loss; "
                       "not a training iteration, steady-state throughput or accuracy estimate",
        "before": initial, "after": system_report(args.output),
        "training_performed": False, "checkpoint_written": False,
    }
    (args.output / "probe_report.json").write_bytes(json_bytes(report))
    print(json.dumps({key: value for key, value in report.items() if key not in ("before", "after")}, indent=2),
          flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("case", "plans", "dataset", "preparation", "artifacts", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("case-id", "preparation-sha256", "artifacts-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    run_probe(args)


if __name__ == "__main__":
    main()
