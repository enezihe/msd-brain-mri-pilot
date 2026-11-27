import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mri_contract import ContractError, convert_case
from split_pilot import DATA_CONTRACT, json_bytes
from transfer import IntegrityError, local_digest


DATASET = "Dataset501_BrainTumourDev"
CONFIGURATION = "3d_fullres"
PACKAGES = {
    "torch": "2.7.1+cu118", "nnunetv2": "2.5.1", "numpy": "1.26.4",
    "nibabel": "5.3.2", "SimpleITK": "2.4.0", "mlflow": "2.22.0",
    "azureml-mlflow": "1.60.0", "jsonschema": "4.25.1",
}


def verify_pilot(data, expected_sha):
    data = data.resolve()
    body = (data / "pilot_manifest.json").read_bytes()
    if hashlib.sha256(body).hexdigest() != expected_sha:
        raise IntegrityError("Frozen pilot manifest SHA-256 mismatch.")
    manifest = json.loads(body)
    if (data / "pilot_manifest.json.sha256").read_text().strip() != expected_sha:
        raise IntegrityError("Pilot manifest sidecar mismatch.")
    contract_bytes = (data / "data_contract.json").read_bytes()
    if (contract_bytes != json_bytes(DATA_CONTRACT)
            or (data / "data_contract.json.sha256").read_text().strip()
            != hashlib.sha256(contract_bytes).hexdigest()):
        raise IntegrityError("Task01 data contract changed.")
    cases = manifest["cases"]
    if (len(cases) != 20 or len({row["case_id"] for row in cases}) != 20
            or Counter(row["partition"] for row in cases) != {"train": 16, "dev_validation": 4}):
        raise IntegrityError("Pilot must contain exactly 16 unique train and 4 validation cases.")
    expected_paths = {"pilot_manifest.json", "pilot_manifest.json.sha256",
                      "data_contract.json", "data_contract.json.sha256"}
    for row in cases:
        case_id = row["case_id"]
        if not re.fullmatch(r"BRATS_\d{3}", case_id) or not 1 <= int(case_id[-3:]) <= 484:
            raise IntegrityError("Challenge-test or invalid case ID is not admitted.")
        for kind, folder in (("image", "imagesTr"), ("mask", "labelsTr")):
            descriptor = row[kind]
            relative = f"{folder}/{case_id}.nii.gz"
            if descriptor["relative_path"] != relative:
                raise IntegrityError("Source path differs from the admitted labelled case.")
            path = data.joinpath(*relative.split("/"))
            if (not path.resolve().is_relative_to(data)
                    or local_digest(path) != (descriptor["bytes"], descriptor["sha256"])):
                raise IntegrityError(f"Source bytes/hash mismatch: {relative}")
            expected_paths.add(relative)
    actual_paths = {path.relative_to(data).as_posix() for path in data.rglob("*") if path.is_file()}
    if actual_paths != expected_paths:
        raise IntegrityError("Unexpected or missing pilot files; no unadmitted data is allowed.")
    return manifest


def check_runtime():
    actual = {name: importlib.metadata.version(name) for name in PACKAGES}
    if actual != PACKAGES:
        raise IntegrityError(f"Runtime package versions differ from the approved lock: {actual}")
    if sys.version_info[:2] != (3, 10):
        raise IntegrityError("Pinned runtime requires Python 3.10.")
    return actual


def write_json(path, value):
    path.write_bytes(json_bytes(value))


def dataset_json(count):
    return {
        "name": DATASET, "file_ending": ".nii.gz", "numTraining": count,
        "channel_names": {str(index): channel for index, channel in enumerate(DATA_CONTRACT["channels"])},
        "labels": {"background": 0, "edema": 1, "non_enhancing_tumour": 2, "enhancing_tumour": 3},
    }


def run_planner(raw, preprocessed):
    executable = Path(sys.executable).with_name("nnUNetv2_plan_and_preprocess")
    subprocess.run([
        str(executable), "-d", "501", "-c", CONFIGURATION,
        "--verify_dataset_integrity", "-npfp", "1", "-np", "1", "--verbose",
    ], check=True, timeout=9600)


def preprocess_validation(cases, raw, preprocessed, description, plans):
    import torch
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    torch.set_num_threads(2)
    manager = PlansManager(plans)
    configuration = manager.get_configuration(CONFIGURATION)
    processor = configuration.preprocessor_class(verbose=True)
    destination = preprocessed / configuration.data_identifier
    for row in cases:
        case_id = row["case_id"]
        images = [str(raw / "imagesTr" / f"{case_id}_{index:04}.nii.gz") for index in range(4)]
        label = raw / "labelsTr" / f"{case_id}.nii.gz"
        processor.run_case_save(str(destination / case_id), images, str(label),
                                manager, configuration, description)
        target = preprocessed / "gt_segmentations" / label.name
        if target.exists():
            raise FileExistsError("Validation ground truth already exists in preparation output.")
        shutil.copyfile(label, target)
        print(f"Preprocessed validation case with frozen training-only plans: {case_id}", flush=True)


def verify_preprocessed(preprocessed, cases, data_identifier):
    destination = preprocessed / data_identifier
    expected = {row["case_id"] for row in cases}
    for suffix in (".npz", ".pkl"):
        if {path.stem for path in destination.glob("*" + suffix)} != expected:
            raise IntegrityError("Preprocessed case membership differs from the pilot manifest.")
    if {p.name.removesuffix(".nii.gz") for p in (preprocessed / "gt_segmentations").glob("*.nii.gz")} != expected:
        raise IntegrityError("Ground-truth output membership differs from the pilot manifest.")
    for case_id in sorted(expected):
        with np.load(destination / (case_id + ".npz"), allow_pickle=False) as archive:
            data, segmentation = archive["data"], archive["seg"]
            if (data.ndim != 4 or data.shape[0] != 4
                    or segmentation.shape != (1,) + data.shape[1:]
                    or not np.isfinite(data).all()
                    or not np.isin(segmentation, [-1, 0, 1, 2, 3]).all()):
                raise IntegrityError("Invalid preprocessed channels, geometry, intensity or labels.")


def memory_metrics():
    if sys.platform != "linux":
        return {"available": False, "reason": "Linux job RSS metric; unavailable on local Windows test host"}
    import resource

    return {
        "available": True,
        "max_single_process_rss_mib": max(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        ) / 1024,
        "scope": "Maximum single-process RSS, not concurrent total-node RAM",
    }


def prepare(data, output, expected_sha):
    start = time.perf_counter()
    manifest = verify_pilot(data, expected_sha)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Preparation output is not empty; no overwrite or implicit rerun.")
    versions = check_runtime()
    output.mkdir(parents=True, exist_ok=True)
    disk_start = shutil.disk_usage(output).free
    raw = output / "nnUNet_raw" / DATASET
    preprocessed = output / "nnUNet_preprocessed" / DATASET
    provenance = output / "provenance"
    provenance.mkdir()
    raw.mkdir(parents=True)
    write_json(provenance / "pilot_manifest.json", manifest)
    os.environ.update({
        "nnUNet_raw": str(raw.parent.resolve()),
        "nnUNet_preprocessed": str(preprocessed.parent.resolve()),
        "nnUNet_results": str((output / "nnUNet_results").resolve()),
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "2", "CUDA_VISIBLE_DEVICES": "",
    })
    train = sorted((r for r in manifest["cases"] if r["partition"] == "train"),
                   key=lambda row: row["case_id"])
    validation = sorted((r for r in manifest["cases"] if r["partition"] == "dev_validation"),
                        key=lambda row: row["case_id"])
    for row in train:
        convert_case(data.joinpath(*row["image"]["relative_path"].split("/")),
                     data.joinpath(*row["mask"]["relative_path"].split("/")), raw)
        print(f"Converted and reopened training case: {row['case_id']}", flush=True)
    training_description = dataset_json(16)
    write_json(raw / "dataset.json", training_description)
    write_json(provenance / "planning_dataset.json", training_description)
    run_planner(raw, preprocessed)
    planning_paths = [preprocessed / "dataset_fingerprint.json", preprocessed / "nnUNetPlans.json"]
    planning_hashes = {path.name: local_digest(path)[1] for path in planning_paths}
    plans = json.loads(planning_paths[1].read_text())
    configuration = plans["configurations"][CONFIGURATION]
    if configuration["normalization_schemes"] != ["ZScoreNormalization"] * 4:
        raise IntegrityError("Expected the pinned per-case MRI z-score normalization for all four channels.")
    for row in validation:
        convert_case(data.joinpath(*row["image"]["relative_path"].split("/")),
                     data.joinpath(*row["mask"]["relative_path"].split("/")), raw)
        print(f"Converted and reopened validation case: {row['case_id']}", flush=True)
    description = dataset_json(20)
    write_json(raw / "dataset.json", description)
    preprocess_validation(validation, raw, preprocessed, description, plans)
    if any(local_digest(path)[1] != planning_hashes[path.name] for path in planning_paths):
        raise IntegrityError("Planning artifacts changed during validation preprocessing.")
    write_json(preprocessed / "dataset.json", description)
    folds = [{"train": [row["case_id"] for row in train],
              "val": [row["case_id"] for row in validation]}]
    write_json(preprocessed / "splits_final.json", folds)
    verify_preprocessed(preprocessed, manifest["cases"], configuration["data_identifier"])
    files = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            size, digest = local_digest(path)
            files.append({"path": path.relative_to(output).as_posix(), "bytes": size, "sha256": digest})
    write_json(output / "artifact_manifest.json", {
        "input_manifest_sha256": expected_sha,
        "excludes": ["artifact_manifest.json", "preparation_report.json"], "files": files,
    })
    report = {
        "status": "success", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_packages": versions, "input_manifest_sha256": expected_sha,
        "dataset": DATASET, "configuration": CONFIGURATION,
        "fingerprint_cases": len(train), "validation_cases": len(validation),
        "preprocessed_cases": len(manifest["cases"]), "planning_hashes": planning_hashes,
        "plans_unchanged_after_validation": True, "folds": folds,
        "elapsed_seconds": time.perf_counter() - start, "memory": memory_metrics(),
        "disk_free_start_bytes": disk_start, "disk_free_end_bytes": shutil.disk_usage(output).free,
        "artifact_files": len(files), "artifact_bytes": sum(row["bytes"] for row in files),
        "gpu_used": False, "claim": "CPU pipeline preparation only; no training or accuracy result",
    }
    write_json(output / "preparation_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    try:
        prepare(args.data, args.output, args.manifest_sha256)
    except (IntegrityError, ContractError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
