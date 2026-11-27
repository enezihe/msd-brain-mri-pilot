import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone

import nibabel as nib
import numpy as np

from mri_contract import (
    ContractError, SPATIAL_SHAPE, failure_result, load_nifti, region_volumes,
    validate_geometry, validate_labels, validate_pair, validate_result, write_nifti_exclusive,
)
from split_pilot import DATA_CONTRACT, json_bytes
from transfer import IntegrityError, local_digest


MODEL = {
    "run_id": "pilot-smoke-001",
    "checkpoint_sha256": "734e3fc13617ec276dccfc0c52287f6826f370c249cffc906a46d18df4da37b5",
    "plans_sha256": "2506976ced77e5ac37ae9786f04911791e95cd54490d99d7e5542dd422129619",
    "dataset_sha256": "9ea2d504a87ed320f8b2cef9f7ffdfc7af0a254ff4cce3b10a0d85fd1f623eb2",
    "split_sha256": "13505b030abe7126f1b64aa25b4de6ab8dbdb65674816b91ebe00f10c1cbe6a0",
    "runtime_image_digest": "sha256:71775764eac24ae384697e6cc2fa21cbecb95b3f8b055501084ca909013b1126",
    "configuration": "3d_fullres", "fold": 0, "test_time_mirroring": False,
    "tile_step_size": 0.5, "use_gaussian": True, "accumulation_device": "cpu", "deterministic": True,
}
VALIDATION_IMAGES = {
    "BRATS_029": {"bytes": 8562957, "sha256": "c775f4de25599e4468b7018e59adee1ab6ccd3f54ce03702dc60906412c3432c"},
    "BRATS_146": {"bytes": 11100708, "sha256": "f1628f1e7ef18ca0c6cdefb722a761c032e0f230b64d885e5e4fde61d06aecbc"},
    "BRATS_334": {"bytes": 12434284, "sha256": "b28963c603ea09ad1b74bc9acf70c6a5fa3e8a72b30eb876d46ca8e93082906e"},
    "BRATS_455": {"bytes": 9170114, "sha256": "13e52eaee31e9457e85dbaeedb2c98782eca2911f859ec3b0c4cd3a0a6df08d0"},
}
REFERENCE_MASKS = {
    "BRATS_029": {"bytes": 12948, "sha256": "984714f2c4f7b66867d076e8f6f4c59d19244fe2c0c129beac18da90b3028169"},
    "BRATS_146": {"bytes": 24258, "sha256": "cf9a5f82176b6d95b9451a01c7c84cca238ec59550c97fb5fc39720f2883b6be"},
    "BRATS_334": {"bytes": 37240, "sha256": "91909fd6993015d98e6145bd85514ccc89c37979c1148d06f0cc5258f43d9eba"},
    "BRATS_455": {"bytes": 33847, "sha256": "3b488c6835217697ff0c47b286526098e4813b0d02debb03b3f50ea5904ba597"},
}


def write_json_exclusive(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(json_bytes(value))


def verify_file(path, descriptor):
    if local_digest(Path(path)) != (descriptor["bytes"], descriptor["sha256"]):
        raise IntegrityError(f"Input bytes/SHA-256 mismatch: {Path(path).name}")

def valid_descriptor(value):
    return (isinstance(value, dict) and set(value) == {"bytes", "sha256"}
            and type(value["bytes"]) is int and value["bytes"] > 0
            and isinstance(value["sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", value["sha256"]) is not None)


def validate_gpu_contract(contract):
    expected = {"version", "mode", "job_name", "run_id", "model", "cases", "fixture"}
    mode = contract.get("mode")
    if (set(contract) != expected or contract["version"] != 1 or mode not in {"predict", "replay"}
            or contract["job_name"] != f"msd-pilot-{mode}-001"
            or contract["run_id"] != f"pilot-{mode}-001" or contract["model"] != MODEL
            or any(type(contract["model"].get(key)) is not type(value) for key, value in MODEL.items())):
        raise ContractError("GPU contract differs from the approved smoke model/image-only job.")
    admitted = set(VALIDATION_IMAGES) if mode == "predict" else {"BRATS_029"}
    cases = contract["cases"]
    if (not isinstance(cases, list) or len(cases) != len(admitted)
            or {row.get("case_id") for row in cases} != admitted
            or any(set(row) != {"case_id", "image"} or row["image"] != VALIDATION_IMAGES[row["case_id"]]
                   for row in cases)):
        raise ContractError("GPU inputs must be only the frozen validation images, without reference metadata.")
    fixture = contract["fixture"]
    if mode == "replay":
        if fixture is not None:
            raise ContractError("Replay admits exactly one validation image and no fixture.")
    elif (not isinstance(fixture, dict) or set(fixture) != {"case_id", "image"}
          or fixture["case_id"] != "BRATS_999" or not valid_descriptor(fixture["image"])):
        raise ContractError("The prediction job requires one explicitly synthetic broken fixture.")

def validate_dice_contract(contract):
    if (set(contract) != {"version", "mode", "job_name", "run_id", "prediction_run_id", "cases"}
            or type(contract["version"]) is not int or contract["version"] != 1
            or contract["mode"] != "dice" or contract["job_name"] != "msd-pilot-dice-001"
            or contract["run_id"] != "pilot-dice-001" or contract["prediction_run_id"] != "pilot-predict-001"):
        raise ContractError("Dice must be a separate CPU job against the approved prediction run.")
    rows = contract["cases"]
    if (not isinstance(rows, list) or len(rows) != 4
            or any(not isinstance(row, dict) or set(row) != {"case_id", "prediction", "reference"} for row in rows)
            or {row["case_id"] for row in rows} != set(REFERENCE_MASKS)
            or any(row["reference"] != REFERENCE_MASKS[row["case_id"]]
                   or not valid_descriptor(row["prediction"]) for row in rows)):
        raise ContractError("Only the four frozen dev reference masks and their predicted masks are admitted.")


def parse_bindings(values, expected):
    result = {}
    for value in values:
        case_id, separator, filename = value.partition("=")
        if not separator or not filename or case_id not in expected or case_id in result:
            raise ContractError("Missing, duplicate or unadmitted input binding.")
        result[case_id] = Path(filename).resolve()
    if set(result) != set(expected) or len(set(result.values())) != len(result):
        raise ContractError("Inputs must bind each admitted case to a distinct file.")
    return result


def create_broken_fixture(path):
    image = nib.Nifti1Image(np.zeros((7, 9, 11, 3), np.float32), np.eye(4))
    image.header.set_xyzt_units("mm")
    image.set_qform(np.eye(4), 1)
    image.set_sform(np.eye(4), 1)
    write_nifti_exclusive(image, Path(path))
    size, digest = local_digest(Path(path))
    return {"bytes": size, "sha256": digest}


def validate_source(image, voxels, spatial_shape):
    if voxels.ndim != 4 or voxels.shape[-1] != 4:
        raise ContractError("MRI inference requires exactly four channels; no missing-sequence substitution.")
    if voxels.shape[:3] != tuple(spatial_shape) or voxels.dtype != np.float32 or not np.isfinite(voxels).all():
        raise ContractError("MRI spatial shape, float32 intensity type or finite values are invalid.")
    validate_geometry(image)


def synchronize(predictor):
    if predictor.device.type == "cuda":
        import torch

        torch.cuda.synchronize(predictor.device)


def restored_labels(raw):
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.dtype.kind not in ("u", "i") or not np.isin(raw, [0, 1, 2, 3]).all():
        raise ContractError("Restored predictions must contain only integer labels 0/1/2/3.")
    return np.ascontiguousarray(raw.transpose(2, 1, 0), dtype=np.uint8)


def predict_case(case_id, image_path, output, model, predictor_factory,
                 case_kind="validation", spatial_shape=SPATIAL_SHAPE):
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    start = time.perf_counter()
    output, image_path = Path(output), Path(image_path)
    source_sha = local_digest(image_path)[1]
    mask_path = output / "masks" / f"{case_id}.nii.gz"
    created_mask = False
    load_seconds = cold_seconds = warm_seconds = None
    try:
        source, voxels = load_nifti(image_path)
        validate_source(source, voxels, spatial_shape)
        with tempfile.TemporaryDirectory(prefix="msd-predict-channels-") as directory:
            channels = []
            for index in range(4):
                path = Path(directory) / f"{case_id}_{index:04}.nii.gz"
                channel = nib.Nifti1Image(voxels[..., index], source.affine, header=source.header.copy())
                write_nifti_exclusive(channel, path)
                channels.append(str(path))
            data, properties = SimpleITKIO().read_images(channels)
            initialized = time.perf_counter()
            predictor = predictor_factory()
            synchronize(predictor)
            load_seconds = time.perf_counter() - initialized
            predicted = []
            for iteration in range(2):
                synchronize(predictor)
                timed = time.perf_counter()
                raw = predictor.predict_single_npy_array(
                    data.copy(), copy.deepcopy(properties), save_or_return_probabilities=False)
                labels = restored_labels(raw)
                synchronize(predictor)
                seconds = time.perf_counter() - timed
                if iteration == 0:
                    cold_seconds = load_seconds + seconds
                else:
                    warm_seconds = seconds
                if labels.shape != tuple(spatial_shape):
                    raise ContractError("Prediction was not restored to the original source shape.")
                predicted.append(labels)
            if not np.array_equal(*predicted):
                raise ContractError("Cold/warm masks differ under the required deterministic inference settings.")
        labels = predicted[0]
        validate_labels(labels)
        regions = {name: np.isin(labels, values) for name, values in DATA_CONTRACT["regions"].items()}
        if np.any(regions["ET"] & ~regions["TC"]) or np.any(regions["TC"] & ~regions["WT"]):
            raise ContractError("Voxel regions violate ET subset TC subset WT.")
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask = nib.Nifti1Image(labels, source.affine)
        mask.header.set_xyzt_units("mm")
        mask.set_qform(source.affine, int(source.get_qform(coded=True)[1]))
        mask.set_sform(source.affine, int(source.get_sform(coded=True)[1]))
        write_nifti_exclusive(mask, mask_path)
        created_mask = True
        reopened, saved = load_nifti(mask_path)
        validate_pair(source, voxels, reopened, saved, spatial_shape)
        if not np.array_equal(labels, saved):
            raise ContractError("Exported prediction voxels differ from the restored segmentation.")
        result = {
            "schema_version": "1", "case_id": case_id, "status": "success", "error": None,
            "volumes_ml": region_volumes(saved, source.affine), "source_image_sha256": source_sha,
            "mask_sha256": hashlib.sha256(np.ascontiguousarray(saved).tobytes()).hexdigest(),
            "mask_file_sha256": local_digest(mask_path)[1], "mask_hash_kind": "uint8-c-order-voxels",
            "timings": {"total_seconds": time.perf_counter() - start},
            "grid_verification": {
                "source_shape": list(spatial_shape), "mask_shape": list(saved.shape),
                "source_affine": source.affine.tolist(), "mask_affine": reopened.affine.tolist(),
                "shape_verified": True, "affine_verified": True, "region_subset_verified": True,
            },
        }
    except ContractError as error:
        if created_mask:
            mask_path.unlink()
        result = failure_result(
            case_id, str(error), status="abstained" if case_kind == "synthetic_fixture" else "failed",
            elapsed_seconds=time.perf_counter() - start, source_sha256=source_sha)
        result["grid_verification"] = None
        print(json.dumps({"event": "prediction_rejected", "case_id": case_id, "error": str(error)}), flush=True)
    result.update({"model": model, "case_kind": case_kind})
    result["timings"].update({
        "model_load_seconds": load_seconds, "cold_seconds": cold_seconds, "warm_seconds": warm_seconds,
        "cold_scope": "Fresh worker model initialization plus first full preprocess/infer/restore; "
                      "interpreter startup, source hashing and channel conversion excluded.",
        "warm_scope": "Second full preprocess/infer/restore of the same case and model in the same worker.",
    })
    validate_result(result)
    write_json_exclusive(output / "cases" / f"{case_id}.json", result)
    return result


def dice_case(case_id, prediction_path, reference_path, spatial_shape=SPATIAL_SHAPE):
    predicted_image, predicted = load_nifti(prediction_path)
    reference_image, reference = load_nifti(reference_path)
    for image, labels in ((predicted_image, predicted), (reference_image, reference)):
        validate_geometry(image)
        validate_labels(labels)
        if labels.shape != tuple(spatial_shape):
            raise ContractError("Dice masks must be on the original Task01 shape.")
    if not np.allclose(predicted_image.affine, reference_image.affine, rtol=0, atol=1e-6):
        raise ContractError("Dice masks have different affines; no implicit reference resampling.")
    dice, reference_empty, prediction_empty = {}, [], []
    for name, values in DATA_CONTRACT["regions"].items():
        left, right = np.isin(predicted, values), np.isin(reference, values)
        left_count, right_count = int(left.sum()), int(right.sum())
        if not left_count:
            prediction_empty.append(name)
        if not right_count:
            reference_empty.append(name)
        denominator = left_count + right_count
        dice[name] = 1.0 if denominator == 0 else 2 * int(np.count_nonzero(left & right)) / denominator
    return {
        "case_id": case_id, "status": "success", "dice": dice,
        "reference_empty_regions": reference_empty, "prediction_empty_regions": prediction_empty,
        "prediction_file_sha256": local_digest(Path(prediction_path))[1],
        "reference_file_sha256": local_digest(Path(reference_path))[1],
        "source_grid_verified": True, "informational_only": True,
        "empty_region_rules": "Both empty: 1; only one empty: 0.",
    }


def initialize_predictor(checkpoint_path, plans_path, dataset_path, expected=MODEL, device="cuda"):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    for path, key in ((checkpoint_path, "checkpoint_sha256"), (plans_path, "plans_sha256"),
                      (dataset_path, "dataset_sha256")):
        if local_digest(Path(path))[1] != expected[key]:
            raise IntegrityError(f"Approved model metadata SHA-256 mismatch: {Path(path).name}")
    plans, dataset = (json.loads(Path(path).read_bytes()) for path in (plans_path, dataset_path))
    if (dataset["labels"] != {
        "background": 0, "edema": 1, "non_enhancing_tumour": 2, "enhancing_tumour": 3
    } or list(dataset["channel_names"].values()) != DATA_CONTRACT["channels"]):
        raise IntegrityError("Model labels or channel order differ from Task01.")
    os.environ["nnUNet_compile"] = "false"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(2)
    torch.manual_seed(20261121)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if (payload["trainer_name"] != "nnUNetTrainerPilotSmoke10"
            or payload["init_args"]["configuration"] != "3d_fullres" or payload["init_args"]["fold"] != 0):
        raise IntegrityError("Checkpoint is not the approved fold-0 project trainer.")
    manager = PlansManager(plans)
    configuration = manager.get_configuration("3d_fullres")
    architecture = configuration.configuration["architecture"]
    kwargs = {**architecture["arch_kwargs"], "deep_supervision": False}
    network = get_network_from_plans(
        architecture["network_class_name"], kwargs, architecture["_kw_requires_import"],
        4, 4, allow_init=False, deep_supervision=False)
    network.load_state_dict(payload["network_weights"], strict=True)
    target = torch.device(device)
    network.to(target).eval()
    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=False, device=target, verbose=False,
        verbose_preprocessing=False, allow_tqdm=False)
    predictor.manual_initialization(
        network, manager, configuration, [payload["network_weights"]], dataset,
        payload["trainer_name"], payload["inference_allowed_mirroring_axes"])
    return predictor


def admitted_contract(args, *, dice=False):
    body = args.contract.read_bytes()
    if hashlib.sha256(body).hexdigest() != args.contract_sha256:
        raise IntegrityError("Job contract SHA-256 differs from the submitted definition.")
    contract = json.loads(body)
    (validate_dice_contract if dice else validate_gpu_contract)(contract)
    if os.environ.get("AZUREML_RUN_ID") != contract["job_name"]:
        raise ContractError("This command may run only inside its explicitly approved AML job.")
    return contract


def verify_model_inputs(args):
    for path, key, size in (
        (args.checkpoint, "checkpoint_sha256", 249764751),
        (args.plans, "plans_sha256", 11563), (args.dataset, "dataset_sha256", 296),
        (args.fold, "split_sha256", 431),
    ):
        verify_file(path, {"bytes": size, "sha256": MODEL[key]})
    folds = json.loads(args.fold.read_bytes())
    if (len(folds) != 1 or len(folds[0]["train"]) != 16
            or len(set(folds[0]["train"])) != 16 or len(folds[0]["val"]) != 4
            or set(folds[0]["val"]) != set(VALIDATION_IMAGES)
            or set(folds[0]["train"]) & set(folds[0]["val"])):
        raise IntegrityError("Model fold 0 differs from the frozen 16/4 split.")


def run_worker(args):
    contract = admitted_contract(args)
    verify_model_inputs(args)
    if args.case_id == "BRATS_999":
        row, kind = contract["fixture"], "synthetic_fixture"
        if row is None:
            raise ContractError("Replay cannot run a fixture worker.")
    else:
        rows = {row["case_id"]: row for row in contract["cases"]}
        if args.case_id not in rows:
            raise ContractError("Worker case is not an admitted validation image.")
        row, kind = rows[args.case_id], "validation"
    verify_file(args.image, row["image"])
    predict_case(args.case_id, args.image, args.output, MODEL,
                 lambda: initialize_predictor(args.checkpoint, args.plans, args.dataset), case_kind=kind)


def run_gpu(args):
    from cpu_prepare import check_runtime

    started = time.monotonic()
    deadline = started + 3300
    contract = admitted_contract(args)
    verify_model_inputs(args)
    images = parse_bindings(args.image, {row["case_id"] for row in contract["cases"]})
    rows = list(contract["cases"])
    if contract["fixture"] is not None:
        if args.fixture is None:
            raise ContractError("Prediction requires the approved three-channel fixture.")
        rows.insert(0, contract["fixture"])
        images["BRATS_999"] = args.fixture
    elif args.fixture is not None:
        raise ContractError("Replay cannot receive a fixture.")
    for row in rows:
        verify_file(images[row["case_id"]], row["image"])
    packages = check_runtime()
    gpu_query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    if len(gpu_query.splitlines()) != 1 or "T4" not in gpu_query:
        raise IntegrityError("Inference requires exactly one T4 GPU; no hardware fallback.")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("A new prediction/replay output must start empty.")
    reports = []
    for row in rows:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("The bounded inference command exhausted its 55-minute execution window.")
        case_id = row["case_id"]
        command = [
            sys.executable, str(Path(__file__).resolve()), "worker",
            "--contract", str(args.contract), "--contract-sha256", args.contract_sha256,
            "--case-id", case_id, "--image", str(images[case_id]),
            "--checkpoint", str(args.checkpoint), "--plans", str(args.plans),
            "--dataset", str(args.dataset), "--fold", str(args.fold), "--output", str(args.output),
        ]
        subprocess.run(command, check=True, timeout=remaining)
        report = json.loads((args.output / "cases" / f"{case_id}.json").read_bytes())
        validate_result(report)
        if report["source_image_sha256"] != row["image"]["sha256"] or report["model"] != MODEL:
            raise IntegrityError("Worker source/model provenance differs from the admitted inputs.")
        if case_id == "BRATS_999":
            if (report["status"] not in {"failed", "abstained"} or report["volumes_ml"] is not None
                    or report["mask_sha256"] is not None or report["mask_file_sha256"] is not None
                    or report["timings"]["model_load_seconds"] is not None
                    or (args.output / "masks" / f"{case_id}.nii.gz").exists()):
                raise ContractError("The malformed fixture must fail before model loading without a mask.")
        elif report["status"] != "success":
            raise ContractError(f"Validation inference failed for {case_id}; no retry or further cases.")
        else:
            mask = args.output / "masks" / f"{case_id}.nii.gz"
            if local_digest(mask)[1] != report["mask_file_sha256"]:
                raise IntegrityError("Published mask bytes differ from the per-case report.")
        reports.append(report)
        print(json.dumps({"event": "case_complete", "case_id": case_id, "status": report["status"]}), flush=True)
    write_json_exclusive(args.output / "prediction_summary.json", {
        "status": "success", "job": contract["job_name"], "run_id": contract["run_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": args.contract_sha256, "model": MODEL, "runtime_packages": packages,
        "nvidia_smi_query": gpu_query, "elapsed_command_seconds": time.monotonic() - started,
        "fresh_worker_per_case": True, "predictions_per_validation_case": 2,
        "reference_masks_supplied": False, "cases": reports, "research_only": True,
    })


def run_dice(args):
    from cpu_prepare import check_runtime

    contract = admitted_contract(args, dice=True)
    predictions = parse_bindings(args.prediction, set(REFERENCE_MASKS))
    references = parse_bindings(args.reference, set(REFERENCE_MASKS))
    if set(predictions.values()) & set(references.values()):
        raise ContractError("Predicted and reference masks must be distinct inputs.")
    packages = check_runtime()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("A new CPU Dice output must start empty.")
    results = []
    for row in contract["cases"]:
        case_id = row["case_id"]
        verify_file(predictions[case_id], row["prediction"])
        verify_file(references[case_id], row["reference"])
        result = dice_case(case_id, predictions[case_id], references[case_id])
        write_json_exclusive(args.output / "cases" / f"{case_id}.json", result)
        results.append(result)
    write_json_exclusive(args.output / "dice_summary.json", {
        "status": "success", "job": contract["job_name"], "run_id": contract["run_id"],
        "prediction_run_id": contract["prediction_run_id"], "contract_sha256": args.contract_sha256,
        "runtime_packages": packages, "informational_only": True,
        "empty_region_rules": "Both empty: 1; only one empty: 0.",
        "cases": results,
        "mean_dice_including_empty_regions": {
            region: sum(row["dice"][region] for row in results) / 4 for region in ("WT", "TC", "ET")},
        "et_empty_case_reports": [row for row in results if "ET" in row["reference_empty_regions"]],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("gpu", "worker", "dice"):
        command = subparsers.add_parser(name)
        command.add_argument("--contract", type=Path, required=True)
        command.add_argument("--contract-sha256", required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "dice":
            command.add_argument("--prediction", action="append", required=True)
            command.add_argument("--reference", action="append", required=True)
        else:
            for option in ("checkpoint", "plans", "dataset", "fold"):
                command.add_argument("--" + option, type=Path, required=True)
            if name == "gpu":
                command.add_argument("--image", action="append", required=True)
                command.add_argument("--fixture", type=Path)
            else:
                command.add_argument("--case-id", required=True)
                command.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    {"gpu": run_gpu, "worker": run_worker, "dice": run_dice}[args.command](args)


if __name__ == "__main__":
    main()
