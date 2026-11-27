import gzip
import hashlib
import json
import math
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from jsonschema import Draft202012Validator

from split_pilot import DATA_CONTRACT
from transfer import local_digest


SPATIAL_SHAPE = tuple(DATA_CONTRACT["shape"][:3])
RESULT_SCHEMA = json.loads((Path(__file__).parent / "schemas" / "prediction-result.schema.json").read_text())
Draft202012Validator.check_schema(RESULT_SCHEMA)
RESULT_VALIDATOR = Draft202012Validator(RESULT_SCHEMA)


class ContractError(ValueError):
    pass


def load_nifti(path):
    try:
        image = nib.load(path)
        voxels = np.asanyarray(image.dataobj)
    except (OSError, EOFError, ValueError, nib.filebasedimages.ImageFileError) as error:
        raise ContractError(f"Unreadable NIfTI {Path(path).name}: {error}") from error
    return image, voxels


def validate_affine(affine):
    affine = np.asarray(affine)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1], rtol=0, atol=1e-6)):
        raise ContractError("Invalid spatial affine.")
    determinant = abs(float(np.linalg.det(affine[:3, :3])))
    if not math.isfinite(determinant) or determinant <= 0:
        raise ContractError("Singular or nonfinite voxel geometry.")
    return determinant


def validate_geometry(image):
    validate_affine(image.affine)
    if (image.header.get_xyzt_units()[0] != "mm"
            or nib.aff2axcodes(image.affine) != ("R", "A", "S")
            or not np.allclose(nib.affines.voxel_sizes(image.affine), [1, 1, 1],
                               rtol=0, atol=1e-6)):
        raise ContractError("Task01 requires 1 mm RAS geometry with explicit millimetre units.")
    for form, code in (image.get_qform(coded=True), image.get_sform(coded=True)):
        if not code or not np.allclose(form, image.affine, rtol=0, atol=1e-6):
            raise ContractError("Missing or inconsistent qform/sform geometry.")


def validate_labels(labels):
    if labels.ndim != 3 or labels.dtype != np.uint8:
        raise ContractError("Mask must be a three-dimensional uint8 label map.")
    if not np.isin(labels, [0, 1, 2, 3]).all():
        raise ContractError("Invalid Task01 label; allowed values are 0, 1, 2, 3 (ET=3).")


def validate_pair(image, voxels, mask, labels, spatial_shape=SPATIAL_SHAPE):
    if (voxels.shape != tuple(spatial_shape) + (4,)
            or voxels.dtype != np.float32 or not np.isfinite(voxels).all()):
        raise ContractError("Image must have the expected spatial shape and four finite float32 channels.")
    validate_geometry(image)
    validate_geometry(mask)
    validate_labels(labels)
    if (labels.shape != tuple(spatial_shape)
            or not np.allclose(mask.affine, image.affine, rtol=0, atol=1e-6)):
        raise ContractError("Mask is not on the original image grid; no implicit resampling is allowed.")


def write_nifti_exclusive(image, path):
    with path.open("xb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as compressed:
            image.to_file_map({"image": nib.FileHolder(fileobj=compressed)})


def convert_case(image_path, mask_path, output, spatial_shape=SPATIAL_SHAPE):
    image_path, mask_path, output = Path(image_path), Path(mask_path), Path(output)
    case_id = image_path.name.removesuffix(".nii.gz")
    if not re.fullmatch(r"BRATS_\d{3}", case_id):
        raise ContractError("Invalid case filename.")
    image, voxels = load_nifti(image_path)
    mask, labels = load_nifti(mask_path)
    validate_pair(image, voxels, mask, labels, spatial_shape)
    paths = [output / "imagesTr" / f"{case_id}_{index:04}.nii.gz" for index in range(4)]
    paths.append(output / "labelsTr" / f"{case_id}.nii.gz")
    if any(path.exists() for path in paths):
        raise FileExistsError("Converted case already exists; no overwrite.")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths[:4]):
        channel = nib.Nifti1Image(voxels[..., index], image.affine, header=image.header.copy())
        write_nifti_exclusive(channel, path)
        reopened, actual = load_nifti(path)
        validate_geometry(reopened)
        if (not np.array_equal(actual, voxels[..., index])
                or not np.array_equal(reopened.affine, image.affine)
                or actual.dtype != np.float32):
            raise ContractError("Converted channel differs from the original voxels or affine.")
    write_nifti_exclusive(mask, paths[-1])
    reopened, actual = load_nifti(paths[-1])
    validate_geometry(reopened)
    if (not np.array_equal(actual, labels) or not np.array_equal(reopened.affine, mask.affine)
            or actual.dtype != np.uint8):
        raise ContractError("Converted mask differs from the original labels or affine.")
    return paths


def region_volumes(labels, affine):
    validate_labels(labels)
    voxel_ml = validate_affine(affine) / 1000
    return {
        region: int(np.count_nonzero(np.isin(labels, values))) * voxel_ml
        for region, values in DATA_CONTRACT["regions"].items()
    }


def failure_result(case_id, error, status="failed", elapsed_seconds=0.0, source_sha256=None):
    report = {
        "schema_version": "1", "case_id": case_id, "status": status, "error": error,
        "volumes_ml": None, "source_image_sha256": source_sha256,
        "mask_sha256": None, "mask_file_sha256": None,
        "mask_hash_kind": "uint8-c-order-voxels",
        "timings": {"total_seconds": elapsed_seconds},
    }
    validate_result(report)
    return report


def evaluate_mask(case_id, image_path, mask_path, spatial_shape=SPATIAL_SHAPE):
    start = time.perf_counter()
    source_sha = None
    try:
        image, voxels = load_nifti(image_path)
        mask, labels = load_nifti(mask_path)
        validate_pair(image, voxels, mask, labels, spatial_shape)
        try:
            source_sha = local_digest(Path(image_path))[1]
            mask_file_sha = local_digest(Path(mask_path))[1]
        except OSError as error:
            raise ContractError(f"Unable to hash source/mask files: {error}") from error
        report = {
            "schema_version": "1", "case_id": case_id, "status": "success", "error": None,
            "volumes_ml": region_volumes(labels, image.affine),
            "source_image_sha256": source_sha,
            "mask_sha256": hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest(),
            "mask_file_sha256": mask_file_sha, "mask_hash_kind": "uint8-c-order-voxels",
            "timings": {"total_seconds": time.perf_counter() - start},
        }
    except ContractError as error:
        return failure_result(case_id, str(error), elapsed_seconds=time.perf_counter() - start,
                              source_sha256=source_sha)
    validate_result(report)
    return report


def validate_result(report):
    try:
        json.dumps(report, allow_nan=False)
    except ValueError as error:
        raise ContractError("Result contains nonfinite JSON values.") from error
    RESULT_VALIDATOR.validate(report)
    if report["status"] == "success":
        volumes = report["volumes_ml"]
        if not 0 <= volumes["ET"] <= volumes["TC"] <= volumes["WT"]:
            raise ContractError("Result violates ET <= TC <= WT.")
