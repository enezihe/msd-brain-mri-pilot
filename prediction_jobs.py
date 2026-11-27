import argparse
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

from prediction import MODEL, VALIDATION_IMAGES, write_json_exclusive
from probe_watch import ACTIVE, TERMINAL, ArmClient, WatchPolicy, utcnow


MODES = {"predict", "dice", "replay"}
DEV = "azureml://datastores/msd_dev/paths/task01/release-v1/split-v1/pilot-20/"
OUTPUTS = "azureml://datastores/msd_outputs/paths/"
STAGING = "inputs/pilot-prediction-001/"
CHECKPOINT = "runs/pilot-smoke-001/checkpoints/final-" + MODEL["checkpoint_sha256"] + ".pth"
PREPARED = "prepared/pilot-prepare-002/"


def build_definition(mode, contract_sha256):
    if mode not in MODES or not re.fullmatch("[a-f0-9]{64}", contract_sha256):
        raise ValueError("Only the three approved jobs and a concrete contract SHA-256 are admitted.")
    inputs = {}

    def add(name, path):
        inputs[name] = {"type": "uri_file", "mode": "download", "path": path}

    add("contract", OUTPUTS + STAGING + mode + ".json")
    command = (
        "/opt/mri-runtime/bin/python prediction.py " + ("dice" if mode == "dice" else "gpu")
        + " --contract '${{inputs.contract}}' --contract-sha256 " + contract_sha256
        + " --output '${{outputs.result}}'"
    )
    cases = sorted(VALIDATION_IMAGES) if mode != "replay" else ["BRATS_029"]
    if mode == "dice":
        for case_id in cases:
            suffix = case_id[-3:]
            add("reference_" + suffix, DEV + "labelsTr/" + case_id + ".nii.gz")
            add("prediction_" + suffix, OUTPUTS + "runs/pilot-predict-001/masks/" + case_id + ".nii.gz")
            command += " --reference '" + case_id + "=${{inputs.reference_" + suffix + "}}'"
            command += " --prediction '" + case_id + "=${{inputs.prediction_" + suffix + "}}'"
    else:
        for case_id in cases:
            suffix = case_id[-3:]
            add("image_" + suffix, DEV + "imagesTr/" + case_id + ".nii.gz")
            command += " --image '" + case_id + "=${{inputs.image_" + suffix + "}}'"
        for name, relative in (
            ("checkpoint", CHECKPOINT),
            ("plans", PREPARED + "nnUNet_preprocessed/Dataset501_BrainTumourDev/nnUNetPlans.json"),
            ("dataset", PREPARED + "nnUNet_raw/Dataset501_BrainTumourDev/dataset.json"),
            ("fold", PREPARED + "nnUNet_preprocessed/Dataset501_BrainTumourDev/splits_final.json"),
        ):
            add(name, OUTPUTS + relative)
            command += " --" + name + " '${{inputs." + name + "}}'"
        if mode == "predict":
            add("fixture", OUTPUTS + STAGING + "fixture-three-channel.nii.gz")
            command += " --fixture '${{inputs.fixture}}'"
    return {
        "$schema": "https://azuremlschemas.azureedge.net/latest/commandJob.schema.json",
        "type": "command", "name": f"msd-pilot-{mode}-001", "display_name": "MSD isolated " + mode,
        "experiment_name": "msd-brain-pilot", "code": str(Path(__file__).resolve().parent),
        "command": command, "compute": "azureml:" + ("cpu-dev" if mode == "dice" else "gpu-spot"),
        "environment": "azureml:msd-brain-runtime:1", "identity": {"type": "managed"},
        "resources": {"instance_count": 1, "shm_size": "2g"}, "limits": {"timeout": 3600},
        "inputs": inputs,
        "outputs": {"result": {
            "type": "uri_folder", "mode": "upload", "path": OUTPUTS + f"runs/pilot-{mode}-001/"}},
        "environment_variables": {
            "CUDA_VISIBLE_DEVICES": "" if mode == "dice" else "0",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "2", "MKL_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "nnUNet_compile": "false",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        },
        "tags": {
            "gate": "B2", "project": "msd-brain-poc", "environment": "pilot", "costCentre": "TR06",
            "dataClassification": "public-research", "dataSource": "msd-task01",
            "expiryDate": "2027-02-14", "run_id": f"pilot-{mode}-001",
        },
    }


def monitor(evidence, mode):
    if mode not in MODES:
        raise ValueError("Monitor scope is limited to the three approved jobs.")
    submission = json.loads((evidence / (mode + "_submission_confirmation.json")).read_bytes())
    compute_name = "cpu-dev" if mode == "dice" else "gpu-spot"
    job_name = f"msd-pilot-{mode}-001"
    if (submission["name"] != job_name or submission["compute"] != "azureml:" + compute_name
            or submission["timeout_seconds"] != 3600):
        raise ValueError("The accepted job does not match its approved bounds.")
    policy = WatchPolicy(
        datetime.fromisoformat(submission["accepted_utc"].replace("Z", "+00:00")),
        queue_window_seconds=3600 if mode == "dice" else 43200)
    api = ArmClient(submission["subscription"], job=job_name)
    with (evidence / (mode + "_polls.jsonl")).open("x", encoding="utf-8", buffering=1) as log:
        def record(event, **fields):
            row = {"observed_utc": utcnow().isoformat(), "event": event, "job": job_name, **fields}
            line = json.dumps(row, allow_nan=False)
            log.write(line + "\n")
            print(line, flush=True)

        cancel_requested = False
        try:
            while True:
                now = utcnow()
                job = api.job()
                status = job["properties"]["status"]
                compute = api.compute(compute_name)
                action = policy.observe(now, status, compute["currentNodeCount"], compute["targetNodeCount"])
                record("poll", job_status=status, compute=compute_name, compute_readback=compute,
                       status_message=job["properties"].get("statusMessage"),
                       job_error=job["properties"].get("error"), decision=action)
                if action == "terminal":
                    break
                if action.startswith("cancel_"):
                    receipt = api.cancel()
                    cancel_requested = True
                    record("cancel_requested", reason=action, receipt=receipt)
                    deadline = utcnow() + timedelta(minutes=5)
                    while True:
                        job = api.job()
                        status = job["properties"]["status"]
                        record("cancel_status", job_status=status)
                        if status in TERMINAL:
                            break
                        if utcnow() >= deadline:
                            raise RuntimeError("Cancellation has not become terminal within five minutes.")
                        time.sleep(15)
                    break
                next_poll = now + timedelta(minutes=10)
                if policy.zero_target_since:
                    next_poll = min(next_poll, policy.zero_target_since + timedelta(minutes=30))
                if policy.first_running_since:
                    next_poll = min(next_poll, policy.first_running_since + timedelta(seconds=3600))
                elif status not in {"Running", "Finalizing"}:
                    next_poll = min(next_poll, policy.submitted_at + timedelta(seconds=policy.queue_window_seconds))
                time.sleep(max(0, (next_poll - utcnow()).total_seconds()))
            write_json_exclusive(evidence / (mode + "_terminal_arm.json"), job)
            deadline = utcnow() + timedelta(minutes=15)
            while True:
                counts = {name: api.compute(name) for name in ("cpu-dev", "gpu-spot")}
                record("post_job_nodes", computes=counts)
                if all(row["currentNodeCount"] == row["targetNodeCount"] == 0 for row in counts.values()):
                    break
                if utcnow() >= deadline:
                    raise RuntimeError("Both clusters have not returned to zero within fifteen minutes.")
                time.sleep(30)
            outcome = {
                "observed_utc": utcnow().isoformat(), "job": job_name, "terminal_status": status,
                "cancel_requested": cancel_requested, "both_clusters_zero": True, "computes": counts,
                "result_verification_pending": True, "automatic_retry": False,
            }
            write_json_exclusive(evidence / (mode + "_monitor_outcome.json"), outcome)
            record("monitor_finished", **{key: value for key, value in outcome.items() if key != "job"})
            return 0 if status == "Completed" else 2
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            record("monitor_error", error_type=type(error).__name__, message=str(error))
            if not cancel_requested:
                try:
                    if api.job()["properties"]["status"] in ACTIVE:
                        record("fail_closed_cancel_requested", receipt=api.cancel())
                except (OSError, ValueError, KeyError, RuntimeError) as cancel_error:
                    record("fail_closed_cancel_failed", message=str(cancel_error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--mode", choices=sorted(MODES), required=True)
    args = parser.parse_args()
    raise SystemExit(monitor(args.evidence, args.mode))
