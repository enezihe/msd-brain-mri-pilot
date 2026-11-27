import argparse
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from azure.identity import AzureCliCredential

from transfer import cli_json


TARGETS = {
    "TotalLowPriorityCores": 24,
    "Standard NCASv3_T4 Family": 8,
    "standardNCADSA100v4Family": 24,
    "standardDDSv5Family": 8,
    "TotalDedicatedCores": 40,
}


def request_body(entry, target):
    properties = entry["properties"]
    name = properties["name"]["value"]
    if TARGETS.get(name) != target:
        raise ValueError("Quota family or limit is outside approved scope.")
    if not properties.get("isQuotaApplicable"):
        raise ValueError("This quota requires support; do not submit a self-service PUT.")
    if properties["unit"] != "Count":
        raise ValueError("Unexpected quota unit.")
    return {"properties": {
        "name": {"value": name},
        "limit": {"limitObjectType": "LimitValue", "value": target},
        "resourceType": "lowPriority" if name == "TotalLowPriorityCores" else "dedicated",
        "unit": properties["unit"],
    }}


def response_record(name, target, status, headers, body):
    headers = {key.lower(): value for key, value in headers.items()}
    location = headers.get("location")
    parsed = urlparse(location or "")
    match = re.search(r"/(?:quotaRequests|operationsStatus)/([^/]+)/?$", parsed.path, re.IGNORECASE)
    request_id = match[1] if (
        match and parsed.scheme == "https" and parsed.netloc == "management.azure.com"
    ) else None
    accepted = status in (200, 202)
    return {
        "quota": name, "requested_limit": target, "http_status": status,
        "status": ("submitted" if request_id else "accepted_untracked") if accepted else "rejected",
        "quota_request_id": request_id if accepted else None,
        "http_request_id": headers.get("x-ms-request-id"),
        "error_code": body.get("error", {}).get("code"),
        "utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    args = parser.parse_args()
    identity = cli_json(["account", "show"])
    if identity["name"] != "2025-Project" or identity["user"]["name"].casefold() != args.owner.casefold():
        raise RuntimeError("Azure identity/subscription differs from approved scope.")
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    record_path = args.evidence_dir / "quota_requests.json"
    if record_path.exists() or (args.evidence_dir / "quota_attempts.jsonl").exists():
        raise RuntimeError("Quota evidence already exists; no automatic resubmission.")
    credential = AzureCliCredential(subscription=identity["id"], process_timeout=60)
    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + credential.get_token("https://management.azure.com/.default").token
    base = (
        "https://management.azure.com/subscriptions/" + identity["id"]
        + "/providers/Microsoft.MachineLearningServices/locations/canadacentral/providers/Microsoft.Quota"
    )
    response = session.get(base + "/quotas?api-version=2025-09-01", timeout=(20, 120))
    response.raise_for_status()
    entries = response.json()["value"]
    records = []
    for name, target in TARGETS.items():
        matching = [entry for entry in entries if entry["properties"]["name"]["value"] == name
                    and entry["properties"]["limit"]["value"] >= 0]
        if len(matching) != 1:
            raise RuntimeError("Expected exactly one applicable regional quota entry: " + name)
        entry = matching[0]
        if entry["properties"]["limit"]["value"] >= target:
            record = {"quota": name, "requested_limit": target, "status": "already_sufficient"}
        elif not entry["properties"]["isQuotaApplicable"]:
            record = {"quota": name, "requested_limit": target, "status": "requires_support",
                      "quota_request_id": None}
        else:
            body = request_body(entry, target)
            client_id = str(uuid.uuid4())
            attempt = {"quota": name, "client_request_id": client_id, "body": body}
            with (args.evidence_dir / "quota_attempts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(attempt) + "\n")
            response = session.put(
                base + "/quotas/" + quote(name, safe="") + "?api-version=2025-09-01",
                json=body, headers={"x-ms-client-request-id": client_id}, timeout=(20, 120),
                allow_redirects=False,
            )
            response_body = response.json() if response.content else {}
            record = response_record(name, target, response.status_code, response.headers, response_body)
            evidence = {"record": record, "headers": {
                key: value for key, value in response.headers.items()
                if key.lower() in ("location", "retry-after", "x-ms-request-id")
            }, "body": response_body}
            (args.evidence_dir / (str(len(records)) + "_quota_response.json")).write_text(
                json.dumps(evidence, indent=2), encoding="utf-8"
            )
        records.append(record)
        summary = {"region": "canadacentral", "requests": records, "new_compute_created": False}
        record_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)
    if any(record["status"] not in ("submitted", "already_sufficient") for record in records):
        raise SystemExit("Quota stage incomplete; support action required before dependency creation.")


if __name__ == "__main__":
    main()
