import argparse
import json
import uuid
from pathlib import Path


def workspace_config(subscription, owner):
    subscription = str(uuid.UUID(subscription))
    base = f"/subscriptions/{subscription}/resourceGroups/rg-msd-brain-pilot/providers/"
    return {
        "$schema": "https://azuremlschemas.azureedge.net/latest/workspace.schema.json",
        "name": "mlw-msdbrain-pilot-cc-01",
        "location": "canadacentral",
        "display_name": "MSD Brain MRI pilot",
        "description": "Research-only MSD Task01 segmentation pilot; public data",
        "resource_group": "rg-msd-brain-pilot",
        "storage_account": base + "Microsoft.Storage/storageAccounts/stmsdbrainmlwpilotcc01",
        "key_vault": base + "Microsoft.KeyVault/vaults/kv-msdbrain-pilot-cc-01",
        "application_insights": base + "Microsoft.Insights/components/appi-msdbrain-pilot-cc-01",
        "container_registry": base + "Microsoft.ContainerRegistry/registries/crmsdbrainpilotcc01",
        "public_network_access": "Enabled",
        "hbi_workspace": False,
        "system_datastores_auth_mode": "identity",
        "identity": {"type": "system_assigned"},
        "managed_network": {"isolation_mode": "disabled"},
        "allow_roleassignment_on_rg": False,
        "tags": {
            "project": "msd-brain-poc", "environment": "pilot", "owner": owner,
            "costCentre": "TR06", "dataClassification": "public-research",
            "dataSource": "msd-task01", "gate": "B0", "expiryDate": "2027-02-14",
            "component": "workspace",
        },
    }


def datastore_config(filesystem):
    if filesystem not in ("dev", "outputs"):
        raise ValueError("Only dev and outputs may be registered in this workspace.")
    return {
        "$schema": "https://azuremlschemas.azureedge.net/latest/azureDataLakeGen2.schema.json",
        "name": "msd_" + filesystem,
        "type": "azure_data_lake_gen2",
        "account_name": "stmsdbrainpilotcc01",
        "filesystem": filesystem,
        "description": "Development-only data" if filesystem == "dev" else "Run outputs and checkpoints",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subscription", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configs = {"workspace": workspace_config(args.subscription, args.owner)}
    configs.update({"msd_" + name: datastore_config(name) for name in ("dev", "outputs")})
    for name, config in configs.items():
        target = args.output_dir / (name + ".yml")
        if target.exists():
            raise RuntimeError("Runtime configuration exists; no automatic replacement.")
        target.write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
