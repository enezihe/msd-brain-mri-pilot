import json
import unittest
from pathlib import Path

from workspace_setup import datastore_config, workspace_config


class WorkspaceSetupTests(unittest.TestCase):
    def test_workspace_uses_separate_storage_and_no_group_role_assignments(self):
        config = workspace_config("00000000-0000-0000-0000-000000000001", "fixture@example.invalid")
        self.assertTrue(config["storage_account"].endswith("/stmsdbrainmlwpilotcc01"))
        self.assertNotIn("/stmsdbrainpilotcc01", config["storage_account"])
        self.assertFalse(config["allow_roleassignment_on_rg"])

    def test_unapproved_or_misspelled_filesystems_cannot_be_registered(self):
        for filesystem in ("raw", "sealed", "outputs-backup", ""):
            with self.assertRaises(ValueError):
                datastore_config(filesystem)

    def test_allowed_datastores_have_no_credentials(self):
        for filesystem in ("dev", "outputs"):
            config = datastore_config(filesystem)
            self.assertEqual(config["filesystem"], filesystem)
            self.assertNotIn("credentials", config)

    def test_invalid_subscription_cannot_render_resource_paths(self):
        with self.assertRaises(ValueError):
            workspace_config("<sub>", "fixture@example.invalid")

    def test_new_vault_omits_unsupported_explicit_purge_protection_false(self):
        template = json.loads(
            (Path(__file__).parents[1] / "azureml" / "dependencies.json").read_text()
        )
        vault = next(resource for resource in template["resources"]
                     if resource["type"] == "Microsoft.KeyVault/vaults")
        self.assertNotIn("enablePurgeProtection", vault["properties"])
