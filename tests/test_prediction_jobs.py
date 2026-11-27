import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from prediction_jobs import build_definition, monitor


class PredictionJobTests(unittest.TestCase):
    def test_gpu_definitions_have_only_individual_images_and_label_free_model_metadata(self):
        for mode, count in (("predict", 4), ("replay", 1)):
            job = build_definition(mode, "a" * 64)
            self.assertEqual(job["compute"], "azureml:gpu-spot")
            self.assertEqual(job["limits"]["timeout"], 3600)
            inputs = job["inputs"]
            self.assertNotIn("unittest", job["command"])
            self.assertEqual(len([key for key in inputs if key.startswith("image_")]), count)
            self.assertFalse(any("label" in row["path"] or ".npz" in row["path"] for row in inputs.values()))
            self.assertTrue(all(row["type"] == "uri_file" and row["mode"] == "download"
                                for row in inputs.values()))
            self.assertIn("pilot-smoke-001/checkpoints/final-734e", inputs["checkpoint"]["path"])
            self.assertEqual(job["resources"]["instance_count"], 1)
            self.assertEqual("fixture" in inputs, mode == "predict")

    def test_dice_definition_is_cpu_only_four_dev_references_and_separate_outputs(self):
        job = build_definition("dice", "b" * 64)
        self.assertEqual(job["compute"], "azureml:cpu-dev")
        self.assertEqual(job["limits"]["timeout"], 3600)
        references = [row["path"] for key, row in job["inputs"].items() if key.startswith("reference_")]
        self.assertEqual(len(references), 4)
        self.assertTrue(all("/msd_dev/" in path and "/pilot-20/labelsTr/" in path for path in references))
        self.assertTrue(job["outputs"]["result"]["path"].endswith("/runs/pilot-dice-001/"))
        self.assertFalse(any("raw" in path or "sealed" in path for path in references))
        with self.assertRaises(ValueError):
            build_definition("replay-002", "b" * 64)

    def test_monitor_reads_the_selected_compute_and_independently_waits_for_both_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dice_submission_confirmation.json").write_text(json.dumps({
                "name": "msd-pilot-dice-001", "compute": "azureml:cpu-dev",
                "timeout_seconds": 3600, "accepted_utc": "2026-11-24T17:00:00+00:00",
                "subscription": "00000000-0000-0000-0000-000000000000",
            }))
            client = Mock()
            client.job.return_value = {"properties": {"status": "Completed"}}
            client.compute.return_value = {
                "currentNodeCount": 0, "targetNodeCount": 0, "allocationState": "Steady"}
            with patch("prediction_jobs.ArmClient", return_value=client):
                self.assertEqual(monitor(root, "dice"), 0)
            self.assertEqual(client.compute.call_args_list[0].args, ("cpu-dev",))
            self.assertEqual({call.args[0] for call in client.compute.call_args_list}, {"cpu-dev", "gpu-spot"})
            client.cancel.assert_not_called()
            result = json.loads((root / "dice_monitor_outcome.json").read_text())
            self.assertTrue(result["both_clusters_zero"])
            self.assertEqual(result["terminal_status"], "Completed")


if __name__ == "__main__":
    unittest.main()
