from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from threat_intel.run import run_pipeline
from threat_intel.runtime import DEFAULT_CONFIG_PATH, load_config


class PipelineSmokeTest(unittest.TestCase):
    def test_end_to_end_pipeline_smoke(self) -> None:
        config = load_config(DEFAULT_CONFIG_PATH)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            cfg = copy.deepcopy(config)

            cfg["data"]["lmd2023_dir"] = str(root / "data" / "lmd2023")
            cfg["data"]["caida_dir"] = str(root / "data" / "caida")
            cfg["data"]["processed_dir"] = str(root / "data" / "processed")
            cfg["graphsage"]["checkpoint_path"] = str(root / "checkpoints" / "graphsage.pt")
            cfg["lstm"]["checkpoint_path"] = str(root / "checkpoints" / "lstm.pt")
            cfg["retrain"]["fp_log_path"] = str(root / "feedback" / "fp_log.jsonl")
            cfg["retrain"]["confirmed_incidents_path"] = str(root / "feedback" / "confirmed.jsonl")
            cfg["runtime"]["artifacts_dir"] = str(root / "artifacts")
            cfg["simulation"]["compose_path"] = str(root / "simulation" / "docker-compose.simulation.yml")
            cfg["simulation"]["inventory_path"] = str(root / "simulation" / "node_inventory.json")

            cfg["graphsage"]["epochs"] = 1
            cfg["lstm"]["epochs"] = 1
            cfg["lstm"]["batch_size"] = 32
            cfg["runtime"]["scenarios"] = ["lmd2023"]

            cfg["simulation"]["node_count"] = 8
            cfg["simulation"]["attacker_count"] = 2
            cfg["simulation"]["gateway_count"] = 1
            cfg["simulation"]["server_count"] = 2
            cfg["simulation"]["duration_hours"] = 1
            cfg["simulation"]["auth_event_count"] = 120
            cfg["simulation"]["flow_event_count"] = 300
            cfg["simulation"]["process_event_count"] = 90
            cfg["simulation"]["caida_flow_event_count"] = 180

            summary = run_pipeline(
                cfg,
                scenarios=["lmd2023"],
                force_simulation=True,
                output_dir=str(root / "artifacts"),
            )

            self.assertEqual(summary["scenarios"], ["lmd2023"])
            self.assertEqual(len(summary["domain_results"]), 1)
            self.assertTrue((Path(summary["artifacts_dir"]) / "metrics.json").exists())
            self.assertTrue((Path(summary["artifacts_dir"]) / "alerts.json").exists())
            self.assertGreaterEqual(summary["total_alerts"], 0)


if __name__ == "__main__":
    unittest.main()
