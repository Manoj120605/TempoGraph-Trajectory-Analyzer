"""End-to-end runner for the TempoGraph threat intelligence pipeline."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from threat_intel.pipeline.layer2_preprocessing import (
    CAIDADataSource,
    LMD2023DataSource,
    PreprocessingPipeline,
    WindowSample,
)
from threat_intel.pipeline.layer35_fusion_gate import FusionGate, UnifiedAlert
from threat_intel.pipeline.layer3a_graphsage import GraphSAGETrainer
from threat_intel.pipeline.layer3b_lstm import LSTMOutput, LSTMTrainer
from threat_intel.pipeline.layer4_correlation import CorrelationEngine
from threat_intel.runtime import DEFAULT_CONFIG_PATH, ensure_runtime_layout, load_config, write_json, write_text
from threat_intel.simulation.generate_assets import generate_assets

logger = logging.getLogger(__name__)


def run_pipeline(
    config: dict[str, Any],
    scenarios: Sequence[str] | None = None,
    force_simulation: bool = False,
    output_dir: str | None = None,
) -> dict[str, Any]:
    ensure_runtime_layout(config)
    sim_summary = generate_assets(config, force=force_simulation) if config.get("simulation", {}).get("auto_generate_data", True) else None

    pipeline = PreprocessingPipeline(config)
    fusion_gate = FusionGate(config)
    correlation_engine = CorrelationEngine(config, fp_log_path=config["retrain"]["fp_log_path"])

    active_scenarios = list(scenarios or config.get("runtime", {}).get("scenarios", ["lmd2023"]))
    scenario_results: list[dict[str, Any]] = []
    all_alerts: list[UnifiedAlert] = []

    for scenario in active_scenarios:
        result = _run_single_scenario(config, pipeline, fusion_gate, scenario)
        scenario_results.append(result)
        all_alerts.extend(result["alerts"])

    alert_threshold = float(config["decision"]["severity_medium"])
    filtered_alerts = fusion_gate.filter_by_threshold(all_alerts, alert_threshold)
    chains = correlation_engine.correlate(filtered_alerts)
    serializable_domain_results = [
        {key: value for key, value in result.items() if key != "alerts"}
        for result in scenario_results
    ]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runtime_cfg = config.get("runtime", {})
    artifacts_root = Path(output_dir or runtime_cfg.get("artifacts_dir", Path(config["_meta"]["package_root"]) / "artifacts"))
    run_dir = artifacts_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    alerts_payload = [_alert_to_dict(alert) for alert in filtered_alerts]
    chains_payload = [chain.to_dict() for chain in chains]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scenarios": active_scenarios,
        "simulation": sim_summary,
        "domain_results": serializable_domain_results,
        "total_alerts": len(filtered_alerts),
        "total_chains": len(chains),
        "artifacts_dir": str(run_dir),
    }

    write_json(run_dir / "metrics.json", summary)
    write_json(run_dir / "alerts.json", alerts_payload)
    write_json(run_dir / "attack_chains.json", chains_payload)
    write_text(run_dir / "run_summary.md", _render_summary_markdown(summary, alerts_payload, chains_payload))

    logger.info("[RUN] Completed pipeline. Alerts=%d Chains=%d Artifacts=%s", len(filtered_alerts), len(chains), run_dir)
    return summary


def _run_single_scenario(
    config: dict[str, Any],
    pipeline: PreprocessingPipeline,
    fusion_gate: FusionGate,
    scenario: str,
) -> dict[str, Any]:
    sim_cfg = config.get("simulation", {})
    data_sources = {
        "lmd2023": LMD2023DataSource(config["data"]["lmd2023_dir"], synthetic_cfg=sim_cfg),
        "caida": CAIDADataSource(config["data"]["caida_dir"], synthetic_cfg=sim_cfg),
    }
    if scenario not in data_sources:
        raise ValueError(f"Unsupported scenario '{scenario}'. Expected one of {sorted(data_sources)}.")

    source = data_sources[scenario]
    snapshot, windows = pipeline.run(source, fit_normalizer=True)

    processed_dir = Path(config["data"]["processed_dir"]) / scenario
    pipeline.save_processed(snapshot, windows, str(processed_dir))

    _attach_graph_masks(snapshot.pyg_data, config["splits"])
    graph_trainer = GraphSAGETrainer(config)
    graph_trainer.train(snapshot.pyg_data)
    graph_metrics = graph_trainer.evaluate(snapshot.pyg_data)
    graph_output = graph_trainer.infer(snapshot.pyg_data, snapshot.host_index)

    train_windows, val_windows, test_windows = _split_window_samples(windows, config["splits"])
    lstm_output: LSTMOutput
    if train_windows:
        lstm_trainer = LSTMTrainer(config)
        lstm_trainer.train(train_windows, val_windows)
        lstm_metrics = lstm_trainer.evaluate(test_windows or val_windows or train_windows)
        lstm_output = lstm_trainer.infer(windows)
    else:
        lstm_metrics = {
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "per_class_f1": [],
            "inference_time_s": 0.0,
        }
        lstm_output = LSTMOutput(host_scores={}, host_classes={}, inference_time_s=0.0, source_domain=scenario)

    alerts = fusion_gate.fuse(
        graph_output.node_scores,
        lstm_output.host_scores,
        source_domain=scenario,
        lstm_classes=lstm_output.host_classes,
    )

    return {
        "scenario": scenario,
        "graph": {
            "nodes": int(snapshot.pyg_data.num_nodes),
            "edges": int(snapshot.pyg_data.num_edges),
            "backend": graph_output.backend,
            "metrics": graph_metrics,
        },
        "lstm": {
            "window_count": len(windows),
            "train_windows": len(train_windows),
            "val_windows": len(val_windows),
            "test_windows": len(test_windows),
            "metrics": lstm_metrics,
        },
        "alerts": alerts,
        "alert_count": len(alerts),
    }


def _attach_graph_masks(graph_data: Any, split_cfg: dict[str, Any]) -> None:
    labels = graph_data.y.detach().cpu().numpy()
    train_idx, val_idx, test_idx = _split_indices(labels, split_cfg)
    for name, indices in (("train_mask", train_idx), ("val_mask", val_idx), ("test_mask", test_idx)):
        mask = torch.zeros(graph_data.num_nodes, dtype=torch.bool)
        if len(indices) > 0:
            mask[torch.tensor(indices, dtype=torch.long)] = True
        setattr(graph_data, name, mask)


def _split_window_samples(samples: list[WindowSample], split_cfg: dict[str, Any]) -> tuple[list[WindowSample], list[WindowSample], list[WindowSample]]:
    if not samples:
        return [], [], []
    labels = np.array([sample.label for sample in samples], dtype=int)
    train_idx, val_idx, test_idx = _split_indices(labels, split_cfg)
    return (
        [samples[index] for index in train_idx],
        [samples[index] for index in val_idx],
        [samples[index] for index in test_idx],
    )


def _split_indices(labels: np.ndarray, split_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(labels)
    if count == 0:
        empty = np.array([], dtype=int)
        return empty, empty, empty

    train_ratio = float(split_cfg.get("train", 0.7))
    val_ratio = float(split_cfg.get("val", 0.15))
    test_ratio = float(split_cfg.get("test", 0.15))
    seed = int(split_cfg.get("random_seed", 42))
    indices = np.arange(count)

    if count < 5:
        train_end = max(1, int(round(count * train_ratio)))
        val_end = min(count, train_end + max(1, int(round(count * val_ratio))))
        return indices[:train_end], indices[train_end:val_end], indices[val_end:]

    stratify_labels = labels if _can_stratify(labels, split_cfg.get("stratify", True)) else None
    temp_ratio = max(0.0, min(1.0, val_ratio + test_ratio))
    if temp_ratio == 0.0:
        empty = np.array([], dtype=int)
        return indices, empty, empty

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        random_state=seed,
        stratify=stratify_labels,
    )

    if len(temp_idx) < 2:
        empty = np.array([], dtype=int)
        return np.sort(train_idx), empty, np.sort(temp_idx)

    relative_test_ratio = test_ratio / max(1e-9, val_ratio + test_ratio)
    temp_labels = labels[temp_idx]
    temp_stratify = temp_labels if _can_stratify(temp_labels, split_cfg.get("stratify", True)) else None
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_stratify,
    )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def _can_stratify(labels: np.ndarray, enabled: bool) -> bool:
    if not enabled or len(labels) < 4:
        return False
    unique, counts = np.unique(labels, return_counts=True)
    return len(unique) > 1 and counts.min() >= 2


def _alert_to_dict(alert: UnifiedAlert) -> dict[str, Any]:
    return {
        "alert_id": alert.alert_id,
        "host_id": alert.host_id,
        "combined_score": alert.combined_score,
        "sage_score": alert.sage_score,
        "lstm_score": alert.lstm_score,
        "conflict_flag": alert.conflict_flag,
        "timestamp": alert.timestamp,
        "source_domain": alert.source_domain,
        "anomaly_class": alert.anomaly_class,
        "severity": alert.severity,
        "recommended_action": alert.recommended_action,
        "review_reason": alert.review_reason,
    }


def _render_summary_markdown(summary: dict[str, Any], alerts: list[dict[str, Any]], chains: list[dict[str, Any]]) -> str:
    lines = [
        "# Tempo Threat Intel Run",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Scenarios: {', '.join(summary['scenarios'])}",
        f"- Total alerts above threshold: {summary['total_alerts']}",
        f"- Total attack chains: {summary['total_chains']}",
        "",
        "## Domain Metrics",
    ]
    for result in summary["domain_results"]:
        lines.extend(
            [
                f"- {result['scenario']}: graph_f1={result['graph']['metrics']['f1']:.3f}, "
                f"lstm_macro_f1={result['lstm']['metrics']['macro_f1']:.3f}, "
                f"alerts={result['alert_count']}",
            ]
        )

    lines.extend(["", "## Alert Sample"])
    for alert in alerts[:5]:
        lines.append(
            f"- {alert['source_domain']}::{alert['host_id']} score={alert['combined_score']:.3f} "
            f"severity={alert['severity']} action={alert['recommended_action']}"
        )

    lines.extend(["", "## Chain Sample"])
    for chain in chains[:3]:
        lines.append(
            f"- {chain['chain_id']}: root={chain['root_cause']} score={chain['combined_score']:.3f} "
            f"nodes={len(chain['nodes'])}"
        )
    return "\n".join(lines) + "\n"


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the TempoGraph threat intelligence pipeline.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the YAML configuration file.")
    parser.add_argument(
        "--scenario",
        action="append",
        choices=["lmd2023", "caida"],
        help="Scenario to run. Repeat the flag to run multiple scenarios.",
    )
    parser.add_argument("--force-simulation", action="store_true", help="Regenerate synthetic CSVs and compose assets.")
    parser.add_argument("--output-dir", help="Override the artifacts output directory.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    config = load_config(args.config)
    summary = run_pipeline(
        config,
        scenarios=args.scenario,
        force_simulation=args.force_simulation,
        output_dir=args.output_dir,
    )
    printable = copy.deepcopy(summary)
    for result in printable["domain_results"]:
        result.pop("alerts", None)
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
