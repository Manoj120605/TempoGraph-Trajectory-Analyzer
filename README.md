# TempoGraph-Trajectory-Analyzer

TempoGraph is a multi-layer threat-intelligence pipeline that combines temporal graph learning, sequence modeling, detector fusion, and alert correlation for lateral movement and burst-style anomaly detection. The repository is structured to support both research-style experimentation and a repeatable simulation/demo workflow.

## What Is Included

- Layer 2 preprocessing for host graph features and time-window sequence features
- Layer 3A GraphSAGE-style detector with a native PyTorch fallback when `torch-geometric` is unavailable
- Layer 3B bidirectional LSTM anomaly detector with attention pooling
- Layer 3.5 fusion gate with severity scoring and response suggestions
- Layer 4 attack-chain correlation with clustering and deduplication
- Config-driven synthetic data generation for LMD2023-style and CAIDA-style telemetry
- Alpine Docker lab asset generation for simulated network nodes
- End-to-end runner that saves metrics, alerts, chains, checkpoints, and reports

## Repository Standard

The project is now set up around a reproducible execution path:

- Config-relative paths resolve correctly from the repo root
- Synthetic datasets and simulation assets are generated automatically by default
- The pipeline runs even without `torch-geometric`
- Metrics and artifacts are written to timestamped output folders
- A smoke test validates the main execution path

## Installation

Install the core dependencies:

```bash
pip install -r requirements.txt
```

Optional acceleration for the graph layer:

```bash
pip install "torch-geometric>=2.6"
```

## Quick Start

Generate the simulation assets and synthetic telemetry:

```bash
python -m threat_intel.simulation.generate_assets --force
```

Run the full pipeline for both supported scenarios:

```bash
python -m threat_intel --scenario lmd2023 --scenario caida --force-simulation
```

Run only the LMD-style scenario:

```bash
python -m threat_intel --scenario lmd2023
```

Artifacts are written under `threat_intel/artifacts/<timestamp>/` and include:

- `metrics.json`
- `alerts.json`
- `attack_chains.json`
- `run_summary.md`

## Alpine Docker Lab

The simulation asset generator also writes:

- `threat_intel/simulation/node_inventory.json`
- `threat_intel/simulation/docker-compose.simulation.yml`

Bring up the generated Alpine node lab with:

```bash
docker compose -f threat_intel/simulation/docker-compose.simulation.yml up -d
```

The default topology uses 16 nodes with attacker, gateway, server, and workstation roles. You can scale the lab by editing the `simulation` section in [threat_intel/config.yaml](threat_intel/config.yaml).

## Configuration

All pipeline behavior is controlled through [threat_intel/config.yaml](threat_intel/config.yaml), including:

- train/validation/test split ratios
- GraphSAGE and LSTM hyperparameters
- alert severity thresholds
- synthetic dataset scale
- Docker simulation node counts and output paths

## Testing

Run the smoke test:

```bash
python -m unittest tests.test_smoke
```

## Notes

- If real CSV datasets are placed into `threat_intel/data/lmd2023/` or `threat_intel/data/caida/`, the pipeline will consume them directly.
- If `torch-geometric` is not installed, the graph layer falls back to a native PyTorch GraphSAGE-style implementation so the full demo still runs.
