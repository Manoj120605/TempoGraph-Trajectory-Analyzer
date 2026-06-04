"""Generate simulation assets, synthetic datasets, and Docker topology."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import yaml

from threat_intel.runtime import DEFAULT_CONFIG_PATH, ensure_runtime_layout, load_config, write_json

logger = logging.getLogger(__name__)


@dataclass
class SimulationNode:
    """A single synthetic lab node."""

    name: str
    role: str
    tier: str


def build_inventory(config: dict) -> List[SimulationNode]:
    sim_cfg = config.get("simulation", {})
    node_count = max(8, int(sim_cfg.get("node_count", 16)))
    attacker_count = min(max(2, int(sim_cfg.get("attacker_count", 2))), node_count // 3)
    gateway_count = max(1, int(sim_cfg.get("gateway_count", 2)))
    server_count = max(2, int(sim_cfg.get("server_count", 4)))
    workstation_count = max(1, node_count - attacker_count - gateway_count - server_count)

    nodes: List[SimulationNode] = []
    role_plan = (
        [("attacker", "red")] * attacker_count
        + [("gateway", "edge")] * gateway_count
        + [("server", "service")] * server_count
        + [("workstation", "client")] * workstation_count
    )
    for index, (role, tier) in enumerate(role_plan[:node_count]):
        nodes.append(SimulationNode(name=f"host_{index:03d}", role=role, tier=tier))
    return nodes


def generate_assets(config: dict, force: bool = False) -> dict:
    ensure_runtime_layout(config)
    nodes = build_inventory(config)
    sim_cfg = config.get("simulation", {})
    compose_path = Path(sim_cfg["compose_path"])
    inventory_path = Path(sim_cfg["inventory_path"])

    _write_inventory(nodes, inventory_path)
    _write_compose(nodes, compose_path)
    dataset_summary = _write_datasets(config, nodes, force=force)

    summary = {
        "node_count": len(nodes),
        "roles": _role_counts(nodes),
        "compose_path": str(compose_path),
        "inventory_path": str(inventory_path),
        "datasets": dataset_summary,
    }
    logger.info("[SIM] Generated simulation assets for %d nodes.", len(nodes))
    return summary


def _write_inventory(nodes: List[SimulationNode], inventory_path: Path) -> None:
    write_json(inventory_path, {"nodes": [asdict(node) for node in nodes]})


def _write_compose(nodes: List[SimulationNode], compose_path: Path) -> None:
    services = {
        "collector": {
            "image": "alpine:3.20",
            "container_name": "collector",
            "hostname": "collector",
            "command": [
                "sh",
                "-c",
                "mkdir -p /www && echo ok >/www/index.html && busybox httpd -f -p 8080 -h /www",
            ],
            "networks": ["tempo-threat-net"],
        }
    }
    for node in nodes:
        services[node.name] = {
            "image": "alpine:3.20",
            "container_name": node.name,
            "hostname": node.name,
            "depends_on": ["collector"],
            "command": ["sh", "-c", _service_command(node)],
            "networks": ["tempo-threat-net"],
            "labels": {
                "threat.role": node.role,
                "threat.tier": node.tier,
            },
        }

    compose = {
        "name": "tempo-threat-lab",
        "services": services,
        "networks": {
            "tempo-threat-net": {
                "driver": "bridge",
            }
        },
    }
    compose_path.parent.mkdir(parents=True, exist_ok=True)
    compose_path.write_text(yaml.safe_dump(compose, sort_keys=False), encoding="utf-8")


def _service_command(node: SimulationNode) -> str:
    if node.role == "attacker":
        return (
            "while true; do "
            "i=0; while [ $$i -lt 6 ]; do wget -q -T 2 -O- http://collector:8080 >/dev/null 2>&1 || true; "
            "i=$$(( $$i + 1 )); done; sleep 4; done"
        )
    if node.role == "gateway":
        return "while true; do wget -q -T 2 -O- http://collector:8080 >/dev/null 2>&1 || true; sleep 8; done"
    if node.role == "server":
        return "while true; do sleep 20; done"
    return "while true; do wget -q -T 2 -O- http://collector:8080 >/dev/null 2>&1 || true; sleep 14; done"


def _write_datasets(config: dict, nodes: List[SimulationNode], force: bool) -> dict:
    data_cfg = config["data"]
    sim_cfg = config.get("simulation", {})
    seed = int(sim_cfg.get("random_seed", 42))
    rng = np.random.default_rng(seed)

    lmd_dir = Path(data_cfg["lmd2023_dir"])
    caida_dir = Path(data_cfg["caida_dir"])
    lmd_dir.mkdir(parents=True, exist_ok=True)
    caida_dir.mkdir(parents=True, exist_ok=True)

    auth_df, flow_df, process_df = _generate_lmd2023_data(nodes, sim_cfg, rng)
    caida_df = _generate_caida_data(nodes, sim_cfg, rng)

    _write_frame_if_needed(auth_df, lmd_dir / "auth_logs.csv", force)
    _write_frame_if_needed(flow_df, lmd_dir / "network_flows.csv", force)
    _write_frame_if_needed(process_df, lmd_dir / "process_logs.csv", force)
    _write_frame_if_needed(caida_df, caida_dir / "network_flows.csv", force)

    return {
        "lmd2023": {
            "auth_rows": len(auth_df),
            "flow_rows": len(flow_df),
            "process_rows": len(process_df),
        },
        "caida": {
            "flow_rows": len(caida_df),
        },
    }


def _generate_lmd2023_data(
    nodes: List[SimulationNode],
    sim_cfg: dict,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    duration_s = float(sim_cfg.get("duration_hours", 6)) * 3600.0
    auth_count = int(sim_cfg.get("auth_event_count", 2400))
    flow_count = int(sim_cfg.get("flow_event_count", 5200))
    process_count = int(sim_cfg.get("process_event_count", 1800))

    attackers = [node.name for node in nodes if node.role == "attacker"]
    servers = [node.name for node in nodes if node.role == "server"]
    workstations = [node.name for node in nodes if node.role == "workstation"] or [node.name for node in nodes]
    gateways = [node.name for node in nodes if node.role == "gateway"] or servers
    all_hosts = [node.name for node in nodes]

    auth_timestamps = np.sort(rng.uniform(0, duration_s, auth_count))
    auth_rows = []
    suspicious_auth_indices = set(rng.choice(auth_count, size=max(50, auth_count // 18), replace=False).tolist())
    for idx, timestamp in enumerate(auth_timestamps):
        suspicious = idx in suspicious_auth_indices
        src_host = rng.choice(attackers if suspicious else workstations)
        dst_host = rng.choice(servers if suspicious else all_hosts)
        auth_rows.append(
            {
                "timestamp": timestamp,
                "src_host": src_host,
                "dst_host": dst_host,
                "user": f"user_{int(rng.integers(0, 64))}",
                "success": bool(rng.random() > (0.4 if suspicious else 0.12)),
                "auth_type": rng.choice(["kerberos", "ntlm", "ldap", "ssh"]),
                "label": int(suspicious),
            }
        )

    flow_timestamps = np.sort(rng.uniform(0, duration_s, flow_count))
    flow_rows = []
    ddos_indices = set(rng.choice(flow_count, size=max(220, flow_count // 12), replace=False).tolist())
    replay_indices = set(rng.choice(flow_count, size=max(120, flow_count // 20), replace=False).tolist())
    malware_indices = set(rng.choice(flow_count, size=max(120, flow_count // 20), replace=False).tolist())
    for idx, timestamp in enumerate(flow_timestamps):
        label = 0
        src_host = rng.choice(workstations + attackers)
        dst_host = rng.choice(servers + gateways)
        src_port = int(rng.integers(1024, 65535))
        dst_port = int(rng.choice([53, 80, 123, 443, 445, 3389, 8080]))
        protocol = str(rng.choice(["tcp", "udp", "icmp"], p=[0.72, 0.2, 0.08]))
        bytes_sent = int(rng.integers(64, 180000))
        bytes_recv = int(rng.integers(64, 120000))
        duration = float(rng.exponential(18))

        if idx in ddos_indices:
            src_host = rng.choice(attackers)
            dst_host = rng.choice(gateways)
            dst_port = int(rng.choice([80, 443, 8080]))
            bytes_sent = int(rng.integers(450000, 1800000))
            bytes_recv = int(rng.integers(64, 4096))
            duration = float(rng.uniform(1, 4))
            label = 1
        elif idx in replay_indices:
            src_host = rng.choice(workstations)
            dst_host = rng.choice(servers)
            src_port = 4444
            dst_port = 443
            protocol = "tcp"
            bytes_sent = 16384
            bytes_recv = 2048
            duration = 2.5
            label = 2
        elif idx in malware_indices:
            src_host = rng.choice(workstations)
            dst_host = rng.choice(all_hosts)
            dst_port = int(rng.choice([445, 3389, 8080]))
            bytes_sent = int(rng.integers(90000, 400000))
            bytes_recv = int(rng.integers(4000, 60000))
            duration = float(rng.uniform(3, 20))
            label = 3

        flow_rows.append(
            {
                "timestamp": timestamp,
                "src_host": src_host,
                "dst_host": dst_host,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": protocol,
                "bytes_sent": bytes_sent,
                "bytes_recv": bytes_recv,
                "duration_s": duration,
                "label": label,
            }
        )

    process_timestamps = np.sort(rng.uniform(0, duration_s, process_count))
    process_rows = []
    lateral_tools = ["psexec", "wmic", "mimikatz", "cobalt_strike", "rubeus"]
    normal_procs = ["svchost", "nginx", "python", "systemd", "explorer", "chrome"]
    suspicious_process_indices = set(rng.choice(process_count, size=max(80, process_count // 15), replace=False).tolist())
    for idx, timestamp in enumerate(process_timestamps):
        suspicious = idx in suspicious_process_indices
        process_name = str(rng.choice(lateral_tools if suspicious else normal_procs))
        process_rows.append(
            {
                "timestamp": timestamp,
                "host_id": rng.choice(attackers + workstations if suspicious else all_hosts),
                "pid": int(rng.integers(100, 99999)),
                "ppid": int(rng.integers(1, 5000)),
                "process_name": process_name,
                "cmdline": f"{process_name} --mode={'lateral' if suspicious else 'standard'}",
                "label": int(suspicious),
            }
        )

    return (
        pd.DataFrame(auth_rows),
        pd.DataFrame(flow_rows),
        pd.DataFrame(process_rows),
    )


def _generate_caida_data(nodes: List[SimulationNode], sim_cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    duration_s = float(sim_cfg.get("duration_hours", 6)) * 3600.0
    flow_count = int(sim_cfg.get("caida_flow_event_count", 4200))
    attackers = [node.name for node in nodes if node.role == "attacker"]
    servers = [node.name for node in nodes if node.role == "server"]
    workstations = [node.name for node in nodes if node.role == "workstation"]
    gateways = [node.name for node in nodes if node.role == "gateway"]
    all_hosts = [f"caida_{node.name}" for node in nodes] + [f"caida_backbone_{idx:02d}" for idx in range(6)]
    attack_pool = [f"caida_{name}" for name in (attackers + workstations[: max(2, len(workstations) // 2)] + gateways[:1])]
    target_pool = [f"caida_{name}" for name in (servers + gateways)] + [host for host in all_hosts if host.startswith("caida_backbone")]

    timestamps = np.sort(rng.uniform(0, duration_s, flow_count))
    ddos_indices = set(rng.choice(flow_count, size=max(180, flow_count // 18), replace=False).tolist())
    replay_indices = set(rng.choice(flow_count, size=max(120, flow_count // 24), replace=False).tolist())
    malware_indices = set(rng.choice(flow_count, size=max(120, flow_count // 24), replace=False).tolist())
    rows = []
    for idx, timestamp in enumerate(timestamps):
        label = 0
        src_host = rng.choice(all_hosts)
        dst_host = rng.choice(all_hosts)
        src_port = int(rng.integers(1024, 65535))
        dst_port = int(rng.choice([53, 80, 123, 443]))
        protocol = str(rng.choice(["tcp", "udp", "icmp"], p=[0.77, 0.18, 0.05]))
        bytes_sent = int(rng.integers(64, 260000))
        bytes_recv = int(rng.integers(64, 180000))
        duration = float(rng.exponential(12))
        if idx in ddos_indices:
            src_host = rng.choice(attack_pool)
            dst_host = rng.choice(target_pool)
            dst_port = int(rng.choice([80, 443]))
            protocol = "tcp"
            bytes_sent = int(rng.integers(350000, 1300000))
            bytes_recv = int(rng.integers(64, 4096))
            duration = float(rng.uniform(1, 5))
            label = 1
        elif idx in replay_indices:
            src_host = rng.choice(attack_pool)
            dst_host = rng.choice(target_pool)
            src_port = 4444
            dst_port = 443
            protocol = "tcp"
            bytes_sent = 16384
            bytes_recv = 2048
            duration = 2.5
            label = 2
        elif idx in malware_indices:
            src_host = rng.choice(attack_pool)
            dst_host = rng.choice(all_hosts)
            dst_port = int(rng.choice([53, 8080, 445]))
            protocol = rng.choice(["udp", "tcp"], p=[0.55, 0.45])
            bytes_sent = int(rng.integers(120000, 500000))
            bytes_recv = int(rng.integers(5000, 80000))
            duration = float(rng.uniform(3, 15))
            label = 3
        rows.append(
            {
                "timestamp": timestamp,
                "src_host": src_host,
                "dst_host": dst_host,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": protocol,
                "bytes_sent": bytes_sent,
                "bytes_recv": bytes_recv,
                "duration_s": duration,
                "label": label,
            }
        )
    return pd.DataFrame(rows)


def _write_frame_if_needed(frame: pd.DataFrame, path: Path, force: bool) -> None:
    if path.exists() and not force:
        logger.info("[SIM] Reusing existing dataset file %s", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    logger.info("[SIM] Wrote %s (%d rows)", path, len(frame))


def _role_counts(nodes: List[SimulationNode]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in nodes:
        counts[node.role] = counts.get(node.role, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate simulation datasets and Docker assets.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Overwrite existing CSVs.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    config = load_config(args.config)
    summary = generate_assets(config, force=args.force)
    print(yaml.safe_dump(summary, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
