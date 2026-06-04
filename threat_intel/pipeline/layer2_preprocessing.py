"""
Layer 2 - Preprocessing Pipeline
================================
Composable stages for parsing network logs, extracting graph/node features,
constructing temporal graphs, and building sequence windows for the LSTM path.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import rel_entr
from sklearn.preprocessing import StandardScaler

from threat_intel.pipeline.pyg_compat import Data
from threat_intel.runtime import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)


@dataclass
class HostFeatures:
    """Per-host node feature vector used by the graph detector."""

    host_id: str
    degree_centrality: float
    auth_frequency: float
    failed_login_ratio: float
    process_spawn_rate: float
    lateral_tool_flag: float
    bytes_sent_rate: float
    bytes_recv_rate: float
    unique_dest_count: int
    unique_src_count: int
    session_count: int
    avg_session_duration_s: float
    tcp_syn_rate: float
    udp_rate: float
    icmp_rate: float
    entropy_payload: float
    label: int = 0

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor(
            [
                self.degree_centrality,
                self.auth_frequency,
                self.failed_login_ratio,
                self.process_spawn_rate,
                self.lateral_tool_flag,
                self.bytes_sent_rate,
                self.bytes_recv_rate,
                float(self.unique_dest_count),
                float(self.unique_src_count),
                float(self.session_count),
                self.avg_session_duration_s,
                self.tcp_syn_rate,
                self.udp_rate,
                self.icmp_rate,
                self.entropy_payload,
            ],
            dtype=torch.float32,
        )


@dataclass
class EdgeRecord:
    """A communication edge between two hosts."""

    src_host: str
    dst_host: str
    timestamp: float
    bytes_sent: int
    bytes_recv: int
    protocol: str
    label: int = 0


@dataclass
class GraphSnapshot:
    """Temporal graph snapshot ready for the graph detector."""

    pyg_data: Data
    host_index: Dict[str, int]
    timestamp_start: float
    timestamp_end: float
    source_domain: str = "lmd2023"
    domain_stats: Optional[Dict[str, Any]] = None


@dataclass
class WindowSample:
    """One sliding-window sequence sample for the LSTM detector."""

    host_id: str
    features: torch.Tensor
    label: int
    timestamp_start: float
    source_domain: str = "lmd2023"


class DataSourceInterface(ABC):
    """Abstract base class for every raw data source."""

    @abstractmethod
    def load_auth_logs(self) -> pd.DataFrame:
        ...

    @abstractmethod
    def load_network_flows(self) -> pd.DataFrame:
        ...

    @abstractmethod
    def load_process_logs(self) -> pd.DataFrame:
        ...

    @property
    @abstractmethod
    def source_domain(self) -> str:
        ...


class LMD2023DataSource(DataSourceInterface):
    """Load LMD-style CSVs or synthesize them when they are absent."""

    def __init__(self, lmd2023_dir: str, synthetic_cfg: Optional[dict[str, Any]] = None):
        self.lmd2023_dir = Path(lmd2023_dir)
        self.synthetic_cfg = synthetic_cfg or {}
        self.seed = int(self.synthetic_cfg.get("random_seed", 42))

    @property
    def source_domain(self) -> str:
        return "lmd2023"

    def _read_csv(self, filename: str) -> pd.DataFrame:
        filepath = self.lmd2023_dir / filename
        if not filepath.exists():
            logger.warning(
                "LMD2023 file %s not found. Falling back to synthetic data.",
                filepath,
            )
            return pd.DataFrame()
        logger.info("Loading %s", filepath)
        return pd.read_csv(filepath, low_memory=False)

    def load_auth_logs(self) -> pd.DataFrame:
        df = self._read_csv("auth_logs.csv")
        if df.empty:
            return self._synthetic_auth_logs()
        col_map = {
            "time": "timestamp",
            "source": "src_host",
            "destination": "dst_host",
            "username": "user",
            "status": "success",
            "type": "auth_type",
        }
        df = self._standardize_frame(df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}))
        if "success" in df.columns:
            df["success"] = df["success"].map(
                lambda value: str(value).strip().lower() in {"success", "1", "true", "yes"}
            )
        return df

    def load_network_flows(self) -> pd.DataFrame:
        df = self._read_csv("network_flows.csv")
        if df.empty:
            return self._synthetic_network_flows()
        col_map = {
            "time": "timestamp",
            "src": "src_host",
            "dst": "dst_host",
            "sport": "src_port",
            "dport": "dst_port",
            "proto": "protocol",
            "bytes_out": "bytes_sent",
            "bytes_in": "bytes_recv",
            "dur": "duration_s",
        }
        return self._standardize_frame(df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}))

    def load_process_logs(self) -> pd.DataFrame:
        df = self._read_csv("process_logs.csv")
        if df.empty:
            return self._synthetic_process_logs()
        col_map = {
            "time": "timestamp",
            "host": "host_id",
            "process": "process_name",
            "command": "cmdline",
        }
        return self._standardize_frame(df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}))

    def _host_inventory(self) -> list[str]:
        node_count = int(self.synthetic_cfg.get("node_count", 16))
        return [f"host_{index:03d}" for index in range(node_count)]

    def _synthetic_auth_logs(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        hosts = self._host_inventory()
        event_count = int(self.synthetic_cfg.get("auth_event_count", 2400))
        timestamps = np.sort(rng.uniform(0, 86400 * 2, event_count))
        attacker_hosts = set(hosts[: max(2, len(hosts) // 8)])
        labels = np.zeros(event_count, dtype=int)

        src_hosts = rng.choice(hosts, event_count)
        dst_hosts = rng.choice(hosts, event_count)
        success = rng.choice([True, False], event_count, p=[0.88, 0.12])
        users = [f"user_{value}" for value in rng.integers(0, 64, event_count)]
        auth_type = rng.choice(["kerberos", "ntlm", "ldap", "ssh"], event_count)

        suspicious_indices = rng.choice(event_count, size=max(40, event_count // 18), replace=False)
        for idx in suspicious_indices:
            src_hosts[idx] = rng.choice(list(attacker_hosts))
            dst_hosts[idx] = rng.choice(hosts[len(attacker_hosts):] or hosts)
            success[idx] = rng.random() > 0.4
            labels[idx] = 1

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "src_host": src_hosts,
                "dst_host": dst_hosts,
                "user": users,
                "success": success,
                "auth_type": auth_type,
                "label": labels,
            }
        )

    def _synthetic_network_flows(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed + 1)
        hosts = self._host_inventory()
        event_count = int(self.synthetic_cfg.get("flow_event_count", 5200))
        timestamps = np.sort(rng.uniform(0, 86400 * 2, event_count))
        labels = np.zeros(event_count, dtype=int)
        protocols = rng.choice(["tcp", "udp", "icmp"], event_count, p=[0.72, 0.2, 0.08])
        src_hosts = rng.choice(hosts, event_count)
        dst_hosts = rng.choice(hosts, event_count)
        src_ports = rng.integers(1024, 65535, event_count)
        dst_ports = rng.choice([53, 80, 123, 443, 445, 3389, 8080], event_count)
        bytes_sent = rng.integers(64, 180000, event_count)
        bytes_recv = rng.integers(64, 120000, event_count)
        duration_s = rng.exponential(18, event_count)

        node_slice = max(2, len(hosts) // 6)
        ddos_hosts = hosts[:node_slice]
        replay_hosts = hosts[node_slice: node_slice * 2]
        malware_hosts = hosts[node_slice * 2: node_slice * 3]
        server_targets = hosts[-max(3, len(hosts) // 5):]

        ddos_indices = rng.choice(event_count, size=max(200, event_count // 12), replace=False)
        replay_indices = rng.choice(event_count, size=max(120, event_count // 20), replace=False)
        malware_indices = rng.choice(event_count, size=max(120, event_count // 20), replace=False)

        for idx in ddos_indices:
            src_hosts[idx] = rng.choice(ddos_hosts)
            dst_hosts[idx] = rng.choice(server_targets)
            dst_ports[idx] = rng.choice([80, 443, 8080])
            bytes_sent[idx] = rng.integers(400000, 1800000)
            bytes_recv[idx] = rng.integers(64, 4096)
            duration_s[idx] = rng.uniform(1, 4)
            labels[idx] = 1

        for idx in replay_indices:
            src_hosts[idx] = rng.choice(replay_hosts or hosts)
            dst_hosts[idx] = rng.choice(server_targets)
            src_ports[idx] = 4444
            dst_ports[idx] = 443
            bytes_sent[idx] = 16384
            bytes_recv[idx] = 2048
            duration_s[idx] = 2.5
            protocols[idx] = "tcp"
            labels[idx] = 2

        for idx in malware_indices:
            src_hosts[idx] = rng.choice(malware_hosts or hosts)
            dst_hosts[idx] = rng.choice(hosts)
            dst_ports[idx] = rng.choice([445, 3389, 8080])
            bytes_sent[idx] = rng.integers(90000, 400000)
            bytes_recv[idx] = rng.integers(4000, 60000)
            duration_s[idx] = rng.uniform(3, 20)
            labels[idx] = 3

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "src_host": src_hosts,
                "dst_host": dst_hosts,
                "src_port": src_ports,
                "dst_port": dst_ports,
                "protocol": protocols,
                "bytes_sent": bytes_sent,
                "bytes_recv": bytes_recv,
                "duration_s": duration_s,
                "label": labels,
            }
        )

    def _synthetic_process_logs(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed + 2)
        hosts = self._host_inventory()
        event_count = int(self.synthetic_cfg.get("process_event_count", 1800))
        lateral_tools = ["psexec", "wmic", "mimikatz", "cobalt_strike", "rubeus"]
        normal_procs = ["svchost", "explorer", "chrome", "python", "nginx", "systemd"]
        labels = np.zeros(event_count, dtype=int)
        processes = []
        host_ids = rng.choice(hosts, event_count)
        for index in range(event_count):
            if rng.random() < 0.1:
                proc = rng.choice(lateral_tools)
                labels[index] = 1
            else:
                proc = rng.choice(normal_procs)
            processes.append(proc)
        return pd.DataFrame(
            {
                "timestamp": np.sort(rng.uniform(0, 86400 * 2, event_count)),
                "host_id": host_ids,
                "pid": rng.integers(100, 99999, event_count),
                "ppid": rng.integers(1, 5000, event_count),
                "process_name": processes,
                "cmdline": [f"{proc} --profile default" for proc in processes],
                "label": labels,
            }
        )

    @staticmethod
    def _standardize_frame(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0.0)
        for column in ("src_host", "dst_host", "host_id", "process_name", "protocol"):
            if column in df.columns:
                df[column] = df[column].astype(str).str.strip()
        numeric_columns = ["bytes_sent", "bytes_recv", "src_port", "dst_port", "duration_s", "label"]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)
        return df


class CAIDADataSource(DataSourceInterface):
    """Load CAIDA-style network flows or synthesize them when absent."""

    def __init__(self, caida_dir: str, synthetic_cfg: Optional[dict[str, Any]] = None):
        self.caida_dir = Path(caida_dir)
        self.synthetic_cfg = synthetic_cfg or {}
        self.seed = int(self.synthetic_cfg.get("random_seed", 42)) + 100

    @property
    def source_domain(self) -> str:
        return "caida"

    def _read_csv(self, filename: str) -> pd.DataFrame:
        filepath = self.caida_dir / filename
        if not filepath.exists():
            logger.warning(
                "CAIDA file %s not found. Falling back to synthetic data.",
                filepath,
            )
            return pd.DataFrame()
        logger.info("Loading %s", filepath)
        return pd.read_csv(filepath, low_memory=False)

    def load_auth_logs(self) -> pd.DataFrame:
        return pd.DataFrame()

    def load_network_flows(self) -> pd.DataFrame:
        df = self._read_csv("network_flows.csv")
        if df.empty:
            return self._synthetic_network_flows()
        col_map = {
            "time": "timestamp",
            "src": "src_host",
            "dst": "dst_host",
            "sport": "src_port",
            "dport": "dst_port",
            "proto": "protocol",
            "bytes_out": "bytes_sent",
            "bytes_in": "bytes_recv",
            "dur": "duration_s",
        }
        return LMD2023DataSource._standardize_frame(df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}))

    def load_process_logs(self) -> pd.DataFrame:
        return pd.DataFrame()

    def _synthetic_network_flows(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        node_count = int(self.synthetic_cfg.get("node_count", 16))
        hosts = [f"caida_host_{index:03d}" for index in range(node_count * 2)]
        event_count = int(self.synthetic_cfg.get("caida_flow_event_count", 4200))
        timestamps = np.sort(rng.uniform(0, 86400 * 2, event_count))
        src_hosts = rng.choice(hosts, event_count)
        dst_hosts = rng.choice(hosts, event_count)
        src_ports = rng.integers(1024, 65535, event_count)
        dst_ports = rng.choice([53, 80, 123, 443], event_count)
        protocols = rng.choice(["tcp", "udp", "icmp"], event_count, p=[0.77, 0.18, 0.05])
        bytes_sent = rng.integers(64, 260000, event_count)
        bytes_recv = rng.integers(64, 180000, event_count)
        duration_s = rng.exponential(12, event_count)
        labels = np.zeros(event_count, dtype=int)

        anomaly_indices = rng.choice(event_count, size=max(180, event_count // 15), replace=False)
        for idx in anomaly_indices:
            src_hosts[idx] = rng.choice(hosts[: max(3, node_count // 3)])
            dst_hosts[idx] = rng.choice(hosts[-max(4, node_count // 2):])
            bytes_sent[idx] = rng.integers(250000, 1100000)
            duration_s[idx] = rng.uniform(1, 6)
            dst_ports[idx] = rng.choice([80, 443])
            labels[idx] = rng.choice([1, 2, 3], p=[0.6, 0.25, 0.15])

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "src_host": src_hosts,
                "dst_host": dst_hosts,
                "src_port": src_ports,
                "dst_port": dst_ports,
                "protocol": protocols,
                "bytes_sent": bytes_sent,
                "bytes_recv": bytes_recv,
                "duration_s": duration_s,
                "label": labels,
            }
        )


class FeatureExtractor:
    """Extract host-level graph features and edge records from raw logs."""

    LATERAL_TOOLS = frozenset(
        [
            "psexec",
            "wmic",
            "mimikatz",
            "cobalt_strike",
            "meterpreter",
            "powersploit",
            "bloodhound",
            "sharphound",
            "rubeus",
        ]
    )

    def extract(
        self,
        auth_df: pd.DataFrame,
        flow_df: pd.DataFrame,
        proc_df: pd.DataFrame,
    ) -> Tuple[Dict[str, HostFeatures], List[EdgeRecord]]:
        host_features = self._compute_node_features(auth_df, flow_df, proc_df)
        edges = self._compute_edge_records(flow_df)
        self._compute_centrality(host_features, edges)
        return host_features, edges

    def _compute_node_features(
        self,
        auth_df: pd.DataFrame,
        flow_df: pd.DataFrame,
        proc_df: pd.DataFrame,
    ) -> Dict[str, HostFeatures]:
        hosts: Dict[str, HostFeatures] = {}

        if not auth_df.empty and {"src_host", "timestamp"}.issubset(auth_df.columns):
            auth_duration = max(1.0, float(auth_df["timestamp"].max() - auth_df["timestamp"].min() + 1))
            for host, group in auth_df.groupby("src_host"):
                hf = self._get_or_create(hosts, str(host))
                hf.auth_frequency = len(group) / auth_duration
                if "success" in group.columns:
                    failures = (~group["success"]).sum()
                    hf.failed_login_ratio = float(failures) / max(1, len(group))
                if "label" in group.columns and int(group["label"].max()) > 0:
                    hf.label = 1

        if not flow_df.empty and {"src_host", "timestamp"}.issubset(flow_df.columns):
            flow_duration = max(1.0, float(flow_df["timestamp"].max() - flow_df["timestamp"].min() + 1))
            for host, group in flow_df.groupby("src_host"):
                hf = self._get_or_create(hosts, str(host))
                hf.bytes_sent_rate = float(group["bytes_sent"].sum()) / flow_duration if "bytes_sent" in group else 0.0
                hf.bytes_recv_rate = float(group["bytes_recv"].sum()) / flow_duration if "bytes_recv" in group else 0.0
                hf.unique_dest_count = int(group["dst_host"].nunique()) if "dst_host" in group else 0
                hf.session_count = len(group)
                if "duration_s" in group.columns:
                    hf.avg_session_duration_s = float(group["duration_s"].mean())
                if "protocol" in group.columns:
                    proto_counts = group["protocol"].astype(str).str.lower().value_counts(normalize=True)
                    hf.tcp_syn_rate = float(proto_counts.get("tcp", 0.0))
                    hf.udp_rate = float(proto_counts.get("udp", 0.0))
                    hf.icmp_rate = float(proto_counts.get("icmp", 0.0))
                if "bytes_sent" in group.columns and len(group) > 1:
                    byte_values = group["bytes_sent"].to_numpy(dtype=float)
                    hf.entropy_payload = float(np.std(byte_values) / (np.mean(byte_values) + 1e-9))
                if "label" in group.columns and int(group["label"].max()) > 0:
                    hf.label = 1

            if "dst_host" in flow_df.columns and "src_host" in flow_df.columns:
                for host, group in flow_df.groupby("dst_host"):
                    hf = self._get_or_create(hosts, str(host))
                    hf.unique_src_count = int(group["src_host"].nunique())

        if not proc_df.empty and {"host_id", "timestamp"}.issubset(proc_df.columns):
            proc_duration = max(1.0, float(proc_df["timestamp"].max() - proc_df["timestamp"].min() + 1))
            for host, group in proc_df.groupby("host_id"):
                hf = self._get_or_create(hosts, str(host))
                hf.process_spawn_rate = len(group) / proc_duration
                if "process_name" in group.columns:
                    lateral = group["process_name"].astype(str).str.lower().isin(self.LATERAL_TOOLS)
                    hf.lateral_tool_flag = 1.0 if lateral.any() else 0.0
                if "label" in group.columns and int(group["label"].max()) > 0:
                    hf.label = 1

        return hosts

    def _compute_edge_records(self, flow_df: pd.DataFrame) -> List[EdgeRecord]:
        edges: List[EdgeRecord] = []
        required_columns = {"timestamp", "src_host", "dst_host"}
        if flow_df.empty or not required_columns.issubset(flow_df.columns):
            return edges

        safe_df = flow_df.fillna(
            {"bytes_sent": 0, "bytes_recv": 0, "protocol": "tcp", "label": 0}
        )
        for row in safe_df.itertuples(index=False):
            label = int(getattr(row, "label", 0))
            edges.append(
                EdgeRecord(
                    src_host=str(getattr(row, "src_host")),
                    dst_host=str(getattr(row, "dst_host")),
                    timestamp=float(getattr(row, "timestamp")),
                    bytes_sent=int(getattr(row, "bytes_sent", 0)),
                    bytes_recv=int(getattr(row, "bytes_recv", 0)),
                    protocol=str(getattr(row, "protocol", "tcp")).lower(),
                    label=0 if label == 0 else 1,
                )
            )
        return edges

    def _compute_centrality(self, hosts: Dict[str, HostFeatures], edges: List[EdgeRecord]) -> None:
        degree: Dict[str, int] = {host_id: 0 for host_id in hosts}
        for edge in edges:
            degree[edge.src_host] = degree.get(edge.src_host, 0) + 1
            degree[edge.dst_host] = degree.get(edge.dst_host, 0) + 1
        max_degree = max(degree.values()) if degree else 1
        for host_id, features in hosts.items():
            features.degree_centrality = degree.get(host_id, 0) / max_degree

    @staticmethod
    def _get_or_create(hosts: Dict[str, HostFeatures], host_id: str) -> HostFeatures:
        if host_id not in hosts:
            hosts[host_id] = HostFeatures(
                host_id=host_id,
                degree_centrality=0.0,
                auth_frequency=0.0,
                failed_login_ratio=0.0,
                process_spawn_rate=0.0,
                lateral_tool_flag=0.0,
                bytes_sent_rate=0.0,
                bytes_recv_rate=0.0,
                unique_dest_count=0,
                unique_src_count=0,
                session_count=0,
                avg_session_duration_s=0.0,
                tcp_syn_rate=0.0,
                udp_rate=0.0,
                icmp_rate=0.0,
                entropy_payload=0.0,
            )
        return hosts[host_id]


class GraphConstructor:
    """Build a graph snapshot from extracted host and edge features."""

    def build(
        self,
        host_features: Dict[str, HostFeatures],
        edges: List[EdgeRecord],
        source_domain: str = "lmd2023",
    ) -> GraphSnapshot:
        host_ids = sorted(host_features)
        host_index = {host_id: idx for idx, host_id in enumerate(host_ids)}

        if host_ids:
            x = torch.stack([host_features[host_id].to_tensor() for host_id in host_ids])
            y = torch.tensor([host_features[host_id].label for host_id in host_ids], dtype=torch.long)
        else:
            x = torch.zeros((0, 15), dtype=torch.float32)
            y = torch.zeros(0, dtype=torch.long)

        src_nodes: list[int] = []
        dst_nodes: list[int] = []
        edge_attrs: list[list[float]] = []
        edge_labels: list[int] = []
        timestamps: list[float] = []

        for edge in edges:
            src_idx = host_index.get(edge.src_host)
            dst_idx = host_index.get(edge.dst_host)
            if src_idx is None or dst_idx is None:
                continue
            src_nodes.append(src_idx)
            dst_nodes.append(dst_idx)
            proto_enc = {"tcp": 0, "udp": 1, "icmp": 2}.get(edge.protocol, 3)
            edge_attrs.append([float(edge.bytes_sent), float(edge.bytes_recv), float(proto_enc)])
            edge_labels.append(edge.label)
            timestamps.append(edge.timestamp)

        if src_nodes:
            edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
            edge_y = torch.tensor(edge_labels, dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 3), dtype=torch.float32)
            edge_y = torch.zeros(0, dtype=torch.long)

        pyg_data = Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr, edge_y=edge_y)
        return GraphSnapshot(
            pyg_data=pyg_data,
            host_index=host_index,
            timestamp_start=float(min(timestamps)) if timestamps else 0.0,
            timestamp_end=float(max(timestamps)) if timestamps else 0.0,
            source_domain=source_domain,
        )


class DomainAdaptiveNormalizer:
    """Per-domain normalization with KL-divergence drift detection."""

    def __init__(self, kl_threshold: float = 0.15):
        self.kl_threshold = kl_threshold
        self._scalers: Dict[str, StandardScaler] = {}
        self._train_histograms: Dict[str, np.ndarray] = {}

    def fit(self, x: np.ndarray, source_domain: str) -> "DomainAdaptiveNormalizer":
        scaler = StandardScaler()
        scaler.fit(x)
        self._scalers[source_domain] = scaler
        self._train_histograms[source_domain] = self._compute_histogram(x)
        logger.info("Normalizer fitted for domain '%s' on %d samples.", source_domain, len(x))
        return self

    def transform(self, x: np.ndarray, source_domain: str) -> np.ndarray:
        if source_domain not in self._scalers:
            logger.warning("No scaler fitted for domain '%s'. Fitting on current data.", source_domain)
            self.fit(x, source_domain)

        live_hist = self._compute_histogram(x)
        train_hist = self._train_histograms.get(source_domain)
        if train_hist is not None:
            kl_value = float(np.sum(rel_entr(live_hist + 1e-10, train_hist + 1e-10)))
            if kl_value > self.kl_threshold:
                logger.warning(
                    "KL-divergence drift detected for domain '%s': %.4f > %.4f",
                    source_domain,
                    kl_value,
                    self.kl_threshold,
                )

        return self._scalers[source_domain].transform(x)

    @staticmethod
    def _compute_histogram(x: np.ndarray, bins: int = 50) -> np.ndarray:
        histogram = np.concatenate(
            [np.histogram(x[:, feature_idx], bins=bins, density=True)[0] for feature_idx in range(x.shape[1])]
        )
        total = histogram.sum()
        return histogram / (total + 1e-10)

    def save(self, path: str) -> None:
        with open(path, "wb") as handle:
            pickle.dump({"scalers": self._scalers, "histograms": self._train_histograms}, handle)

    def load(self, path: str) -> None:
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        self._scalers = payload["scalers"]
        self._train_histograms = payload["histograms"]


class SlidingWindowBuilder:
    """Build per-host sliding windows of traffic features for the LSTM model."""

    def __init__(self, window_size_s: float = 60.0, stride_s: float = 10.0):
        self.window_size_s = window_size_s
        self.stride_s = stride_s

    def build(self, flow_df: pd.DataFrame, source_domain: str = "lmd2023") -> List[WindowSample]:
        if flow_df.empty or "src_host" not in flow_df.columns:
            return []
        required_columns = {"timestamp", "src_host", "bytes_sent", "bytes_recv"}
        if not required_columns.issubset(flow_df.columns):
            logger.warning("flow_df missing required columns; returning no LSTM windows.")
            return []

        samples: List[WindowSample] = []
        for host_id, group in flow_df.groupby("src_host"):
            ordered = group.sort_values("timestamp").reset_index(drop=True)
            host_t_min = float(ordered["timestamp"].min())
            start_offsets = np.floor((ordered["timestamp"].to_numpy(dtype=float) - host_t_min) / self.stride_s)
            candidate_starts = np.unique(start_offsets * self.stride_s + host_t_min)
            if candidate_starts.size == 0:
                candidate_starts = np.array([host_t_min], dtype=float)

            for t_start in candidate_starts:
                t_end = t_start + self.window_size_s
                window = ordered[(ordered["timestamp"] >= t_start) & (ordered["timestamp"] < t_end)]
                features = self._aggregate_window(window, t_start, t_end)
                label = int(window["label"].max()) if "label" in window.columns and not window.empty else 0

                samples.append(
                    WindowSample(
                        host_id=str(host_id),
                        features=torch.tensor(features, dtype=torch.float32),
                        label=label,
                        timestamp_start=t_start,
                        source_domain=source_domain,
                    )
                )

        return samples

    def _aggregate_window(self, window: pd.DataFrame, start_ts: float, end_ts: float, n_bins: int = 16) -> np.ndarray:
        features = np.zeros((n_bins, 16), dtype=np.float32)
        if window.empty:
            return features

        span = max(end_ts - start_ts, 1e-6)
        bin_ids = ((window["timestamp"].to_numpy(dtype=float) - start_ts) / span * n_bins).astype(int)
        bin_ids = np.clip(bin_ids, 0, n_bins - 1)

        for bin_idx in range(n_bins):
            sub = window.iloc[np.where(bin_ids == bin_idx)[0]]
            if sub.empty:
                continue

            bytes_sent = sub["bytes_sent"].to_numpy(dtype=float) if "bytes_sent" in sub else np.zeros(len(sub))
            bytes_recv = sub["bytes_recv"].to_numpy(dtype=float) if "bytes_recv" in sub else np.zeros(len(sub))
            protocols = sub["protocol"].astype(str).str.lower() if "protocol" in sub else pd.Series(dtype=str)
            durations = sub["duration_s"].to_numpy(dtype=float) if "duration_s" in sub else np.zeros(len(sub))

            features[bin_idx, 0] = float(bytes_sent.sum())
            features[bin_idx, 1] = float(bytes_recv.sum())
            features[bin_idx, 2] = float(len(sub))

            proto_counts = protocols.value_counts(normalize=True)
            features[bin_idx, 3] = float(proto_counts.get("tcp", 0.0))
            features[bin_idx, 4] = float(proto_counts.get("udp", 0.0))
            features[bin_idx, 5] = float(proto_counts.get("icmp", 0.0))
            features[bin_idx, 6] = float(bytes_sent.std()) if len(bytes_sent) > 1 else 0.0
            features[bin_idx, 7] = float(sub["dst_port"].nunique()) if "dst_port" in sub else 0.0
            features[bin_idx, 8] = float(durations.mean()) if len(durations) else 0.0
            features[bin_idx, 9] = float(durations.max()) if len(durations) else 0.0
            features[bin_idx, 10] = float((bytes_recv.sum() + 1.0) / (bytes_sent.sum() + 1.0))
            features[bin_idx, 11] = self._shannon_entropy(sub["src_port"].to_numpy(dtype=float)) if "src_port" in sub else 0.0
            features[bin_idx, 12] = float(sub["dst_host"].nunique()) if "dst_host" in sub else 0.0
            features[bin_idx, 13] = float(bytes_sent.mean()) if len(bytes_sent) else 0.0
            features[bin_idx, 14] = float(bytes_sent.max() / (bytes_sent.sum() + 1.0)) if len(bytes_sent) else 0.0
            if "dst_port" in sub:
                suspicious = sub["dst_port"].isin([22, 445, 3389]).mean()
                features[bin_idx, 15] = float(suspicious)

        return features

    @staticmethod
    def _shannon_entropy(values: np.ndarray) -> float:
        if values.size == 0:
            return 0.0
        _, counts = np.unique(values, return_counts=True)
        probs = counts / counts.sum()
        return float(-(probs * np.log2(probs + 1e-10)).sum())


class PreprocessingPipeline:
    """Orchestrate data loading, feature extraction, graph building, and windows."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        prep_cfg = config.get("preprocessing", {})
        self.window_size_s = float(prep_cfg.get("window_size_s", 60))
        self.stride_s = float(prep_cfg.get("stride_s", 10))
        self.kl_threshold = float(prep_cfg.get("kl_drift_threshold", 0.15))

        self.feature_extractor = FeatureExtractor()
        self.graph_constructor = GraphConstructor()
        self.normalizer = DomainAdaptiveNormalizer(kl_threshold=self.kl_threshold)
        self.window_builder = SlidingWindowBuilder(self.window_size_s, self.stride_s)

    def run(
        self,
        data_source: DataSourceInterface,
        fit_normalizer: bool = True,
    ) -> Tuple[GraphSnapshot, List[WindowSample]]:
        logger.info("[L2] Loading logs from source_domain='%s'", data_source.source_domain)
        auth_df = data_source.load_auth_logs()
        flow_df = data_source.load_network_flows()
        proc_df = data_source.load_process_logs()

        logger.info("[L2] Extracting features")
        host_features, edges = self.feature_extractor.extract(auth_df, flow_df, proc_df)

        logger.info("[L2] Building graph (%d nodes, %d edges)", len(host_features), len(edges))
        snapshot = self.graph_constructor.build(host_features, edges, source_domain=data_source.source_domain)

        x_numpy = snapshot.pyg_data.x.detach().cpu().numpy()
        if x_numpy.shape[0] > 0:
            if fit_normalizer:
                self.normalizer.fit(x_numpy, data_source.source_domain)
            normalized = self.normalizer.transform(x_numpy, data_source.source_domain)
            snapshot.pyg_data.x = torch.tensor(normalized, dtype=torch.float32)
            snapshot.domain_stats = {
                "node_count": int(snapshot.pyg_data.num_nodes),
                "feature_dim": int(snapshot.pyg_data.x.shape[1]),
            }

        logger.info("[L2] Building LSTM sliding windows")
        windows = self.window_builder.build(flow_df, source_domain=data_source.source_domain)
        logger.info("[L2] Generated %d window samples.", len(windows))
        return snapshot, windows

    def save_processed(self, snapshot: GraphSnapshot, windows: List[WindowSample], out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(snapshot.pyg_data, os.path.join(out_dir, "graph.pt"))
        with open(os.path.join(out_dir, "host_index.json"), "w", encoding="utf-8") as handle:
            json.dump(snapshot.host_index, handle, indent=2)
        with open(os.path.join(out_dir, "windows.pkl"), "wb") as handle:
            pickle.dump(windows, handle)
        with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "timestamp_start": snapshot.timestamp_start,
                    "timestamp_end": snapshot.timestamp_end,
                    "source_domain": snapshot.source_domain,
                    "domain_stats": snapshot.domain_stats or {},
                },
                handle,
                indent=2,
            )
        logger.info("[L2] Preprocessed data saved to %s", out_dir)

    def load_processed(self, out_dir: str) -> Tuple[GraphSnapshot, List[WindowSample]]:
        graph_data = torch.load(os.path.join(out_dir, "graph.pt"), map_location="cpu", weights_only=False)
        with open(os.path.join(out_dir, "host_index.json"), "r", encoding="utf-8") as handle:
            host_index = json.load(handle)
        with open(os.path.join(out_dir, "windows.pkl"), "rb") as handle:
            windows = pickle.load(handle)
        metadata_path = os.path.join(out_dir, "metadata.json")
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        snapshot = GraphSnapshot(
            pyg_data=graph_data,
            host_index=host_index,
            timestamp_start=float(metadata.get("timestamp_start", 0.0)),
            timestamp_end=float(metadata.get("timestamp_end", 0.0)),
            source_domain=str(metadata.get("source_domain", "lmd2023")),
            domain_stats=metadata.get("domain_stats"),
        )
        return snapshot, windows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(DEFAULT_CONFIG_PATH)
    sim_cfg = cfg.get("simulation", {})
    source = LMD2023DataSource(cfg["data"]["lmd2023_dir"], synthetic_cfg=sim_cfg)
    pipeline = PreprocessingPipeline(cfg)
    graph_snapshot, window_samples = pipeline.run(source, fit_normalizer=True)
    print(f"Graph nodes: {graph_snapshot.pyg_data.num_nodes}, edges: {graph_snapshot.pyg_data.num_edges}")
    print(f"LSTM windows: {len(window_samples)}")
    print("layer2_preprocessing.py: OK")
