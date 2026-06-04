"""
Layer 4 - Graph Correlation Engine
==================================
Cluster, correlate, and deduplicate unified alerts into attack chains.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set

import networkx as nx
import numpy as np
from sklearn.cluster import DBSCAN

from threat_intel.pipeline.layer35_fusion_gate import UnifiedAlert
from threat_intel.runtime import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)


@dataclass
class AttackChain:
    """A correlated chain of related alerts."""

    chain_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    root_cause: str = ""
    alerts: List[UnifiedAlert] = field(default_factory=list)
    cluster_id: int = -1
    combined_score: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    rag_context: Optional[str] = None
    quarantined: bool = False

    def to_text_description(self) -> str:
        nodes = ", ".join(self.graph.nodes())
        edges = ", ".join(f"{src}->{dst}" for src, dst in list(self.graph.edges())[:10])
        return (
            f"Attack chain {self.chain_id} | root={self.root_cause} | score={self.combined_score:.3f} | "
            f"nodes=[{nodes}] | edges=[{edges}] | cluster={self.cluster_id} | quarantined={self.quarantined}"
        )

    def to_dict(self) -> dict:
        return {
            "chain_id": self.chain_id,
            "root_cause": self.root_cause,
            "cluster_id": self.cluster_id,
            "combined_score": self.combined_score,
            "timestamp": self.timestamp,
            "quarantined": self.quarantined,
            "nodes": list(self.graph.nodes(data=True)),
            "edges": list(self.graph.edges(data=True)),
            "alerts": [
                {
                    "alert_id": alert.alert_id,
                    "host_id": alert.host_id,
                    "score": alert.combined_score,
                    "severity": alert.severity,
                    "action": alert.recommended_action,
                    "timestamp": alert.timestamp,
                    "source_domain": alert.source_domain,
                    "anomaly_class": alert.anomaly_class,
                }
                for alert in self.alerts
            ],
        }


class CorrelationEngine:
    """Build attack chains from unified alerts and collect feedback."""

    def __init__(self, config: dict, fp_log_path: str = "feedback/fp_log.jsonl"):
        corr_cfg = config["correlation"]
        self.time_proximity_s = float(corr_cfg["time_proximity_s"])
        self.ged_node_limit = int(corr_cfg["ged_node_limit"])
        self.dbscan_eps = float(corr_cfg["dbscan_eps_s"])
        self.dbscan_min_samples = int(corr_cfg["dbscan_min_samples"])
        self.fp_log_path = fp_log_path
        os.makedirs(os.path.dirname(fp_log_path) or ".", exist_ok=True)

    def correlate(self, alerts: List[UnifiedAlert]) -> List[AttackChain]:
        if not alerts:
            return []
        logger.info("[L4] Correlating %d alerts", len(alerts))

        cluster_labels = self._dbscan_cluster(alerts)
        clusters: Dict[int, List[UnifiedAlert]] = {}
        for alert, label in zip(alerts, cluster_labels):
            clusters.setdefault(int(label), []).append(alert)

        raw_chains: List[AttackChain] = []
        for cluster_id, cluster_alerts in clusters.items():
            raw_chains.extend(self._build_chains(cluster_alerts, cluster_id))

        deduped = self._deduplicate(raw_chains)
        logger.info("[L4] Produced %d chains after deduplication.", len(deduped))
        return deduped

    def mark_false_positive(self, alert_id: str) -> None:
        record = {
            "alert_id": alert_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "false_positive",
        }
        with open(self.fp_log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logger.info("[L4] Logged false positive for alert_id=%s", alert_id)

    def _dbscan_cluster(self, alerts: List[UnifiedAlert]) -> np.ndarray:
        timestamps = np.array([self._parse_timestamp(alert.timestamp) for alert in alerts], dtype=float).reshape(-1, 1)
        model = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples, metric="euclidean")
        return model.fit_predict(timestamps)

    def _build_chains(self, alerts: List[UnifiedAlert], cluster_id: int) -> List[AttackChain]:
        adjacency: Dict[int, Set[int]] = {index: set() for index in range(len(alerts))}
        for i in range(len(alerts)):
            for j in range(i + 1, len(alerts)):
                if self._should_connect(alerts[i], alerts[j]):
                    adjacency[i].add(j)
                    adjacency[j].add(i)

        chains: List[AttackChain] = []
        visited: Set[int] = set()
        for start in range(len(alerts)):
            if start in visited:
                continue
            queue = [start]
            component: List[int] = []
            while queue:
                node = queue.pop()
                if node in visited:
                    continue
                visited.add(node)
                component.append(node)
                queue.extend(adjacency[node] - visited)
            chains.append(self._build_single_chain([alerts[index] for index in component], cluster_id))
        return chains

    def _should_connect(self, alert_a: UnifiedAlert, alert_b: UnifiedAlert) -> bool:
        if alert_a.host_id == alert_b.host_id:
            return True
        if alert_a.source_domain != alert_b.source_domain:
            return False

        time_close = abs(self._parse_timestamp(alert_a.timestamp) - self._parse_timestamp(alert_b.timestamp)) <= self.time_proximity_s
        same_attack_family = (
            alert_a.anomaly_class is not None
            and alert_b.anomaly_class is not None
            and alert_a.anomaly_class == alert_b.anomaly_class
            and alert_a.anomaly_class != 0
        )
        both_elevated = alert_a.severity in {"critical", "high"} and alert_b.severity in {"critical", "high"}
        similar_confidence = abs(alert_a.combined_score - alert_b.combined_score) <= 0.25
        return time_close and (same_attack_family or (both_elevated and similar_confidence))

    def _build_single_chain(self, alerts: List[UnifiedAlert], cluster_id: int) -> AttackChain:
        sorted_alerts = sorted(alerts, key=lambda alert: self._parse_timestamp(alert.timestamp))
        graph = nx.DiGraph()
        for alert in sorted_alerts:
            graph.add_node(
                alert.host_id,
                score=alert.combined_score,
                severity=alert.severity,
                action=alert.recommended_action,
                conflict=alert.conflict_flag,
                alert_id=alert.alert_id,
            )

        for idx in range(len(sorted_alerts) - 1):
            src = sorted_alerts[idx]
            dst = sorted_alerts[idx + 1]
            if src.host_id == dst.host_id:
                continue
            graph.add_edge(
                src.host_id,
                dst.host_id,
                weight=(src.combined_score + dst.combined_score) / 2.0,
                delta_s=abs(self._parse_timestamp(dst.timestamp) - self._parse_timestamp(src.timestamp)),
            )

        root_candidates = [alert for alert in sorted_alerts if alert.severity in {"critical", "high"}]
        root_cause = (root_candidates[0] if root_candidates else sorted_alerts[0]).host_id if sorted_alerts else ""
        combined_score = float(np.mean([alert.combined_score for alert in sorted_alerts])) if sorted_alerts else 0.0
        quarantined = any(alert.recommended_action == "quarantine_host" for alert in sorted_alerts)

        return AttackChain(
            graph=graph,
            root_cause=root_cause,
            alerts=sorted_alerts,
            cluster_id=cluster_id,
            combined_score=combined_score,
            quarantined=quarantined,
        )

    def _deduplicate(self, chains: List[AttackChain]) -> List[AttackChain]:
        if len(chains) <= 1:
            return chains

        deduped: List[AttackChain] = []
        visited: Set[int] = set()
        for i in range(len(chains)):
            if i in visited:
                continue
            duplicate_group = [i]
            visited.add(i)
            for j in range(i + 1, len(chains)):
                if j in visited:
                    continue
                if self._are_duplicate(chains[i], chains[j]):
                    duplicate_group.append(j)
                    visited.add(j)
            best_index = max(duplicate_group, key=lambda index: chains[index].combined_score)
            deduped.append(chains[best_index])
        return deduped

    def _are_duplicate(self, chain_a: AttackChain, chain_b: AttackChain) -> bool:
        graph_a, graph_b = chain_a.graph, chain_b.graph
        node_count_a, node_count_b = graph_a.number_of_nodes(), graph_b.number_of_nodes()
        if node_count_a == 0 or node_count_b == 0:
            return node_count_a == node_count_b

        if node_count_a <= self.ged_node_limit and node_count_b <= self.ged_node_limit:
            try:
                ged = nx.graph_edit_distance(graph_a, graph_b, timeout=0.5)
                if ged is None:
                    return self._jaccard_similarity(graph_a, graph_b) > 0.8
                max_size = max(node_count_a + graph_a.number_of_edges(), node_count_b + graph_b.number_of_edges())
                similarity = 1.0 - (ged / max(1.0, max_size))
                return similarity > 0.8
            except Exception:
                return self._jaccard_similarity(graph_a, graph_b) > 0.8
        return self._jaccard_similarity(graph_a, graph_b) > 0.8

    @staticmethod
    def _jaccard_similarity(graph_a: nx.DiGraph, graph_b: nx.DiGraph) -> float:
        nodes_a = set(graph_a.nodes())
        nodes_b = set(graph_b.nodes())
        intersection = len(nodes_a & nodes_b)
        union = len(nodes_a | nodes_b)
        return intersection / max(1, union)

    @staticmethod
    def _parse_timestamp(timestamp: str) -> float:
        try:
            return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
        except Exception:
            return 0.0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(DEFAULT_CONFIG_PATH)
    engine = CorrelationEngine(cfg)
    now = datetime.now(timezone.utc)

    def make_alert(host_id: str, score: float, offset_s: int, severity: str, anomaly_class: int) -> UnifiedAlert:
        return UnifiedAlert(
            host_id=host_id,
            combined_score=score,
            sage_score=score,
            lstm_score=score,
            conflict_flag=False,
            timestamp=(now + timedelta(seconds=offset_s)).isoformat(),
            severity=severity,
            recommended_action="investigate_session_chain",
            anomaly_class=anomaly_class,
        )

    alerts = [
        make_alert("host_001", 0.92, 0, "critical", 1),
        make_alert("host_002", 0.83, 20, "high", 1),
        make_alert("host_003", 0.76, 45, "high", 1),
        make_alert("host_010", 0.44, 500, "medium", 3),
    ]
    chains = engine.correlate(alerts)
    for chain in chains:
        print(chain.to_text_description())
    print("layer4_correlation.py: OK")
