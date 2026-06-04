"""
Layer 3A - GraphSAGE Lateral Movement Detector
==============================================
Graph-based detector for host compromise and lateral movement patterns.
Uses PyTorch Geometric when available and falls back to a native PyTorch
GraphSAGE-style implementation otherwise.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from threat_intel.pipeline.pyg_compat import Data, PYG_AVAILABLE, SAGEConv
from threat_intel.runtime import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)


@dataclass
class GraphSAGEOutput:
    """Per-node and per-edge detector output."""

    node_scores: Dict[str, float]
    edge_scores: List[float]
    embeddings: Dict[str, List[float]]
    inference_time_s: float
    source_domain: str = "lmd2023"
    backend: str = "torch"


class FocalLoss(nn.Module):
    """Binary focal loss with a cross-entropy base."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = alpha_t.float() * (1.0 - pt) ** self.gamma * ce_loss
        if self.reduction == "sum":
            return focal.sum()
        if self.reduction == "none":
            return focal
        return focal.mean()


class GraphSAGEDetector(nn.Module):
    """GraphSAGE backbone with node and edge classification heads."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for layer_idx in range(num_layers):
            in_features = in_channels if layer_idx == 0 else hidden_channels
            self.convs.append(SAGEConv(in_features, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.node_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 2),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 2),
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        hidden = x
        for layer_idx, (conv, batch_norm) in enumerate(zip(self.convs, self.bns)):
            hidden = conv(hidden, edge_index)
            hidden = batch_norm(hidden)
            hidden = F.relu(hidden)
            if layer_idx < self.num_layers - 1:
                hidden = F.dropout(hidden, p=self.dropout, training=self.training)

        embeddings = hidden
        node_logits = self.node_head(hidden)

        if edge_index.numel() == 0:
            edge_logits = torch.zeros((0, 2), device=x.device, dtype=x.dtype)
        else:
            src_nodes, dst_nodes = edge_index[0], edge_index[1]
            edge_repr = torch.cat([hidden[src_nodes], hidden[dst_nodes]], dim=-1)
            edge_logits = self.edge_head(edge_repr)

        return node_logits, edge_logits, embeddings

    @torch.no_grad()
    def predict(self, x: Tensor, edge_index: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        self.eval()
        node_logits, edge_logits, embeddings = self(x, edge_index)
        node_probs = F.softmax(node_logits, dim=-1)[:, 1] if node_logits.numel() else torch.zeros(0, device=x.device)
        edge_probs = F.softmax(edge_logits, dim=-1)[:, 1] if edge_logits.numel() else torch.zeros(0, device=x.device)
        return node_probs, edge_probs, embeddings


class GraphSAGETrainer:
    """Training, evaluation, and checkpoint management for Layer 3A."""

    def __init__(self, config: dict, device: Optional[torch.device] = None):
        self.cfg = config["graphsage"]
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[GraphSAGEDetector] = None
        self.calibrated_threshold = float(self.cfg["confidence_threshold"])
        self.focal_loss = FocalLoss(
            gamma=float(self.cfg["focal_gamma"]),
            alpha=float(self.cfg["focal_alpha"]),
        )

    @property
    def backend_name(self) -> str:
        return "torch_geometric" if PYG_AVAILABLE else "native_torch"

    def build_model(self, in_channels: int) -> GraphSAGEDetector:
        model = GraphSAGEDetector(
            in_channels=in_channels,
            hidden_channels=int(self.cfg["hidden_channels"]),
            num_layers=int(self.cfg["num_layers"]),
            dropout=float(self.cfg["dropout"]),
        ).to(self.device)
        self.model = model
        return model

    def train(self, graph_data: Data) -> None:
        if graph_data.num_nodes == 0:
            raise ValueError("GraphSAGE training requires at least one node.")
        if self.model is None:
            self.build_model(graph_data.x.shape[1])

        graph_on_device = graph_data.to(self.device)
        train_mask = self._resolve_mask(graph_on_device, "train_mask")
        val_mask = self._resolve_mask(graph_on_device, "val_mask", default_empty=True)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.cfg["lr"]),
            weight_decay=float(self.cfg["weight_decay"]),
        )

        epochs = int(self.cfg["epochs"])
        logger.info(
            "[L3A] Starting GraphSAGE training for %d epochs on %s using %s backend.",
            epochs,
            self.device,
            self.backend_name,
        )

        best_state = copy.deepcopy(self.model.state_dict())
        best_val_f1 = -1.0

        for epoch in range(1, epochs + 1):
            self.model.train()
            optimizer.zero_grad()

            node_logits, edge_logits, _ = self.model(graph_on_device.x, graph_on_device.edge_index)
            node_targets = graph_on_device.y.clamp(0, 1)
            node_loss = self.focal_loss(node_logits[train_mask], node_targets[train_mask])

            edge_loss = torch.tensor(0.0, device=self.device)
            if getattr(graph_on_device, "edge_y", None) is not None and graph_on_device.edge_y.numel() > 0:
                edge_targets = graph_on_device.edge_y.clamp(0, 1)
                edge_loss = self.focal_loss(edge_logits, edge_targets)

            loss = node_loss + 0.35 * edge_loss
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            optimizer.step()

            val_suffix = ""
            if val_mask is not None and val_mask.any():
                metrics = self.evaluate(graph_on_device, mask=val_mask)
                if metrics["f1"] >= best_val_f1:
                    best_val_f1 = metrics["f1"]
                    best_state = copy.deepcopy(self.model.state_dict())
                val_suffix = f"  val_f1={metrics['f1']:.4f}"

            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                logger.info("[L3A] Epoch %d/%d  loss=%.4f%s", epoch, epochs, loss.item(), val_suffix)

        self.model.load_state_dict(best_state)
        calibration_mask = val_mask if val_mask is not None and val_mask.any() else train_mask
        self._calibrate_threshold(graph_on_device, calibration_mask)
        self.save_checkpoint()

    def evaluate(self, graph_data: Data, mask: Optional[Tensor] = None) -> Dict[str, float]:
        if self.model is None:
            raise RuntimeError("Model not trained or loaded.")

        graph_on_device = graph_data.to(self.device)
        eval_mask = mask.to(self.device) if mask is not None else self._resolve_mask(graph_on_device, "test_mask")
        if eval_mask is None or not eval_mask.any():
            eval_mask = torch.ones(graph_on_device.num_nodes, dtype=torch.bool, device=self.device)

        t0 = time.perf_counter()
        node_probs, edge_probs, _ = self.model.predict(graph_on_device.x, graph_on_device.edge_index)
        elapsed = time.perf_counter() - t0

        if elapsed > float(self.cfg["latency_target_s"]):
            logger.warning(
                "[L3A] Inference latency %.3fs exceeds target %.1fs for %d nodes.",
                elapsed,
                self.cfg["latency_target_s"],
                graph_on_device.num_nodes,
            )

        predictions = (node_probs > self.calibrated_threshold).long()
        targets = graph_on_device.y.clamp(0, 1)
        metrics = self._binary_metrics(predictions[eval_mask], targets[eval_mask])
        metrics["inference_time_s"] = elapsed
        metrics["mean_edge_score"] = float(edge_probs.mean().item()) if edge_probs.numel() else 0.0
        metrics["threshold"] = float(self.calibrated_threshold)
        return metrics

    @torch.no_grad()
    def infer(self, graph_data: Data, host_index: Dict[str, int]) -> GraphSAGEOutput:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call train() or load_checkpoint() first.")

        graph_on_device = graph_data.to(self.device)
        t0 = time.perf_counter()
        node_probs, edge_probs, embeddings = self.model.predict(graph_on_device.x, graph_on_device.edge_index)
        elapsed = time.perf_counter() - t0

        if elapsed > float(self.cfg["latency_target_s"]):
            logger.warning("[L3A] Inference latency %.3fs exceeds %.1fs target.", elapsed, self.cfg["latency_target_s"])

        idx_to_host = {index: host_id for host_id, index in host_index.items()}
        node_scores = {
            idx_to_host[index]: float(node_probs[index].item())
            for index in range(len(node_probs))
            if index in idx_to_host
        }
        embeddings_dict = {
            idx_to_host[index]: embeddings[index].detach().cpu().tolist()
            for index in range(len(node_probs))
            if index in idx_to_host
        }
        return GraphSAGEOutput(
            node_scores=node_scores,
            edge_scores=edge_probs.detach().cpu().tolist(),
            embeddings=embeddings_dict,
            inference_time_s=elapsed,
            backend=self.backend_name,
        )

    def save_checkpoint(self) -> None:
        if self.model is None:
            return
        checkpoint_path = self.cfg["checkpoint_path"]
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "in_channels": self.model.in_channels,
            "backend": self.backend_name,
            "threshold": self.calibrated_threshold,
        }
        torch.save(payload, checkpoint_path)
        logger.info("[L3A] Checkpoint saved to %s", checkpoint_path)

    def load_checkpoint(self, in_channels: Optional[int] = None) -> None:
        checkpoint_path = self.cfg["checkpoint_path"]
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(payload, dict) and "state_dict" in payload:
            resolved_in_channels = int(in_channels or payload.get("in_channels"))
            self.build_model(resolved_in_channels)
            self.model.load_state_dict(payload["state_dict"])
            self.calibrated_threshold = float(payload.get("threshold", self.cfg["confidence_threshold"]))
        else:
            if in_channels is None:
                raise ValueError("Legacy checkpoint load requires in_channels.")
            self.build_model(int(in_channels))
            self.model.load_state_dict(payload)
            self.calibrated_threshold = float(self.cfg["confidence_threshold"])
        self.model.eval()
        logger.info("[L3A] Checkpoint loaded from %s", checkpoint_path)

    def _resolve_mask(
        self,
        graph_data: Data,
        mask_name: str,
        default_empty: bool = False,
    ) -> Optional[Tensor]:
        mask = getattr(graph_data, mask_name, None)
        if mask is None:
            if default_empty:
                return None
            return torch.ones(graph_data.num_nodes, dtype=torch.bool, device=self.device)
        if not torch.is_tensor(mask):
            return None
        resolved = mask.to(self.device).bool()
        if default_empty and not resolved.any():
            return None
        return resolved

    @staticmethod
    def _binary_metrics(predictions: Tensor, targets: Tensor) -> Dict[str, float]:
        tp = int(((predictions == 1) & (targets == 1)).sum().item())
        fp = int(((predictions == 1) & (targets == 0)).sum().item())
        fn = int(((predictions == 0) & (targets == 1)).sum().item())
        tn = int(((predictions == 0) & (targets == 0)).sum().item())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "tn": float(tn),
        }

    def _calibrate_threshold(self, graph_data: Data, mask: Tensor) -> None:
        if self.model is None or mask is None or not mask.any():
            return
        with torch.no_grad():
            node_probs, _, _ = self.model.predict(graph_data.x, graph_data.edge_index)
        targets = graph_data.y.clamp(0, 1)[mask]
        probabilities = node_probs[mask]
        best_threshold = self.calibrated_threshold
        best_f1 = -1.0
        for threshold in torch.linspace(0.2, 0.8, steps=13, device=self.device):
            predictions = (probabilities > threshold).long()
            metrics = self._binary_metrics(predictions, targets)
            if metrics["f1"] >= best_f1:
                best_f1 = metrics["f1"]
                best_threshold = float(threshold.item())
        self.calibrated_threshold = best_threshold
        logger.info("[L3A] Calibrated confidence threshold to %.2f", self.calibrated_threshold)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(DEFAULT_CONFIG_PATH)
    cfg["graphsage"]["epochs"] = 1

    node_count, edge_count, feature_count = 64, 128, 15
    x = torch.randn(node_count, feature_count)
    edge_index = torch.randint(0, node_count, (2, edge_count))
    y = torch.randint(0, 2, (node_count,))
    edge_y = torch.randint(0, 2, (edge_count,))
    train_mask = torch.zeros(node_count, dtype=torch.bool)
    val_mask = torch.zeros(node_count, dtype=torch.bool)
    test_mask = torch.zeros(node_count, dtype=torch.bool)
    train_mask[:40] = True
    val_mask[40:52] = True
    test_mask[52:] = True

    graph = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_y=edge_y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    trainer = GraphSAGETrainer(cfg)
    trainer.train(graph)
    metrics = trainer.evaluate(graph)
    outputs = trainer.infer(graph, {f"host_{idx}": idx for idx in range(node_count)})
    print(metrics)
    print(f"Sample scores: {list(outputs.node_scores.items())[:3]}")
    print("layer3a_graphsage.py: OK")
