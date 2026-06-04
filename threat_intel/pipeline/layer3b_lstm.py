"""
Layer 3B - LSTM Anomaly Detector
================================
Sequence model for bursty DDoS, replay, and malware-like traffic windows.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from threat_intel.pipeline.layer2_preprocessing import WindowSample
from threat_intel.runtime import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)


@dataclass
class LSTMOutput:
    """Host-level anomaly scores and class assignments."""

    host_scores: Dict[str, float]
    host_classes: Dict[str, int]
    inference_time_s: float
    source_domain: str = "lmd2023"


class WindowDataset(Dataset):
    """Thin dataset wrapper for WindowSample sequences."""

    def __init__(self, samples: List[WindowSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Tensor, int]:
        sample = self.samples[idx]
        return sample.features, sample.label


def collate_windows(batch: List[Tuple[Tensor, int]]) -> Tuple[Tensor, Tensor]:
    features, labels = zip(*batch)
    x = torch.stack(features, dim=0)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y


class LSTMAnomalyDetector(nn.Module):
    """Bidirectional LSTM with temporal attention pooling."""

    def __init__(
        self,
        input_size: int = 16,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_size = hidden_size * 2
        self.attention = nn.Linear(lstm_out_size, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_size),
            nn.Linear(lstm_out_size, lstm_out_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_size // 2, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        lstm_out, _ = self.lstm(x)
        attention_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = (attention_weights * lstm_out).sum(dim=1)
        return self.classifier(context)

    @torch.no_grad()
    def predict(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        self.eval()
        logits = self(x)
        probabilities = F.softmax(logits, dim=-1)
        classes = probabilities.argmax(dim=-1)
        return probabilities, classes


class LSTMTrainer:
    """Training, evaluation, and checkpointing for Layer 3B."""

    def __init__(self, config: dict, device: Optional[torch.device] = None):
        self.cfg = config["lstm"]
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[LSTMAnomalyDetector] = None

    def build_model(self) -> LSTMAnomalyDetector:
        model = LSTMAnomalyDetector(
            input_size=int(self.cfg["input_features"]),
            hidden_size=int(self.cfg["hidden_size"]),
            num_layers=int(self.cfg["num_layers"]),
            num_classes=int(self.cfg["num_classes"]),
            dropout=float(self.cfg["dropout"]),
        ).to(self.device)
        self.model = model
        return model

    def _compute_class_weights(self, samples: List[WindowSample]) -> Tensor:
        labels = [sample.label for sample in samples] or [0]
        counts = np.bincount(labels, minlength=int(self.cfg["num_classes"])).astype(float)
        counts = np.where(counts == 0, 1.0, counts)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(counts)
        return torch.tensor(weights, dtype=torch.float32, device=self.device)

    def train(self, train_samples: List[WindowSample], val_samples: Optional[List[WindowSample]] = None) -> None:
        if not train_samples:
            raise ValueError("LSTM training requires at least one window sample.")
        if self.model is None:
            self.build_model()

        criterion = nn.CrossEntropyLoss(weight=self._compute_class_weights(train_samples))
        train_loader = DataLoader(
            WindowDataset(train_samples),
            batch_size=int(self.cfg["batch_size"]),
            shuffle=True,
            collate_fn=collate_windows,
            num_workers=0,
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.cfg["lr"]),
            weight_decay=float(self.cfg["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(self.cfg["epochs"]))

        epochs = int(self.cfg["epochs"])
        logger.info("[L3B] Starting LSTM training for %d epochs on %s", epochs, self.device)

        best_state = copy.deepcopy(self.model.state_dict())
        best_val_f1 = -1.0

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0.0
            batch_count = 0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                logits = self.model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
                batch_count += 1

            scheduler.step()
            avg_loss = total_loss / max(1, batch_count)
            val_suffix = ""
            if val_samples:
                metrics = self.evaluate(val_samples)
                if metrics["macro_f1"] >= best_val_f1:
                    best_val_f1 = metrics["macro_f1"]
                    best_state = copy.deepcopy(self.model.state_dict())
                val_suffix = f"  val_macro_f1={metrics['macro_f1']:.4f}"

            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                logger.info("[L3B] Epoch %d/%d  loss=%.4f%s", epoch, epochs, avg_loss, val_suffix)

        self.model.load_state_dict(best_state)
        self.save_checkpoint()

    def evaluate(self, samples: List[WindowSample]) -> Dict[str, float | list[float]]:
        if self.model is None:
            raise RuntimeError("Model not trained or loaded.")
        if not samples:
            return {
                "accuracy": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
                "macro_f1": 0.0,
                "per_class_f1": [],
                "inference_time_s": 0.0,
            }

        loader = DataLoader(
            WindowDataset(samples),
            batch_size=int(self.cfg["batch_size"]),
            shuffle=False,
            collate_fn=collate_windows,
            num_workers=0,
        )

        all_predictions: list[int] = []
        all_labels: list[int] = []
        t0 = time.perf_counter()

        self.model.eval()
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                _, predictions = self.model.predict(x_batch)
                all_predictions.extend(predictions.cpu().tolist())
                all_labels.extend(y_batch.tolist())

        elapsed = time.perf_counter() - t0
        sample_count = len(all_predictions)
        if sample_count >= 1000 and elapsed > float(self.cfg["latency_target_s"]):
            logger.warning(
                "[L3B] Inference latency %.3fs exceeds %.1fs target for %d windows.",
                elapsed,
                self.cfg["latency_target_s"],
                sample_count,
            )

        accuracy = sum(int(pred == label) for pred, label in zip(all_predictions, all_labels)) / max(1, sample_count)
        num_classes = int(self.cfg["num_classes"])
        tp = np.zeros(num_classes)
        fp = np.zeros(num_classes)
        fn = np.zeros(num_classes)

        for pred, label in zip(all_predictions, all_labels):
            if pred == label:
                tp[label] += 1
            else:
                fp[pred] += 1
                fn[label] += 1

        precision = tp / np.maximum(1, tp + fp)
        recall = tp / np.maximum(1, tp + fn)
        f1 = 2 * precision * recall / np.maximum(1e-9, precision + recall)

        return {
            "accuracy": float(accuracy),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "per_class_f1": f1.tolist(),
            "inference_time_s": elapsed,
        }

    @torch.no_grad()
    def infer(self, samples: List[WindowSample]) -> LSTMOutput:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call train() or load_checkpoint() first.")
        if not samples:
            return LSTMOutput(host_scores={}, host_classes={}, inference_time_s=0.0)

        loader = DataLoader(
            WindowDataset(samples),
            batch_size=int(self.cfg["batch_size"]),
            shuffle=False,
            collate_fn=collate_windows,
            num_workers=0,
        )

        probabilities: list[list[float]] = []
        classes: list[int] = []
        t0 = time.perf_counter()

        self.model.eval()
        for x_batch, _ in loader:
            x_batch = x_batch.to(self.device)
            batch_probs, batch_classes = self.model.predict(x_batch)
            probabilities.extend(batch_probs.cpu().tolist())
            classes.extend(batch_classes.cpu().tolist())

        elapsed = time.perf_counter() - t0
        host_max_score: Dict[str, float] = {}
        host_max_class: Dict[str, int] = {}
        for sample, probs, pred_class in zip(samples, probabilities, classes):
            anomaly_score = 1.0 - probs[0]
            if sample.host_id not in host_max_score or anomaly_score > host_max_score[sample.host_id]:
                host_max_score[sample.host_id] = float(anomaly_score)
                host_max_class[sample.host_id] = int(pred_class)

        return LSTMOutput(
            host_scores=host_max_score,
            host_classes=host_max_class,
            inference_time_s=elapsed,
            source_domain=samples[0].source_domain,
        )

    def save_checkpoint(self) -> None:
        if self.model is None:
            return
        checkpoint_path = self.cfg["checkpoint_path"]
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "input_size": self.model.input_size,
            "num_classes": self.model.num_classes,
        }
        torch.save(payload, checkpoint_path)
        logger.info("[L3B] Checkpoint saved to %s", checkpoint_path)

    def load_checkpoint(self) -> None:
        checkpoint_path = self.cfg["checkpoint_path"]
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.build_model()
        if isinstance(payload, dict) and "state_dict" in payload:
            self.model.load_state_dict(payload["state_dict"])
        else:
            self.model.load_state_dict(payload)
        self.model.eval()
        logger.info("[L3B] Checkpoint loaded from %s", checkpoint_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(DEFAULT_CONFIG_PATH)
    cfg["lstm"]["epochs"] = 1

    rng = np.random.default_rng(42)
    synthetic_samples = [
        WindowSample(
            host_id=f"host_{index % 8}",
            features=torch.randn(16, 16),
            label=int(rng.integers(0, 4)),
            timestamp_start=float(index * 10),
        )
        for index in range(96)
    ]
    train_samples = synthetic_samples[:64]
    val_samples = synthetic_samples[64:80]
    test_samples = synthetic_samples[80:]

    trainer = LSTMTrainer(cfg)
    trainer.train(train_samples, val_samples)
    metrics = trainer.evaluate(test_samples)
    output = trainer.infer(test_samples)
    print(metrics)
    print(f"Sample scores: {list(output.host_scores.items())[:3]}")
    print("layer3b_lstm.py: OK")
