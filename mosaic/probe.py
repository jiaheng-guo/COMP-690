"""De-leaked train-on-real, test-on-synthetic 1D-CNN downstream probe evaluation."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


class Simple1DCNNClassifier(nn.Module):
    """Three-block 1D-CNN classifier (kernels 7/5/3, channels 64/128/256) for 24h waveforms."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        hidden_channels: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        c1, c2, c3 = hidden_channels, hidden_channels * 2, hidden_channels * 4
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=7, padding=3),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(c1, c2, kernel_size=5, padding=2),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim == 3 and x.shape[1] > x.shape[2]:
            x = x.transpose(1, 2)
        return self.pool(self.features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class CGMLabFusedClassifier(nn.Module):
    """AI-READI CGM + labs probe combining the 1D-CNN waveform trunk with a 2-layer lab MLP."""

    def __init__(
        self,
        lab_dim: int = 6,
        num_classes: int = 4,
        hidden_channels: int = 64,
        lab_hidden: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.cnn = Simple1DCNNClassifier(
            in_channels=1,
            num_classes=num_classes,
            hidden_channels=hidden_channels,
            dropout=dropout,
        )
        self.lab_mlp = nn.Sequential(
            nn.Linear(2 * lab_dim, lab_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(lab_hidden, lab_hidden),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 4 + lab_hidden, num_classes),
        )

    def forward(
        self,
        series: torch.Tensor,
        lab_values: torch.Tensor,
        lab_mask: torch.Tensor,
    ) -> torch.Tensor:
        ts_feat = self.cnn.extract_features(series)
        lab_feat = self.lab_mlp(torch.cat([lab_values.float(), lab_mask.float()], dim=1))
        return self.head(torch.cat([ts_feat, lab_feat], dim=1))


def compute_auroc_auprc(
    probs: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    if num_classes == 2:
        pos_scores = probs[:, 1]
        auroc = float(roc_auc_score(labels, pos_scores))
        auprc = float(average_precision_score(labels, pos_scores))
    else:
        auroc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
        y_onehot = np.eye(num_classes)[labels]
        auprc = float(average_precision_score(y_onehot, probs, average="macro"))
    return {"auroc": auroc, "auprc": auprc}


def evaluate_downstream_probe(
    real_train_x: torch.Tensor,
    real_train_y: torch.Tensor,
    synth_test_x: torch.Tensor,
    test_y: torch.Tensor,
    real_test_x: Optional[torch.Tensor] = None,
    num_classes: int = 2,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Train 1D-CNN probe on real training windows and score synthetic held-out windows."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    synth_aurocs, synth_auprcs = [], []
    real_aurocs, real_auprcs = [], []

    train_ds = TensorDataset(real_train_x.float(), real_train_y.long())

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

        probe = Simple1DCNNClassifier(in_channels=1, num_classes=num_classes).to(device)
        opt = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()

        probe.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = criterion(probe(bx), by)
                loss.backward()
                opt.step()

        probe.eval()
        with torch.no_grad():
            logits_syn = probe(synth_test_x.float().to(device))
            probs_syn = torch.softmax(logits_syn, dim=-1).cpu().numpy()
            m_syn = compute_auroc_auprc(probs_syn, test_y.cpu().numpy(), num_classes=num_classes)
            synth_aurocs.append(m_syn["auroc"])
            synth_auprcs.append(m_syn["auprc"])

            if real_test_x is not None:
                logits_real = probe(real_test_x.float().to(device))
                probs_real = torch.softmax(logits_real, dim=-1).cpu().numpy()
                m_real = compute_auroc_auprc(probs_real, test_y.cpu().numpy(), num_classes=num_classes)
                real_aurocs.append(m_real["auroc"])
                real_auprcs.append(m_real["auprc"])

    summary = {
        "synth_auroc_mean": float(np.mean(synth_aurocs)),
        "synth_auroc_std": float(np.std(synth_aurocs)),
        "synth_auprc_mean": float(np.mean(synth_auprcs)),
        "synth_auprc_std": float(np.std(synth_auprcs)),
    }
    if real_aurocs:
        summary["real_valid_auroc_mean"] = float(np.mean(real_aurocs))
        summary["real_valid_auprc_mean"] = float(np.mean(real_auprcs))
    return summary
