import torch
import torch.nn as nn
from src.features import FEATURE_DIM


class VoxFilter1DCNN(nn.Module):
    """Lightweight 1D-CNN (~255k params) for 1-second 8 kHz LFCC deepfake detection."""

    def __init__(self, in_channels: int = FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(192, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
        )
        # Statistics pooling (mean + std) -> 384 features
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(192 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, 60, 101)
        h = self.net(x)
        mean = h.mean(dim=-1)
        std = h.std(dim=-1, unbiased=False)
        pooled = torch.cat([mean, std], dim=-1)
        return self.classifier(pooled).squeeze(-1)  # raw logit (1.0 = Deepfake, 0.0 = Real)