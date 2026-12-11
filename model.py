"""Shared model definition, data splits and preprocessing."""
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
PIXEL_MAX = 16.0  # scikit-learn digits store pixel intensities as integers 0..16
N_PIXELS = 64


class DigitNet(nn.Module):
    """Feed-forward network: 64 -> 128 -> 64 -> 10 with ReLU and dropout."""

    def __init__(self, hidden1: int = 128, hidden2: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_PIXELS, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, 10),
        )

    def forward(self, x):
        return self.net(x)


def normalise(pixels) -> np.ndarray:
    """Scale raw 0..16 pixel values into 0..1 float32."""
    return (np.asarray(pixels, dtype=np.float32) / PIXEL_MAX).reshape(-1, N_PIXELS)


def make_splits(seed: int = SEED):
    """Stratified 70 / 15 / 15 train / validation / test split (indices)."""
    data = load_digits()
    idx = np.arange(len(data.target))
    train_val, test = train_test_split(
        idx, test_size=0.15, stratify=data.target, random_state=seed)
    train, val = train_test_split(
        train_val, test_size=0.15 / 0.85, stratify=data.target[train_val], random_state=seed)
    return data, train, val, test
