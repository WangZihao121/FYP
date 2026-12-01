"""Shared 1D CNN and FixMatch objective for standardized HAR signals."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import ACTIVITIES, CHANNELS


class ActivityCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv1d(len(CHANNELS), 32, 7, padding=3),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, len(ACTIVITIES)),
        )


def augment(x, *, strong=False):
    """Use one amplitude factor and (when strong) one mask per window."""
    noise, scaling = (0.08, 0.15) if strong else (0.02, 0.05)
    scale = 1 + scaling * (2 * torch.rand(len(x), 1, 1, device=x.device) - 1)
    transformed = x * scale + noise * torch.randn_like(x)
    if strong:
        width = 12
        starts = torch.randint(0, x.shape[-1] - width + 1, (len(x), 1), device=x.device)
        positions = torch.arange(x.shape[-1], device=x.device)
        mask = (positions >= starts) & (positions < starts + width)
        transformed = transformed.masked_fill(mask[:, None, :], 0)
    return transformed


def fixmatch_loss(model, x, threshold):
    with torch.no_grad():
        confidence, pseudo = model(augment(x)).softmax(dim=1).max(dim=1)
        accepted = confidence >= threshold
    loss = F.cross_entropy(model(augment(x, strong=True)), pseudo, reduction="none")
    return (accepted * loss).mean(), accepted.sum().item()
