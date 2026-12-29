"""Stage-wise confidence heads (paper, Eq. 2).

GAP -> Linear(C,128) -> SiLU -> Linear(128,1); sigmoid applied to the output.
Parameter counts: C=64 -> 8,449 ; C=128 -> 16,641.
"""
import torch
import torch.nn as nn


class ConfidenceHead(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, 1)

    def logits_from_pooled(self, v: torch.Tensor) -> torch.Tensor:
        """v: (B,C) globally pooled feature -> (B,) pre-sigmoid logits."""
        return self.fc2(self.act(self.fc1(v))).squeeze(-1)

    def logits(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: (B,C,H,W) -> (B,) pre-sigmoid logits."""
        return self.logits_from_pooled(feat.mean(dim=(2, 3)))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(feat))


def build_heads(device=None):
    """Return {'P3': head(64ch), 'P4': head(128ch)}."""
    heads = nn.ModuleDict({"P3": ConfidenceHead(64), "P4": ConfidenceHead(128)})
    return heads.to(device) if device is not None else heads


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
