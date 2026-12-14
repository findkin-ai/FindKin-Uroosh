import torch
from torch import nn
from torch.nn import functional as F


def cross_entropy_loss(logits: torch.Tensor, labels: torch.Tensor,
                       smoothing: float = 0.0,
                       class_weights: torch.Tensor | None = None) -> torch.Tensor:
    return F.cross_entropy(logits, labels, weight=class_weights,
                           label_smoothing=smoothing)


class ContrastiveLoss(nn.Module):
    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(embeddings)
        similarity = normalized @ normalized.t()
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        positive = similarity[same & ~eye]
        negative = similarity[(~same) & ~eye]
        positive_loss = (1.0 - positive).mean() if positive.numel() else embeddings.sum() * 0
        negative_loss = F.relu(negative - self.margin + 1.0).mean() if negative.numel() else embeddings.sum() * 0
        return positive_loss + negative_loss
