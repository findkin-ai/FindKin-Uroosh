from pathlib import Path

import torch
from torch import nn


class BaselineClassifier(nn.Module):
    def __init__(self, num_classes: int, image_size: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * image_size * image_size, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)


class FindKinEmbedding(nn.Module):
    def __init__(self, embedding_dim: int = 128, spatial_bins: int = 1):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(spatial_bins),
            nn.Flatten(),
            nn.Linear(128 * spatial_bins ** 2, embedding_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        embeddings = self.backbone(images)
        return nn.functional.normalize(embeddings, p=2, dim=1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, embedding_dim: int = 128) -> "FindKinEmbedding":
        model = cls(embedding_dim)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model


class ResNet18Embedding(nn.Module):
    """ImageNet-pretrained torchvision ResNet18 transfer-learning backbone."""

    def __init__(self, embedding_dim: int = 128, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Linear(512, embedding_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        embeddings = self.projection(self.backbone(images))
        return nn.functional.normalize(embeddings, p=2, dim=1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
