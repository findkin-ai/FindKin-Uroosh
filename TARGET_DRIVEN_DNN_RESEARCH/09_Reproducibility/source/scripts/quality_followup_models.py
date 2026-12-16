"""PyTorch models and matched validation recipes for the quality follow-up."""
from copy import deepcopy

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.nn.functional import interpolate
from torchvision.models import efficientnet_b0, mobilenet_v3_small, resnet18

from scripts.quality_followup_data import SEED
from scripts.quality_study_data import digest
from scripts.run_quality_study import QualityCNN


BATCH = 48
WEIGHTS = {
    "ResNet18": (resnet18, "resnet18-f37072fd.pth", "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "MobileNetV3-Small": (mobilenet_v3_small, "mobilenet_v3_small-047dcff4.pth", "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"),
    "EfficientNet-B0": (efficientnet_b0, "efficientnet_b0_rwightman-7f5810bc.pth", "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"),
}


class TextureCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(288, 4),
        )


def make_parts(family, directory, pretrained=True):
    constructor, filename, checksum = WEIGHTS[family]
    torch.manual_seed(SEED)
    model = constructor(weights=None)
    if pretrained:
        path = directory / filename
        if digest(path) != checksum:
            raise ValueError(f"Pretrained checkpoint checksum mismatch: {filename}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if family == "ResNet18":
        prefix, tail, dimension = nn.Sequential(*list(model.children())[:-1]), nn.Flatten(), 512
    elif family == "MobileNetV3-Small":
        prefix, tail, dimension = model.features[:-2], nn.Sequential(model.features[-2:], model.avgpool, nn.Flatten()), 576
    else:
        prefix, tail, dimension = model.features, nn.Sequential(model.avgpool, nn.Flatten()), 1280
    return prefix.eval().requires_grad_(False), tail.eval().requires_grad_(False), dimension


def transform(images, width, pretrained=False):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float() / 255
    if x.shape[-1] != width:
        x = interpolate(x, size=(width, width), mode="bilinear", align_corners=False, antialias=True)
    if pretrained:
        mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x


@torch.no_grad()
def encode(model, inputs):
    model.eval()
    return torch.cat([model(part) for part in inputs.split(BATCH)])


def linear_head(in_features, probability=0):
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Dropout(probability), nn.Linear(in_features, 4))


def fit(model, train, y, validation, v, *, epochs, lr, schedule=False, flipped=None, tail_lr=None):
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    labels, val_labels = torch.from_numpy(y), torch.from_numpy(v)
    parameters = model.parameters() if tail_lr is None else [
        {"params": model[0].parameters(), "lr": tail_lr},
        {"params": model[1].parameters(), "lr": lr},
    ]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0) if schedule else None
    criterion = nn.CrossEntropyLoss()
    history, best, best_f1 = [], 0, -1
    for ep in range(1, epochs + 1):
        model.train()
        if tail_lr is not None:
            # BatchNorm keeps the pretrained running statistics during late-block adaptation.
            for layer in model[0].modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        for ids in torch.randperm(len(y), generator=generator).split(BATCH):
            x = train[ids]
            if flipped is not None:
                choose = torch.rand(len(ids), generator=generator) < .5
                x[choose] = flipped[ids[choose]]
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), labels[ids]).backward()
            optimizer.step()
        a, b = encode(model, train), encode(model, validation)
        score = float(f1_score(v, b.argmax(1).numpy(), average="macro", zero_division=0))
        history.append({"epoch": ep, "train_loss": criterion(a, labels).item(),
                        "validation_loss": criterion(b, val_labels).item(),
                        "train_accuracy": float(np.mean(a.argmax(1).numpy() == y)),
                        "validation_accuracy": float(np.mean(b.argmax(1).numpy() == v)),
                        "validation_macro_f1": score, "head_lr": optimizer.param_groups[-1]["lr"]})
        if score > best_f1:
            best, best_f1, saved = ep, score, deepcopy(model.state_dict())
        if scheduler is not None:
            scheduler.step()
    model.load_state_dict(saved)
    model.eval()
    return {"selected_epoch": best, "validation_macro_f1": best_f1, "history": history}


def custom_model(name):
    torch.manual_seed(SEED)
    return QualityCNN() if name == "Custom CNN" else TextureCNN()
