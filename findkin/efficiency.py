import time

import torch
import torch.nn.utils.prune as prune
from pathlib import Path
from copy import deepcopy


@torch.inference_mode()
def measure_latency(model: torch.nn.Module, batch_size: int = 1,
                    image_size: int = 128, repeats: int = 20) -> dict:
    model.eval()
    sample = torch.zeros(batch_size, 3, image_size, image_size)
    model(sample)
    start = time.perf_counter()
    for _ in range(repeats):
        model(sample)
    elapsed = time.perf_counter() - start
    parameter_count = sum(p.numel() for p in model.parameters())
    return {
        "parameter_count": parameter_count,
        "batch_size": batch_size,
        "mean_ms": elapsed / repeats * 1000.0,
        "throughput_per_second": batch_size * repeats / elapsed,
    }


def dynamic_quantization(model: torch.nn.Module) -> torch.nn.Module:
    quantizable = deepcopy(model)
    return torch.ao.quantization.quantize_dynamic(
        quantizable, {torch.nn.Linear}, dtype=torch.qint8
    )


def structured_pruning(model: torch.nn.Module, amount: float = 0.25) -> torch.nn.Module:
    pruned = deepcopy(model)
    for module in pruned.modules():
        if isinstance(module, torch.nn.Conv2d) or isinstance(module, torch.nn.Linear):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return pruned


def model_size_mb(model: torch.nn.Module) -> float:
    parameter_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (parameter_size + buffer_size) / (1024 * 1024)
