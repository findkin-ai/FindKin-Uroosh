import torch
import io
from PIL import Image


def corruption(images: torch.Tensor, mode: str = "blur", strength: float = 1.0) -> torch.Tensor:
    if mode == "blur":
        kernel = max(1, int(strength))
        if kernel % 2 == 0:
            kernel += 1
        padding = kernel // 2
        weight = torch.ones((1, 1, kernel, kernel), device=images.device) / (kernel * kernel)
        weight = weight.expand(images.shape[1], 1, kernel, kernel)
        return torch.nn.functional.conv2d(images, weight, padding=padding, groups=images.shape[1])
    if mode == "noise":
        return torch.clamp(images + torch.randn_like(images) * 0.1 * strength, 0.0, 1.0)
    if mode == "brightness":
        return torch.clamp(images * (1.0 - 0.25 * strength), 0.0, 1.0)
    if mode == "low_light":
        return torch.clamp(images * (1.0 - 0.35 * strength), 0.0, 1.0)
    if mode == "jpeg":
        quality = max(10, int(95 - 40 * strength))
        output = []
        for image in images:
            array = (image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
            pil = Image.fromarray(array)
            buffer = io.BytesIO()
            pil.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            restored = torch.from_numpy(
                __import__("numpy").asarray(Image.open(buffer).convert("RGB"), dtype="float32")
            ).permute(2, 0, 1) / 255.0
            output.append(restored)
        return torch.stack(output).to(images.device)
    if mode == "occlusion":
        out = images.clone()
        fraction = min(0.75, 0.15 * strength)
        h, w = out.shape[-2:]
        block_h = max(1, int(h * fraction))
        block_w = max(1, int(w * fraction))
        out[:, :, h // 2 - block_h // 2:h // 2 + block_h // 2,
            w // 2 - block_w // 2:w // 2 + block_w // 2] = 0
        return out
    raise ValueError(f"Unknown corruption mode: {mode}")
