import torch
from torch import nn


@torch.enable_grad()
def gradcam_embedding(model: nn.Module, image: torch.Tensor,
                      target_embedding_index: int = 0) -> torch.Tensor:
    """Simple gradient-weighted CAM for the last convolutional feature map."""
    model.eval()
    conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            conv = module
    if conv is None:
        raise RuntimeError("No Conv2d layer is available for Grad-CAM.")
    activations = []
    gradients = []

    def save_activation(_module, _inputs, output):
        activations.append(output)
    handle_a = conv.register_forward_hook(save_activation)
    handle_g = conv.register_full_backward_hook(
        lambda _module, _grad_input, grad_output: gradients.append(grad_output[0])
    )
    image = image.unsqueeze(0).requires_grad_(True)
    embedding = model(image)
    target = embedding[0, target_embedding_index]
    model.zero_grad()
    target.backward()
    handle_a.remove()
    handle_g.remove()
    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations[0]).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)
    cam -= cam.min()
    cam /= cam.max().clamp_min(1e-8)
    return cam[0, 0].detach().cpu()
