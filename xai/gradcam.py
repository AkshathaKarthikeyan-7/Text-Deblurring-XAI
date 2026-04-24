"""
xai/gradcam.py
GradCAM adapted for U-Net decoder — highlights which spatial regions
the model attends to when reconstructing sharp text from blurry input.
"""

import numpy as np
import torch
import torch.nn.functional as F
import cv2


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for image-to-image models.

    For regression / reconstruction tasks (no class scores), we use the
    sum of the output as the "score" — effectively showing which input
    regions contribute most to the reconstruction.

    Usage
    -----
    gcam = GradCAM(model, target_layer=model.up1.res.conv2)
    heatmap = gcam(blurry_tensor, timestep_tensor, condition_tensor)
    """

    def __init__(self, model: torch.nn.Module,
                 target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._gradients = None
        self._activations = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def fwd_hook(module, input, output):
            self._activations = output.detach()

        def bwd_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(fwd_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __call__(self, x_noisy: torch.Tensor, t: torch.Tensor,
                 condition: torch.Tensor,
                 target_size: tuple = None) -> np.ndarray:
        """
        Compute GradCAM heatmap.

        Parameters
        ----------
        x_noisy   : (1, 1, H, W) noisy image at timestep t
        t         : (1,) timestep tensor
        condition : (1, 1, H, W) blurry conditioning image
        target_size : (H, W) to resize heatmap to (defaults to input size)

        Returns
        -------
        heatmap : (H, W) numpy float array in [0, 1]
        """
        self.model.eval()
        x_noisy = x_noisy.requires_grad_(True)

        # Forward pass
        output = self.model(x_noisy, t, condition)

        # Scalar score: mean absolute output (reconstruction signal)
        score = output.abs().mean()

        # Backward
        self.model.zero_grad()
        score.backward()

        # GAP of gradients over spatial dims
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        # Resize to input spatial size
        if target_size is None:
            target_size = (x_noisy.shape[2], x_noisy.shape[3])
        cam = cv2.resize(cam, (target_size[1], target_size[0]),
                         interpolation=cv2.INTER_LINEAR)
        return cam.astype(np.float32)

    def __del__(self):
        self.remove_hooks()


class GradCAMPlusPlus(GradCAM):
    """
    GradCAM++ variant — weights gradients by second-order terms for
    sharper localisation. Drop-in replacement for GradCAM.
    """

    def __call__(self, x_noisy, t, condition, target_size=None):
        self.model.eval()
        x_noisy = x_noisy.requires_grad_(True)
        output = self.model(x_noisy, t, condition)
        score = output.abs().mean()
        self.model.zero_grad()
        score.backward()

        grads = self._gradients           # (1, C, h, w)
        acts = self._activations          # (1, C, h, w)

        # GradCAM++ weight formula
        grads_sq = grads ** 2
        grads_cu = grads ** 3
        alpha_num = grads_sq
        alpha_den = 2 * grads_sq + acts * grads_cu
        alpha_den = torch.where(alpha_den != 0, alpha_den,
                                torch.ones_like(alpha_den))
        alphas = alpha_num / alpha_den
        weights = (alphas * F.relu(grads)).mean(dim=(2, 3), keepdim=True)

        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        if target_size is None:
            target_size = (x_noisy.shape[2], x_noisy.shape[3])
        cam = cv2.resize(cam, (target_size[1], target_size[0]),
                         interpolation=cv2.INTER_LINEAR)
        return cam.astype(np.float32)


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.5) -> np.ndarray:
    """
    Overlay a heatmap (H×W float [0,1]) on a grayscale image (H×W [0,1]).
    Returns an RGB image (H×W×3 uint8).
    """
    import matplotlib.cm as cm
    # Colorize heatmap
    colormap = cm.get_cmap("jet")
    colored = (colormap(heatmap)[:, :, :3] * 255).astype(np.uint8)
    # Convert base to RGB
    base_rgb = np.stack([image * 255] * 3, axis=-1).astype(np.uint8)
    # Blend
    blended = (alpha * colored + (1 - alpha) * base_rgb).astype(np.uint8)
    return blended
