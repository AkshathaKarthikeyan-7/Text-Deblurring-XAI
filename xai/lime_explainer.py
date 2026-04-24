"""
xai/lime_explainer.py
LIME (Local Interpretable Model-agnostic Explanations) for the deblurring model.

Perturbs superpixel segments of the input image and trains a local linear
model to explain which regions the diffusion model relies on most.
"""

import numpy as np
import torch
from sklearn.linear_model import Ridge
from skimage.segmentation import slic


class LIMETextExplainer:
    """
    LIME explainer adapted for image-to-image (deblurring) models.

    Instead of a classification probability, we use the MSE between
    the model's output on the perturbed input vs. the baseline output
    as the "prediction" to explain.

    Parameters
    ----------
    model       : trained U-Net (the noise predictor)
    device      : torch device
    n_segments  : number of superpixel segments
    n_samples   : perturbation samples for local fitting
    batch_size  : inference batch size for perturbations
    """

    def __init__(self, model: torch.nn.Module, device: str = "cpu",
                 n_segments: int = 20, n_samples: int = 150,
                 batch_size: int = 16):
        self.model = model
        self.device = device
        self.n_segments = n_segments
        self.n_samples = n_samples
        self.batch_size = batch_size

    def _to_numpy(self, t: torch.Tensor) -> np.ndarray:
        """(1, H, W) [-1, 1] → (H, W) [0, 1]."""
        return ((t.squeeze().cpu().float() + 1) / 2).clamp(0, 1).numpy()

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        """(H, W) [0, 1] → (1, 1, H, W) [-1, 1]."""
        t = torch.from_numpy(arr).float() * 2 - 1
        return t.unsqueeze(0).unsqueeze(0).to(self.device)

    def _segment(self, img_np: np.ndarray) -> np.ndarray:
        """SLIC superpixel segmentation on grayscale image."""
        return slic(img_np, n_segments=self.n_segments, compactness=0.1,
                    sigma=1, start_label=0, channel_axis=None)

    def _perturb(self, img_np: np.ndarray, segments: np.ndarray,
                 mask: np.ndarray) -> np.ndarray:
        """Zero out segments where mask == 0 (replace with mean pixel)."""
        perturbed = img_np.copy()
        fill = img_np.mean()
        for seg_idx, keep in enumerate(mask):
            if not keep:
                perturbed[segments == seg_idx] = fill
        return perturbed

    @torch.no_grad()
    def _model_output(self, condition: torch.Tensor,
                      t_scalar: int = 0) -> torch.Tensor:
        """Run one forward pass and return the reconstruction."""
        t = torch.tensor([t_scalar], device=self.device)
        # At t=0 the model acts as a direct denoiser
        noise_input = torch.zeros_like(condition)
        return self.model(noise_input, t, condition)

    def explain(self, condition: torch.Tensor,
                t_scalar: int = 0) -> np.ndarray:
        """
        Run LIME explanation.

        Parameters
        ----------
        condition : (1, 1, H, W) blurry image tensor in [-1, 1]
        t_scalar  : diffusion timestep to explain at

        Returns
        -------
        importance_map : (H, W) float array in [0, 1]
                         positive = segments that help reconstruction
        """
        img_np = self._to_numpy(condition)
        segments = self._segment(img_np)
        n_segs = segments.max() + 1

        # Baseline output (with full unperturbed condition)
        baseline_out = self._model_output(condition.to(self.device), t_scalar)

        # Sample random masks
        rng = np.random.default_rng(42)
        masks = rng.integers(0, 2, size=(self.n_samples, n_segs))

        # Compute model response for each perturbed input
        responses = []
        batch_conditions = []
        batch_masks_idx = []

        for i, mask in enumerate(masks):
            perturbed_np = self._perturb(img_np, segments, mask)
            perturbed_t = self._to_tensor(perturbed_np)
            batch_conditions.append(perturbed_t)
            batch_masks_idx.append(i)

            if len(batch_conditions) == self.batch_size or i == self.n_samples - 1:
                batch = torch.cat(batch_conditions, dim=0)
                t_batch = torch.zeros(len(batch), dtype=torch.long, device=self.device)
                noise_batch = torch.zeros_like(batch)
                outs = self.model(noise_batch, t_batch, batch)

                for out in outs:
                    mse = torch.mean((out - baseline_out.squeeze()) ** 2).item()
                    # Negate: lower MSE (closer to baseline) = higher importance
                    responses.append(-mse)

                batch_conditions = []
                batch_masks_idx = []

        # Fit ridge regression: masks → response
        X = masks.astype(np.float32)
        y = np.array(responses, dtype=np.float32)
        lr = Ridge(alpha=1.0)
        lr.fit(X, y)

        # Coefficients = per-segment importance
        coefs = lr.coef_

        # Build pixel-level importance map
        importance_map = np.zeros_like(img_np, dtype=np.float32)
        for seg_idx, coef in enumerate(coefs):
            importance_map[segments == seg_idx] = coef

        # Normalise to [0, 1]
        importance_map -= importance_map.min()
        if importance_map.max() > 0:
            importance_map /= importance_map.max()

        return importance_map.astype(np.float32)
