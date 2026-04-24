"""
xai/integrated_gradients.py
Integrated Gradients (Sundararajan et al., 2017) via Captum.

Attributes each input pixel's importance to the model's reconstruction
by integrating gradients along a straight path from a baseline (black image)
to the actual input.
"""

import numpy as np
import torch
import torch.nn.functional as F


def integrated_gradients_manual(model: torch.nn.Module,
                                x: torch.Tensor,
                                t: torch.Tensor,
                                condition: torch.Tensor,
                                baseline: torch.Tensor = None,
                                steps: int = 50) -> np.ndarray:
    """
    Manual Integrated Gradients implementation (no Captum required).

    IG(x) = (x - baseline) * ∫₀¹ ∂F(baseline + α*(x - baseline)) / ∂x  dα

    Parameters
    ----------
    model     : trained U-Net / DDPM model
    x         : (1, 1, H, W) input image in [-1, 1]
    t         : (1,) timestep tensor
    condition : (1, 1, H, W) blurry conditioning image
    baseline  : (1, 1, H, W) reference (default: all-zeros = grey image)
    steps     : Riemann sum integration steps (higher = more accurate)

    Returns
    -------
    attributions : (H, W) numpy float array (positive = helpful pixels,
                   negative = harmful pixels for reconstruction)
    """
    if baseline is None:
        baseline = torch.zeros_like(x)

    model.eval()
    x = x.detach()
    baseline = baseline.detach()

    # Build interpolated inputs: baseline → x in `steps` steps
    alphas = torch.linspace(0, 1, steps, device=x.device)
    interps = baseline + alphas[:, None, None, None] * (x - baseline)
    interps.requires_grad_(True)

    # Batch all interpolated inputs through the model
    t_batch = t.expand(steps)
    cond_batch = condition.expand(steps, -1, -1, -1)

    output = model(interps, t_batch, cond_batch)
    score = output.abs().mean()
    score.backward()

    grads = interps.grad  # (steps, 1, H, W)

    # Trapezoidal integration
    avg_grads = grads.mean(dim=0)  # (1, H, W)
    ig = (x - baseline) * avg_grads

    ig_np = ig.squeeze().cpu().detach().numpy()

    # Absolute value for importance magnitude
    ig_abs = np.abs(ig_np)
    ig_abs -= ig_abs.min()
    if ig_abs.max() > 0:
        ig_abs /= ig_abs.max()

    return ig_abs.astype(np.float32)


def integrated_gradients_captum(model: torch.nn.Module,
                                x: torch.Tensor,
                                t: torch.Tensor,
                                condition: torch.Tensor,
                                baseline: torch.Tensor = None,
                                steps: int = 50) -> np.ndarray:
    """
    Integrated Gradients using Captum library (more numerically stable).
    Falls back to manual implementation if Captum is unavailable.
    """
    try:
        from captum.attr import IntegratedGradients

        if baseline is None:
            baseline = torch.zeros_like(x)

        model.eval()

        # Captum wrapper: forward must accept only the "feature" input
        def forward_fn(inp):
            cond_expanded = condition.expand(inp.shape[0], -1, -1, -1)
            t_expanded = t.expand(inp.shape[0])
            return model(inp, t_expanded, cond_expanded).abs().mean(dim=(1, 2, 3))

        ig = IntegratedGradients(forward_fn)
        attributions = ig.attribute(
            x, baseline, n_steps=steps,
            return_convergence_delta=False
        )
        attr_np = attributions.squeeze().cpu().detach().numpy()
        attr_abs = np.abs(attr_np)
        attr_abs -= attr_abs.min()
        if attr_abs.max() > 0:
            attr_abs /= attr_abs.max()
        return attr_abs.astype(np.float32)

    except ImportError:
        return integrated_gradients_manual(model, x, t, condition, baseline, steps)


class IntegratedGradientsExplainer:
    """
    Convenient wrapper for running IG on a trained diffusion model.

    Example
    -------
    explainer = IntegratedGradientsExplainer(ddpm.model, device)
    attr_map = explainer.explain(blurry_image, timestep=250)
    """

    def __init__(self, model: torch.nn.Module, device: str = "cpu",
                 steps: int = 50, use_captum: bool = True):
        self.model = model
        self.device = device
        self.steps = steps
        self.use_captum = use_captum

    def explain(self, condition: torch.Tensor,
                timestep: int = 250,
                baseline: torch.Tensor = None) -> np.ndarray:
        """
        Explain the model's processing of `condition` at `timestep`.

        We pass a noisy version of the condition as the x_noisy input,
        which is the typical operating point mid-diffusion.
        """
        condition = condition.to(self.device)
        t = torch.tensor([timestep], device=self.device)

        # Noisy image at the given timestep (as a proxy for mid-denoising)
        noise = torch.randn_like(condition)
        x_noisy = condition + 0.3 * noise  # mild noise for sensitivity

        fn = (integrated_gradients_captum if self.use_captum
              else integrated_gradients_manual)
        return fn(self.model, x_noisy, t, condition, baseline, self.steps)
