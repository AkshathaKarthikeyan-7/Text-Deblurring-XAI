"""
models/diffusion.py
Conditional DDPM (Denoising Diffusion Probabilistic Model) for text deblurring.

Training objective: predict the noise added to the sharp image at timestep t,
conditioned on the blurry image.

Inference: start from Gaussian noise, iteratively denoise conditioned on blurry,
producing a sharp reconstruction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class DDPM(nn.Module):
    """
    Conditional DDPM wrapper around any U-Net backbone.

    Parameters
    ----------
    model       : the U-Net (noise predictor)
    T           : total diffusion timesteps (default 1000)
    beta_start  : starting noise variance
    beta_end    : ending noise variance
    device      : torch device
    """

    def __init__(self, model: nn.Module, T: int = 1000,
                 beta_start: float = 1e-4, beta_end: float = 0.02,
                 device: str = "cpu"):
        super().__init__()
        self.model = model
        self.T = T
        self.device = device

        # Linear noise schedule β_1 … β_T
        betas = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Register as buffers so they move with .to(device)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1 - alphas_cumprod).sqrt())
        self.register_buffer("log_one_minus_alphas_cumprod", (1 - alphas_cumprod).log())
        self.register_buffer("sqrt_recip_alphas", (1 / alphas).sqrt())
        self.register_buffer(
            "posterior_variance",
            betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)
        )

    # ── Forward process ────────────────────────────────────────────────────

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor = None) -> torch.Tensor:
        """
        Add noise to x0 at timestep t.
        x_t = sqrt(ᾱ_t) * x0  +  sqrt(1 - ᾱ_t) * ε
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_m = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_alpha * x0 + sqrt_one_m * noise

    # ── Training loss ──────────────────────────────────────────────────────

    def p_losses(self, x0: torch.Tensor, condition: torch.Tensor,
                 t: torch.Tensor = None) -> torch.Tensor:
        """
        Simple MSE loss on predicted noise.
        condition = blurry image, x0 = sharp image.
        """
        B = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (B,), device=self.device)

        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)

        noise_pred = self.model(x_noisy, t, condition)
        return F.mse_loss(noise_pred, noise), t

    # ── Inference / denoising ──────────────────────────────────────────────

    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t_scalar: int,
                 condition: torch.Tensor) -> torch.Tensor:
        """One reverse step: x_t → x_{t-1}."""
        B = x.shape[0]
        t_tensor = torch.full((B,), t_scalar, device=self.device, dtype=torch.long)

        # Predict noise
        noise_pred = self.model(x, t_tensor, condition)

        # Compute x_{t-1} mean
        betas_t = self.betas[t_scalar]
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t_scalar]
        sqrt_one_m_t = self.sqrt_one_minus_alphas_cumprod[t_scalar]

        x_prev_mean = sqrt_recip_alphas_t * (x - betas_t / sqrt_one_m_t * noise_pred)

        if t_scalar > 0:
            noise = torch.randn_like(x)
            var = self.posterior_variance[t_scalar]
            x_prev = x_prev_mean + var.sqrt() * noise
        else:
            x_prev = x_prev_mean

        return x_prev

    @torch.no_grad()
    def sample(self, condition: torch.Tensor,
               stride: int = 10, verbose: bool = False) -> torch.Tensor:
        """
        Full reverse diffusion: Gaussian noise → sharp image.

        Parameters
        ----------
        condition : (B, 1, H, W) blurry image tensor in [-1, 1]
        stride    : only iterate every `stride` steps (speeds up inference
                    at mild quality cost; set to 1 for full quality)
        verbose   : show tqdm progress bar

        Returns
        -------
        Denoised image (B, 1, H, W) in [-1, 1]
        """
        B, _, H, W = condition.shape
        x = torch.randn(B, 1, H, W, device=self.device)

        timesteps = list(range(self.T - 1, -1, -1))
        it = tqdm(timesteps, desc="Sampling") if verbose else timesteps

        for t in it:
            x = self.p_sample(x, t, condition)

        return x.clamp(-1, 1)

    @torch.no_grad()
    def sample_trajectory(self, condition: torch.Tensor,
                          num_snapshots: int = 5) -> list:
        """
        Returns intermediate snapshots during sampling — useful for XAI
        and visualization of the denoising process.
        """
        B, _, H, W = condition.shape
        x = torch.randn(B, 1, H, W, device=self.device)

        snapshots = []
        snapshot_at = set(np.linspace(self.T - 1, 0, num_snapshots, dtype=int))

        for t in range(self.T - 1, -1, -1):
            x = self.p_sample(x, t, condition)
            if t in snapshot_at:
                snapshots.append((t, x.clone().cpu()))

        return snapshots


if __name__ == "__main__":
    from models.unet import UNet
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unet = UNet().to(device)
    ddpm = DDPM(unet, T=1000, device=device).to(device)

    # Test forward pass
    x0 = torch.randn(2, 1, 64, 256, device=device)
    cond = torch.randn(2, 1, 64, 256, device=device)
    loss, t = ddpm.p_losses(x0, cond)
    print(f"Training loss: {loss.item():.4f}  |  t range: {t.min()}–{t.max()}")

    # Test sampling (fast, stride=100)
    out = ddpm.sample(cond[:1], stride=100, verbose=True)
    print(f"Sample shape: {out.shape}")
