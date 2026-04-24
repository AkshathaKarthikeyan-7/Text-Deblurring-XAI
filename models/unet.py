"""
models/unet.py
U-Net backbone with time-step conditioning for the diffusion model.
Lightweight enough to train on a single GPU in 1–2 hours.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Sinusoidal time embedding ───────────────────────────────────────────────

class SinusoidalPosEmb(nn.Module):
    """Maps a scalar timestep t → dense embedding vector."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return emb  # (B, dim)


# ── Building blocks ─────────────────────────────────────────────────────────

class TimeCondResBlock(nn.Module):
    """
    Residual block with time embedding injection.
    Conv → GroupNorm → SiLU → time_proj → Conv → GroupNorm → SiLU + skip
    """

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_ch))
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.act(self.norm2(h))
        h = self.conv2(h)
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Lightweight channel self-attention (squeeze-and-excite style)."""

    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, ch)
        self.to_qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.to_qkv(h).view(B, 3, C, H * W)
        q, k, v = qkv.unbind(1)  # each (B, C, HW)
        scale = C ** -0.5
        attn = torch.softmax((q.transpose(1, 2) @ k) * scale, dim=-1)  # (B, HW, HW)
        out = (attn @ v.transpose(1, 2)).transpose(1, 2).view(B, C, H, W)
        return x + self.proj(out)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, use_attn=False):
        super().__init__()
        self.res = TimeCondResBlock(in_ch, out_ch, time_dim)
        self.attn = AttentionBlock(out_ch) if use_attn else nn.Identity()
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x, t):
        x = self.res(x, t)
        x = self.attn(x)
        skip = x
        x = self.down(x)
        return x, skip


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, time_dim, use_attn=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)
        self.res = TimeCondResBlock(in_ch + skip_ch, out_ch, time_dim)
        self.attn = AttentionBlock(out_ch) if use_attn else nn.Identity()

    def forward(self, x, skip, t):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.res(x, t)
        x = self.attn(x)
        return x


# ── U-Net ───────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """
    Lightweight U-Net for text deblurring with DDPM-style time conditioning.

    Input:  (B, 1, H, W)  — noisy/blurry image concatenated with condition
            (B,)           — diffusion timestep
    Output: (B, 1, H, W)  — predicted noise (or directly denoised image)

    Architecture:
        Encoder: 3 down-blocks at 32, 64, 128 channels
        Bottleneck: 2 residual blocks with attention at 256 channels
        Decoder: 3 up-blocks mirroring encoder

    ~3.5M parameters — fast to train, effective for text images.
    """

    def __init__(self, in_ch: int = 2, out_ch: int = 1,
                 base_ch: int = 32, time_emb_dim: int = 128):
        super().__init__()
        t = time_emb_dim
        ch = base_ch

        # Time embedding
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(t),
            nn.Linear(t, t * 4),
            nn.SiLU(),
            nn.Linear(t * 4, t),
        )

        # Initial projection
        self.init_conv = nn.Conv2d(in_ch, ch, 3, padding=1)

        # Encoder
        self.down1 = DownBlock(ch,      ch * 2, t, use_attn=False)  # 32→64
        self.down2 = DownBlock(ch * 2,  ch * 4, t, use_attn=False)  # 64→128
        self.down3 = DownBlock(ch * 4,  ch * 8, t, use_attn=True)   # 128→256

        # Bottleneck
        self.mid1 = TimeCondResBlock(ch * 8, ch * 8, t)
        self.mid_attn = AttentionBlock(ch * 8)
        self.mid2 = TimeCondResBlock(ch * 8, ch * 8, t)

        # Decoder
        self.up3 = UpBlock(ch * 8, ch * 8, ch * 4, t, use_attn=True)   # 256→128
        self.up2 = UpBlock(ch * 4, ch * 4, ch * 2, t, use_attn=False)  # 128→64
        self.up1 = UpBlock(ch * 2, ch * 2, ch,     t, use_attn=False)  # 64→32

        # Output head
        self.out_norm = nn.GroupNorm(8, ch)
        self.out_conv = nn.Conv2d(ch, out_ch, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                condition: torch.Tensor = None) -> torch.Tensor:
        """
        x         : (B, 1, H, W)  noisy image at timestep t
        t         : (B,)          integer timestep
        condition : (B, 1, H, W)  blurry image as conditioning signal
        """
        if condition is not None:
            x = torch.cat([x, condition], dim=1)   # → (B, 2, H, W)

        t_emb = self.time_emb(t)   # (B, time_emb_dim)

        h = self.init_conv(x)
        h, s1 = self.down1(h, t_emb)
        h, s2 = self.down2(h, t_emb)
        h, s3 = self.down3(h, t_emb)

        h = self.mid1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        h = self.up3(h, s3, t_emb)
        h = self.up2(h, s2, t_emb)
        h = self.up1(h, s1, t_emb)

        h = F.silu(self.out_norm(h))
        return self.out_conv(h)


def count_parameters(model: nn.Module) -> str:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Total: {total/1e6:.2f}M  |  Trainable: {trainable/1e6:.2f}M"


if __name__ == "__main__":
    model = UNet()
    print(count_parameters(model))
    x = torch.randn(2, 1, 64, 256)
    cond = torch.randn(2, 1, 64, 256)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t, cond)
    print(f"Output shape: {out.shape}")   # (2, 1, 64, 256)
