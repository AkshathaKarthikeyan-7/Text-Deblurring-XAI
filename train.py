"""
train.py
Full training script for the text deblurring diffusion model.

Usage:
    python train.py --epochs 50 --batch_size 8 --lr 1e-4

Saves:
    results/best_model.pth      — best val-loss checkpoint
    results/last_model.pth      — final checkpoint
    results/training_curves.png — loss + metrics plots
    results/sample_gallery.png  — visual results at the end
"""

import os
import sys
import argparse
import random
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ── Local imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from data.dataset import get_dataloaders
from models.unet import UNet
from models.diffusion import DDPM
from utils.metrics import batch_psnr_ssim, MetricsTracker
from utils.visualize import (
    plot_training_curves, plot_metrics_curves,
    plot_gallery, plot_triplet
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser(description="Train Text Deblurring Diffusion Model")
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--batch_size",  type=int,   default=8)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--T",           type=int,   default=1000,
                   help="Diffusion timesteps")
    p.add_argument("--num_train",   type=int,   default=2000)
    p.add_argument("--num_val",     type=int,   default=400)
    p.add_argument("--img_w",       type=int,   default=256)
    p.add_argument("--img_h",       type=int,   default=64)
    p.add_argument("--base_ch",     type=int,   default=32,
                   help="U-Net base channels (32=fast, 64=better quality)")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--num_workers", type=int,   default=2)
    p.add_argument("--save_every",  type=int,   default=10)
    p.add_argument("--sample_stride", type=int, default=20,
                   help="Inference stride (lower=better quality, slower)")
    p.add_argument("--results_dir", type=str,   default="results")
    return p.parse_args()


@torch.no_grad()
def validate(ddpm, val_loader, device, sample_stride=20, max_batches=10):
    """Run inference on val set and compute PSNR/SSIM."""
    ddpm.eval()
    tracker = MetricsTracker()
    blurrys_out, deblurred_out, sharps_out = [], [], []

    for i, (blurry, sharp, _) in enumerate(val_loader):
        if i >= max_batches:
            break
        blurry = blurry.to(device)
        sharp  = sharp.to(device)

        deblurred = ddpm.sample(blurry, stride=sample_stride, verbose=False)

        p, s = batch_psnr_ssim(deblurred.cpu(), sharp.cpu())
        tracker.update(psnr=p, ssim=s)

        # Collect first batch for gallery
        if i == 0:
            for j in range(min(4, blurry.shape[0])):
                blurrys_out.append(blurry[j].cpu())
                deblurred_out.append(deblurred[j].cpu())
                sharps_out.append(sharp[j].cpu())

    ddpm.train()
    return tracker.summary(), blurrys_out, deblurred_out, sharps_out


def train():
    args = parse_args()
    set_seed(args.seed)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save hyperparameters for reproducibility
    with open(results_dir / "hparams.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  Text Deblurring — Diffusion Model Training")
    print(f"  Device : {device}")
    print(f"  Epochs : {args.epochs}  |  Batch: {args.batch_size}  |  LR: {args.lr}")
    print(f"  Image  : {args.img_w}×{args.img_h}  |  T: {args.T}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        num_train=args.num_train, num_val=args.num_val,
        img_size=(args.img_w, args.img_h),
        batch_size=args.batch_size, seed=args.seed,
        num_workers=args.num_workers
    )
    print(f"Train: {len(train_loader.dataset)} samples  |  "
          f"Val: {len(val_loader.dataset)} samples\n")

    # ── Model ─────────────────────────────────────────────────────────────
    unet = UNet(in_ch=2, out_ch=1, base_ch=args.base_ch).to(device)
    ddpm = DDPM(unet, T=args.T, device=device).to(device)

    total_params = sum(p.numel() for p in unet.parameters()) / 1e6
    print(f"U-Net parameters: {total_params:.2f}M\n")

    # ── Optimiser ─────────────────────────────────────────────────────────
    optimizer = AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    # ── Training loop ──────────────────────────────────────────────────────
    train_losses, val_psnrs, val_ssims = [], [], []
    best_psnr = 0.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        unet.train()
        epoch_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs}",
                    ncols=90, leave=False)

        for blurry, sharp, _ in pbar:
            blurry = blurry.to(device)
            sharp  = sharp.to(device)

            optimizer.zero_grad()
            loss, _ = ddpm.p_losses(sharp, blurry)
            loss.backward()
            nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        mean_loss = np.mean(epoch_losses)
        train_losses.append(mean_loss)

        # Validate every save_every epochs + final epoch
        if epoch % args.save_every == 0 or epoch == args.epochs:
            metrics, blurrys, deblurreds, sharps = validate(
                ddpm, val_loader, device, args.sample_stride
            )
            val_psnrs.append(metrics["psnr"])
            val_ssims.append(metrics["ssim"])

            elapsed = (time.time() - start_time) / 60
            print(f"Epoch {epoch:03d}/{args.epochs}  "
                  f"Loss: {mean_loss:.5f}  "
                  f"PSNR: {metrics['psnr']:.2f} dB  "
                  f"SSIM: {metrics['ssim']:.3f}  "
                  f"[{elapsed:.1f} min]")

            # Save best checkpoint
            if metrics["psnr"] > best_psnr:
                best_psnr = metrics["psnr"]
                torch.save({
                    "epoch": epoch,
                    "model_state": unet.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "psnr": best_psnr,
                    "hparams": vars(args),
                }, results_dir / "best_model.pth")
                print(f"  ✓ New best checkpoint saved (PSNR={best_psnr:.2f})")

            # Save sample gallery
            if blurrys:
                plot_gallery(blurrys, deblurreds, sharps, n=4,
                             save_path=str(results_dir / f"gallery_epoch{epoch:03d}.png"))

        else:
            # Just log loss, no inference
            print(f"Epoch {epoch:03d}/{args.epochs}  Loss: {mean_loss:.5f}")

    # ── Save final model ───────────────────────────────────────────────────
    torch.save({
        "epoch": args.epochs,
        "model_state": unet.state_dict(),
        "hparams": vars(args),
    }, results_dir / "last_model.pth")

    # ── Plots ──────────────────────────────────────────────────────────────
    plot_training_curves(
        train_losses, [None] * len(train_losses),
        save_path=str(results_dir / "training_loss.png")
    )
    if val_psnrs:
        plot_metrics_curves(
            val_psnrs, val_ssims,
            save_path=str(results_dir / "val_metrics.png")
        )

    # ── Final summary ──────────────────────────────────────────────────────
    total_time = (time.time() - start_time) / 60
    print(f"\n{'='*60}")
    print(f"  Training complete in {total_time:.1f} minutes")
    print(f"  Best PSNR : {best_psnr:.2f} dB")
    print(f"  Checkpoints saved in: {results_dir}/")
    print(f"{'='*60}\n")

    # Save final metrics summary
    summary = {
        "best_psnr": best_psnr,
        "final_train_loss": float(train_losses[-1]),
        "total_time_minutes": round(total_time, 2),
        "val_psnrs": val_psnrs,
        "val_ssims": val_ssims,
    }
    with open(results_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    train()
