"""
utils/visualize.py
Plotting helpers for training curves, image comparisons, and XAI outputs.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path


def t2np(tensor: torch.Tensor) -> np.ndarray:
    """(1, H, W) [-1, 1] → (H, W) [0, 1] float."""
    return ((tensor.squeeze().cpu().float() + 1) / 2).clamp(0, 1).numpy()


# ── Training curves ────────────────────────────────────────────────────────

def plot_training_curves(train_losses: list, val_losses: list,
                         save_path: str = None):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train loss", linewidth=2)
    ax.plot(val_losses, label="Val loss", linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_metrics_curves(psnr_list: list, ssim_list: list, save_path: str = None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(psnr_list, color="steelblue", linewidth=2)
    ax1.set_title("PSNR over Epochs (dB)")
    ax1.set_xlabel("Epoch")
    ax1.grid(alpha=0.3)

    ax2.plot(ssim_list, color="darkorange", linewidth=2)
    ax2.set_title("SSIM over Epochs")
    ax2.set_xlabel("Epoch")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ── Image comparison ───────────────────────────────────────────────────────

def plot_triplet(blurry: torch.Tensor, deblurred: torch.Tensor,
                 sharp: torch.Tensor, title: str = "",
                 texts: tuple = ("Blurry Input", "Deblurred", "Sharp GT"),
                 save_path: str = None):
    """Side-by-side: blurry | deblurred | ground truth."""
    imgs = [t2np(blurry), t2np(deblurred), t2np(sharp)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, img, label in zip(axes, imgs, texts):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_gallery(blurrys, deblurreds, sharps, n=4,
                 save_path: str = None):
    """Grid of n triplets."""
    n = min(n, len(blurrys))
    fig, axes = plt.subplots(3, n, figsize=(3 * n, 6))
    for i in range(n):
        for row, t, label in zip(
            [0, 1, 2],
            [blurrys[i], deblurreds[i], sharps[i]],
            ["Input (blurry)", "Deblurred", "Sharp GT"]
        ):
            axes[row, i].imshow(t2np(t), cmap="gray", vmin=0, vmax=1)
            if i == 0:
                axes[row, i].set_ylabel(label, fontsize=9)
            axes[row, i].axis("off")
    plt.suptitle("Deblurring Results Gallery", y=1.01, fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ── XAI visualizations ─────────────────────────────────────────────────────

def plot_xai_panel(blurry: torch.Tensor, deblurred: torch.Tensor,
                   sharp: torch.Tensor,
                   gradcam_map: np.ndarray = None,
                   ig_map: np.ndarray = None,
                   lime_mask: np.ndarray = None,
                   save_path: str = None):
    """
    Comprehensive XAI panel:
    Row 1: Blurry | Deblurred | Sharp GT
    Row 2: GradCAM | Integrated Gradients | LIME
    """
    has_xai = any(x is not None for x in [gradcam_map, ig_map, lime_mask])
    nrows = 2 if has_xai else 1
    fig = plt.figure(figsize=(12, 4 * nrows))
    gs = gridspec.GridSpec(nrows, 3, hspace=0.35, wspace=0.25)

    # Row 1
    for j, (img_t, label) in enumerate(
        [(blurry, "Blurry Input"), (deblurred, "Deblurred"), (sharp, "Sharp GT")]
    ):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(t2np(img_t), cmap="gray", vmin=0, vmax=1)
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    if has_xai:
        maps = [gradcam_map, ig_map, lime_mask]
        labels = ["GradCAM", "Integrated Gradients", "LIME"]
        cmaps = ["jet", "RdBu_r", "coolwarm"]
        for j, (xai_map, label, cm) in enumerate(zip(maps, labels, cmaps)):
            ax = fig.add_subplot(gs[1, j])
            if xai_map is not None:
                base = t2np(blurry)
                ax.imshow(base, cmap="gray", vmin=0, vmax=1, alpha=0.5)
                ax.imshow(xai_map, cmap=cm, alpha=0.6,
                          vmin=xai_map.min(), vmax=xai_map.max())
                ax.set_title(label, fontsize=11)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes)
            ax.axis("off")

    plt.suptitle("Explainable AI Analysis", fontsize=13, fontweight="bold")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_denoising_trajectory(snapshots: list, save_path: str = None):
    """
    Visualize the diffusion reverse process snapshots.
    snapshots: list of (t, image_tensor) from DDPM.sample_trajectory()
    """
    n = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    for ax, (t, img) in zip(axes, reversed(snapshots)):
        ax.imshow(t2np(img[0]), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"t={t}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Denoising Trajectory", fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_ocr_comparison(texts_gt: list, texts_blurry: list, texts_deblurred: list,
                        cer_before: list, cer_after: list, save_path: str = None):
    """Bar chart of CER before and after deblurring."""
    n = min(10, len(cer_before))
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, cer_before[:n], 0.4, label="CER (blurry)", color="salmon")
    ax.bar(x + 0.2, cer_after[:n], 0.4, label="CER (deblurred)", color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i+1}" for i in range(n)])
    ax.set_ylabel("Character Error Rate")
    ax.set_title("OCR Accuracy: Before vs. After Deblurring")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
