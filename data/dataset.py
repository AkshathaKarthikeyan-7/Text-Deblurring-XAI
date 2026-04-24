"""
data/dataset.py
Generates synthetic blurry/sharp text image pairs on-the-fly.
No external download needed — fully reproducible from seed.
"""

import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import cv2
import os


# ── Corpus of sample sentences ─────────────────────────────────────────────
SENTENCES = [
    "The quick brown fox jumps over the lazy dog",
    "Explainable AI helps interpret model decisions",
    "Diffusion models learn to reverse a noising process",
    "OCR accuracy improves significantly after deblurring",
    "Deep learning transforms computer vision tasks",
    "PyTorch makes research fast and reproducible",
    "Text recognition requires sharp high-quality images",
    "Convolutional neural networks extract spatial features",
    "Attention mechanisms focus on relevant image regions",
    "GradCAM visualizes important regions in CNN predictions",
    "Signal processing meets machine learning in this project",
    "Gradient descent optimizes model parameters iteratively",
    "Image restoration is a classic inverse problem",
    "Batch normalization stabilizes deep network training",
    "Residual connections enable very deep architectures",
    "Natural language processing and vision are converging",
    "Tesseract reads characters from document images",
    "PSNR and SSIM measure image reconstruction quality",
    "Data augmentation prevents overfitting in small datasets",
    "Transfer learning leverages pretrained representations",
]

BLUR_TYPES = ["gaussian", "motion", "defocus"]


def render_text_image(text: str, img_size=(256, 64), font_size=24,
                      bg_color=255, text_color=0) -> np.ndarray:
    """Render a text string onto a white image. Returns H×W uint8 array."""
    img = Image.new("L", img_size, color=bg_color)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = max(4, (img_size[0] - tw) // 2)
    y = max(4, (img_size[1] - th) // 2)
    draw.text((x, y), text, fill=text_color, font=font)
    return np.array(img)


def apply_blur(img: np.ndarray, blur_type: str, rng: np.random.Generator) -> np.ndarray:
    """Apply one of three blur types to a grayscale image."""
    if blur_type == "gaussian":
        ksize = int(rng.choice([5, 7, 9, 11]))
        sigma = rng.uniform(1.5, 4.0)
        blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)

    elif blur_type == "motion":
        # Build a motion blur kernel at a random angle
        kernel_size = int(rng.choice([9, 13, 17]))
        angle = rng.uniform(0, 180)
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[kernel_size // 2, :] = 1.0 / kernel_size
        rot = cv2.getRotationMatrix2D((kernel_size // 2, kernel_size // 2), angle, 1)
        kernel = cv2.warpAffine(kernel, rot, (kernel_size, kernel_size))
        kernel /= kernel.sum() + 1e-8
        blurred = cv2.filter2D(img, -1, kernel)

    else:  # defocus
        radius = int(rng.choice([3, 5, 7]))
        ksize = 2 * radius + 1
        kernel = np.zeros((ksize, ksize))
        cv2.circle(kernel, (radius, radius), radius, 1, -1)
        kernel = kernel / kernel.sum()
        blurred = cv2.filter2D(img, -1, kernel)

    # Add a little Gaussian noise
    noise = rng.normal(0, rng.uniform(2, 8), img.shape).astype(np.float32)
    noisy = np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """HxW uint8 → 1×H×W float32 in [-1, 1]."""
    t = torch.from_numpy(img).float() / 127.5 - 1.0
    return t.unsqueeze(0)


class TextDeblurDataset(Dataset):
    """
    Synthetic dataset of (blurry, sharp) grayscale text image pairs.

    Parameters
    ----------
    num_samples : int
        Number of image pairs to generate.
    img_size    : tuple (W, H)
        Width × Height of each image.
    font_size   : int
        Font size for rendered text.
    seed        : int
        Master random seed — ensures full reproducibility.
    split       : str
        'train' or 'val'. Uses offset seeds so splits never overlap.
    augment     : bool
        Whether to apply random horizontal flips during training.
    """

    def __init__(self, num_samples=2000, img_size=(256, 64),
                 font_size=24, seed=42, split="train", augment=True):
        self.num_samples = num_samples
        self.img_size = img_size
        self.font_size = font_size
        self.augment = augment and (split == "train")
        self.seed_offset = 0 if split == "train" else 100_000

        # Pre-select texts and blur configs so __getitem__ is deterministic
        rng = np.random.default_rng(seed + self.seed_offset)
        self.texts = [SENTENCES[i % len(SENTENCES)] for i in rng.integers(0, len(SENTENCES), num_samples)]
        self.blur_types = rng.choice(BLUR_TYPES, size=num_samples)
        self.item_seeds = rng.integers(0, 2**31, size=num_samples)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rng = np.random.default_rng(int(self.item_seeds[idx]))

        sharp = render_text_image(self.texts[idx], self.img_size, self.font_size)
        blurry = apply_blur(sharp, self.blur_types[idx], rng)

        sharp_t = to_tensor(sharp)
        blurry_t = to_tensor(blurry)

        if self.augment and rng.random() > 0.5:
            sharp_t = torch.flip(sharp_t, dims=[2])
            blurry_t = torch.flip(blurry_t, dims=[2])

        return blurry_t, sharp_t, self.texts[idx]


def get_dataloaders(num_train=2000, num_val=400, img_size=(256, 64),
                    batch_size=8, seed=42, num_workers=2):
    """Returns (train_loader, val_loader)."""
    train_ds = TextDeblurDataset(num_train, img_size, seed=seed, split="train", augment=True)
    val_ds = TextDeblurDataset(num_val, img_size, seed=seed, split="val", augment=False)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader


if __name__ == "__main__":
    # Quick sanity check
    import matplotlib.pyplot as plt
    ds = TextDeblurDataset(num_samples=4, split="train")
    fig, axes = plt.subplots(2, 4, figsize=(14, 4))
    for i in range(4):
        blurry, sharp, text = ds[i]
        # Convert [-1,1] → [0,1] for display
        axes[0, i].imshow((blurry.squeeze() + 1) / 2, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"Blurry\n{text[:20]}…", fontsize=7)
        axes[0, i].axis("off")
        axes[1, i].imshow((sharp.squeeze() + 1) / 2, cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title("Sharp", fontsize=7)
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig("sample_pairs.png", dpi=120)
    print("Saved sample_pairs.png")
