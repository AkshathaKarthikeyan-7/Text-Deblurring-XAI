"""
utils/metrics.py
Image quality + OCR accuracy metrics.
"""

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """(1, H, W) float32 in [-1,1] → (H, W) uint8 in [0,255]."""
    img = ((t.squeeze().cpu().float() + 1) * 127.5).clamp(0, 255).numpy().astype(np.uint8)
    return img


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Peak Signal-to-Noise Ratio (higher = better, max ~40 dB for text)."""
    p = tensor_to_numpy(pred)
    t = tensor_to_numpy(target)
    return peak_signal_noise_ratio(t, p, data_range=255)


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Structural Similarity Index (higher = better, max 1.0)."""
    p = tensor_to_numpy(pred)
    t = tensor_to_numpy(target)
    return structural_similarity(t, p, data_range=255)


def batch_psnr_ssim(preds: torch.Tensor, targets: torch.Tensor):
    """Returns (mean_psnr, mean_ssim) over a batch."""
    psnr_vals, ssim_vals = [], []
    for i in range(preds.shape[0]):
        psnr_vals.append(psnr(preds[i], targets[i]))
        ssim_vals.append(ssim(preds[i], targets[i]))
    return np.mean(psnr_vals), np.mean(ssim_vals)


# ── OCR metrics ────────────────────────────────────────────────────────────

def cer(hypothesis: str, reference: str) -> float:
    """
    Character Error Rate = edit_distance(hyp, ref) / len(ref)
    Clamped to [0, 1].
    """
    if not reference:
        return 0.0
    d = _edit_distance(hypothesis, reference)
    return min(d / max(len(reference), 1), 1.0)


def wer(hypothesis: str, reference: str) -> float:
    """
    Word Error Rate = edit_distance(hyp_words, ref_words) / num_ref_words
    Clamped to [0, 1].
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not ref_words:
        return 0.0
    d = _edit_distance(hyp_words, ref_words)
    return min(d / len(ref_words), 1.0)


def _edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences."""
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[j] = prev[j - 1]
            else:
                dp[j] = 1 + min(prev[j - 1], prev[j], dp[j - 1])
    return dp[m]


class MetricsTracker:
    """Accumulates and reports metrics across batches."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._vals = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            self._vals.setdefault(k, []).append(float(v))

    def mean(self, key: str) -> float:
        return np.mean(self._vals.get(key, [0]))

    def summary(self) -> dict:
        return {k: np.mean(v) for k, v in self._vals.items()}

    def __repr__(self):
        s = self.summary()
        return "  ".join(f"{k}: {v:.4f}" for k, v in s.items())
