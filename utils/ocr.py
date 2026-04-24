import numpy as np
import torch
import cv2
from PIL import Image

# ── Tesseract setup ─────────────────────────────────────
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


# ── Tensor → PIL conversion ─────────────────────────────
def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """(1, H, W) float32 in [-1,1] → PIL grayscale"""
    arr = ((t.squeeze().cpu().float() + 1) * 127.5).clamp(0, 255).numpy().astype(np.uint8)
    return Image.fromarray(arr, mode="L")


# ── OCR function (FIXED) ───────────────────────────────
def run_ocr(t: torch.Tensor, config: str = "--psm 7") -> str:
    if not TESSERACT_AVAILABLE:
        return "[tesseract not installed]"

    pil_img = tensor_to_pil(t)

    # Convert to numpy
    img = np.array(pil_img)

    # 🔥 Denoise
    img = cv2.GaussianBlur(img, (3,3), 0)

    # 🔥 Binarize (VERY IMPORTANT)
    _, img = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY)

    # Back to PIL
    pil_img = Image.fromarray(img)

    # 🔥 Upscale (helps OCR)
    pil_img = pil_img.resize(
        (pil_img.width * 2, pil_img.height * 2), Image.LANCZOS
    )

    try:
        text = pytesseract.image_to_string(pil_img, config=config)
        return text.strip()
    except Exception as e:
        return f"[OCR error: {e}]"


# ── Batch OCR ───────────────────────────────────────────
def batch_ocr(batch: torch.Tensor, config: str = "--psm 7") -> list:
    return [run_ocr(batch[i], config) for i in range(batch.shape[0])]


# ── Availability check ──────────────────────────────────
def ocr_available() -> bool:
    return TESSERACT_AVAILABLE