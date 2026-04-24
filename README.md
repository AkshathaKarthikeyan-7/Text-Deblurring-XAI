# Text Deblurring Using Diffusion Models for OCR — with Explainable AI


## Overview

This project implements a **U-Net based Diffusion Model** to deblur text images,
improving OCR (Optical Character Recognition) accuracy. It integrates **Explainable AI (XAI)**
techniques (GradCAM, Integrated Gradients, LIME) to interpret model decisions visually.

---

## Project Structure

```
text_deblur_xai/
├── data/
│   ├── dataset.py          # Synthetic dataset generator (blur + clean pairs)
│   └── augmentations.py    # Image augmentations
├── models/
│   ├── unet.py             # U-Net backbone
│   └── diffusion.py        # DDPM diffusion model
├── xai/
│   ├── gradcam.py          # GradCAM implementation
│   ├── integrated_gradients.py  # Integrated Gradients (via Captum)
│   └── lime_explainer.py   # LIME pixel-level explanation
├── utils/
│   ├── metrics.py          # PSNR, SSIM, CER, WER
│   ├── ocr.py              # Tesseract OCR wrapper
│   └── visualize.py        # Plot utilities
├── results/                # Saved outputs, images, metrics
├── notebooks/
│   └── demo.ipynb          # End-to-end demo notebook
├── train.py                # Training script
├── evaluate.py             # Evaluation + XAI generation
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py --epochs 50 --batch_size 8 --lr 1e-4
```

### 3. Evaluate + generate XAI
```bash
python evaluate.py --checkpoint results/best_model.pth --num_samples 10
```

### 4. Run the demo notebook
```bash
jupyter notebook notebooks/demo.ipynb
```

---

## Key Results (expected after training)

| Metric | Blurry Input | Deblurred Output |
|--------|-------------|-----------------|
| PSNR   | ~22 dB      | ~30+ dB         |
| SSIM   | ~0.60       | ~0.85+          |
| CER    | ~35%        | ~8%             |
| WER    | ~45%        | ~12%            |

---

## XAI Methods Used

- **GradCAM**: Shows which spatial regions the decoder focuses on during reconstruction
- **Integrated Gradients**: Attributes pixel importance relative to a baseline (black image)
- **LIME**: Perturbs input superpixels to identify locally influential regions

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Deep Learning | PyTorch |
| Diffusion | Custom DDPM (U-Net) |
| OCR | pytesseract (Tesseract) |
| XAI | Captum, LIME, opencv-python |
| Metrics | scikit-image, jiwer |
| Visualization | matplotlib, seaborn |

---

## Reproducibility

- Random seeds fixed (`seed=42`) across PyTorch, NumPy, and Python random
- Dataset generated deterministically from fixed seed
- All hyperparameters configurable via CLI args
- Checkpoints saved every 10 epochs

---

## Author Notes

Built as an Explainable AI course project demonstrating:
1. How diffusion models denoise/deblur images iteratively
2. Why the model makes the decisions it does (XAI)
3. The downstream impact on OCR accuracy
