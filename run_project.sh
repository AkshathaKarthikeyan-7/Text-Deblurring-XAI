#!/bin/bash
# run_project.sh — Full pipeline in one command
# Usage: bash run_project.sh

set -e
echo ""
echo "=============================================="
echo "  Text Deblurring XAI — Full Pipeline"
echo "=============================================="
echo ""

# 1. Install dependencies
echo "[1/4] Installing dependencies..."
pip install -r requirements.txt -q

# 2. Sanity check dataset
echo "[2/4] Verifying dataset generation..."
python -c "
from data.dataset import TextDeblurDataset
ds = TextDeblurDataset(num_samples=4, split='train')
blurry, sharp, text = ds[0]
print(f'  Dataset OK | Image shape: {blurry.shape} | Text: {text[:40]}...')
"

# 3. Train
echo "[3/4] Training (50 epochs, ~1-2h on GPU)..."
echo "      To change epochs: python train.py --epochs 100"
python train.py \
    --epochs 50 \
    --batch_size 8 \
    --lr 1e-4 \
    --num_train 2000 \
    --num_val 400 \
    --sample_stride 20 \
    --save_every 10

# 4. Evaluate + XAI
echo "[4/4] Running evaluation & XAI generation..."
python evaluate.py \
    --checkpoint results/best_model.pth \
    --num_samples 10 \
    --results_dir results/eval

echo ""
echo "=============================================="
echo "  Done! Open results/eval/report.html"
echo "  Or run: jupyter notebook notebooks/demo.ipynb"
echo "=============================================="
