"""
evaluate.py
Post-training evaluation: generates metrics, XAI visualizations, OCR results,
and a comprehensive HTML report.

Usage:
    python evaluate.py --checkpoint results/best_model.pth --num_samples 10
"""

import os
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from data.dataset import TextDeblurDataset
from models.unet import UNet
from models.diffusion import DDPM
from utils.metrics import psnr, ssim, cer, wer, MetricsTracker
from utils.ocr import run_ocr, ocr_available
from utils.visualize import (
    plot_triplet, plot_xai_panel, plot_denoising_trajectory,
    plot_ocr_comparison, t2np
)
from xai.gradcam import GradCAM, GradCAMPlusPlus
from xai.integrated_gradients import IntegratedGradientsExplainer
from xai.lime_explainer import LIMETextExplainer


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate + Generate XAI")
    p.add_argument("--checkpoint",   type=str, default="results/best_model.pth")
    p.add_argument("--num_samples",  type=int, default=10)
    p.add_argument("--results_dir",  type=str, default="results/eval")
    p.add_argument("--seed",         type=int, default=99)
    p.add_argument("--sample_stride",type=int, default=1)
    p.add_argument("--skip_lime",    action="store_true",
                   help="Skip LIME (slow for many samples)")
    p.add_argument("--skip_ocr",     action="store_true")
    return p.parse_args()


def load_model(checkpoint_path: str, device: str):
    ckpt = torch.load(checkpoint_path, map_location=device)
    hp = ckpt.get("hparams", {})

    unet = UNet(
        in_ch=2, out_ch=1,
        base_ch=hp.get("base_ch", 32)
    ).to(device)
    unet.load_state_dict(ckpt["model_state"])
    unet.eval()

    ddpm = DDPM(unet, T=hp.get("T", 1000), device=device).to(device)
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')} "
          f"(PSNR={ckpt.get('psnr', 'N/A')})")
    return ddpm, unet, hp


def generate_html_report(results: list, metrics: dict, output_path: str):
    """Generate a self-contained HTML evaluation report."""
    rows = ""
    for r in results:
        ocr_row = ""
        if "ocr_gt" in r:
            ocr_row = f"""
            <tr><td>OCR (GT text)</td><td colspan="2">{r['ocr_gt']}</td></tr>
            <tr><td>OCR (blurry)</td><td colspan="2">{r['ocr_blurry']}</td></tr>
            <tr><td>OCR (deblurred)</td><td colspan="2">{r['ocr_deblurred']}</td></tr>
            <tr><td>CER before/after</td>
                <td>{r.get('cer_before',0):.2%} -> {r.get('cer_after',0):.2%}</td>
                <td style="color:green">↓ {r.get('cer_improvement',0):.2%}</td>
            """
        rows += f"""
        <div class="sample-card">
          <h3>Sample {r['idx']+1}: <em>{r['text'][:50]}…</em></h3>
          <table class="metrics-table">
            <tr><th>Metric</th><th>Blurry Input</th><th>Deblurred</th></tr>
            <tr><td>PSNR (dB)</td><td>{r['psnr_blurry']:.2f}</td><td>{r['psnr_deblurred']:.2f}</td></tr>
            <tr><td>SSIM</td><td>{r['ssim_blurry']:.3f}</td><td>{r['ssim_deblurred']:.3f}</td></tr>
            {ocr_row}
          </table>
          <div class="images">
            <figure><img src="sample_{r['idx']:02d}_comparison.png"><figcaption>Blurry | Deblurred | Sharp GT</figcaption></figure>
            <figure><img src="sample_{r['idx']:02d}_xai.png"><figcaption>XAI Analysis</figcaption></figure>
          </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Text Deblurring XAI — Evaluation Report</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; max-width: 1100px; margin: auto; padding: 2rem; color: #222; }}
  h1 {{ color: #1a237e; border-bottom: 2px solid #1a237e; padding-bottom: .5rem; }}
  h2 {{ color: #283593; margin-top: 2rem; }}
  .summary-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.5rem 0; }}
  .metric-box {{ background: #e8eaf6; border-radius: 10px; padding: 1.2rem; text-align: center; }}
  .metric-box .value {{ font-size: 2rem; font-weight: bold; color: #1a237e; }}
  .metric-box .label {{ font-size: .85rem; color: #555; margin-top: .3rem; }}
  .sample-card {{ border: 1px solid #e0e0e0; border-radius: 10px; padding: 1.5rem; margin: 1.5rem 0; }}
  .sample-card h3 {{ color: #283593; margin-top: 0; }}
  .metrics-table {{ width: 100%; border-collapse: collapse; margin: .8rem 0; }}
  .metrics-table th, .metrics-table td {{ padding: .5rem .8rem; border: 1px solid #e0e0e0; text-align: left; }}
  .metrics-table th {{ background: #e8eaf6; }}
  .images {{ display: flex; gap: 1rem; margin-top: 1rem; flex-wrap: wrap; }}
  .images figure {{ margin: 0; }}
  .images img {{ max-width: 100%; border-radius: 6px; border: 1px solid #e0e0e0; }}
  .images figcaption {{ font-size: .8rem; color: #666; text-align: center; margin-top: .3rem; }}
  .method-tag {{ display: inline-block; background: #e8eaf6; border-radius: 4px;
                  padding: .2rem .6rem; font-size: .8rem; margin: .2rem; }}
</style>
</head>
<body>
<h1>Text Deblurring Using Diffusion Models — Evaluation Report</h1>
<p>XAI methods: <span class="method-tag">GradCAM</span>
<span class="method-tag">Integrated Gradients</span>
<span class="method-tag">LIME</span></p>

<h2>Overall Metrics</h2>
<div class="summary-grid">
  <div class="metric-box">
    <div class="value">{metrics.get('psnr_blurry', 0):.1f}</div>
    <div class="label">Blurry PSNR (dB)</div>
  </div>
  <div class="metric-box">
    <div class="value">{metrics.get('psnr_deblurred', 0):.1f}</div>
    <div class="label">Deblurred PSNR (dB)</div>
  </div>
  <div class="metric-box">
    <div class="value">{metrics.get('ssim_blurry', 0):.3f}</div>
    <div class="label">Blurry SSIM</div>
  </div>
  <div class="metric-box">
    <div class="value">{metrics.get('ssim_deblurred', 0):.3f}</div>
    <div class="label">Deblurred SSIM</div>
  </div>
</div>

<h2>Per-Sample Results</h2>
{rows}

<hr>
<p style="color:#999; font-size:.85rem;">
Generated by <strong>text_deblur_xai</strong> evaluation pipeline.
Model: Conditional DDPM (U-Net backbone) | Framework: PyTorch
</p>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML report saved: {output_path}")


def evaluate():
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nEvaluation | Device: {device}\n")

    # ── Load model ─────────────────────────────────────────────────────────
    ddpm, unet, hp = load_model(args.checkpoint, device)

    img_w = hp.get("img_w", 256)
    img_h = hp.get("img_h", 64)

    # ── Dataset ────────────────────────────────────────────────────────────
    ds = TextDeblurDataset(
        num_samples=args.num_samples,
        img_size=(img_w, img_h),
        seed=args.seed, split="val", augment=False
    )

    # ── XAI tools ──────────────────────────────────────────────────────────
    target_layer = unet.up1.res.conv2
    gcam = GradCAM(unet, target_layer)
    ig_explainer = IntegratedGradientsExplainer(unet, device=device, steps=30)
    lime_exp = LIMETextExplainer(unet, device=device, n_samples=80)

    # ── Per-sample evaluation ──────────────────────────────────────────────
    all_results = []
    metric_tracker = MetricsTracker()
    cer_before_list, cer_after_list = [], []

    for idx in tqdm(range(len(ds)), desc="Evaluating"):
        blurry_t, sharp_t, text = ds[idx]
        blurry = blurry_t.unsqueeze(0).to(device)
        sharp  = sharp_t.unsqueeze(0).to(device)

        # Deblur
        with torch.no_grad():
            deblurred = ddpm.sample(blurry, stride=args.sample_stride)

        # Image metrics
        psnr_b = psnr(blurry.cpu()[0], sharp.cpu()[0])
        ssim_b = ssim(blurry.cpu()[0], sharp.cpu()[0])
        psnr_d = psnr(deblurred.cpu()[0], sharp.cpu()[0])
        ssim_d = ssim(deblurred.cpu()[0], sharp.cpu()[0])

        metric_tracker.update(
            psnr_blurry=psnr_b, ssim_blurry=ssim_b,
            psnr_deblurred=psnr_d, ssim_deblurred=ssim_d
        )

        result = {
            "idx": idx, "text": text,
            "psnr_blurry": psnr_b, "ssim_blurry": ssim_b,
            "psnr_deblurred": psnr_d, "ssim_deblurred": ssim_d,
        }

        # OCR
        if not args.skip_ocr and ocr_available():
            ocr_b = run_ocr(blurry.cpu()[0])
            ocr_d = run_ocr(deblurred.cpu()[0])
            cer_b = cer(ocr_b, text)
            cer_d = cer(ocr_d, text)
            cer_before_list.append(cer_b)
            cer_after_list.append(cer_d)
            result.update({
                "ocr_gt": text,
                "ocr_blurry": ocr_b,
                "ocr_deblurred": ocr_d,
                "cer_before": cer_b,          
                "cer_after": cer_d,          
                "cer_improvement": max(0, cer_b - cer_d),
})

        # ── Comparison plot ───────────────────────────────────────────────
        plot_triplet(
            blurry.cpu()[0], deblurred.cpu()[0], sharp.cpu()[0],
            title=f'"{text[:40]}…"',
            save_path=str(results_dir / f"sample_{idx:02d}_comparison.png")
        )

        # ── XAI: GradCAM ──────────────────────────────────────────────────
        t_scalar = 100
        t_tensor = torch.tensor([t_scalar], device=device, dtype=torch.long)
        noise_input = blurry + 0.1 * torch.randn_like(blurry)
        gcam_map = gcam(noise_input, t_tensor, blurry,
                        target_size=(img_h, img_w))

        # ── XAI: Integrated Gradients ─────────────────────────────────────
        ig_map = ig_explainer.explain(blurry, timestep=t_scalar)

        # ── XAI: LIME (optional, slow) ────────────────────────────────────
        lime_map = None
        if not args.skip_lime:
            lime_map = lime_exp.explain(blurry, t_scalar=0)

        # ── XAI panel ─────────────────────────────────────────────────────
        plot_xai_panel(
            blurry.cpu()[0], deblurred.cpu()[0], sharp.cpu()[0],
            gradcam_map=gcam_map, ig_map=ig_map, lime_mask=lime_map,
            save_path=str(results_dir / f"sample_{idx:02d}_xai.png")
        )

        # ── Trajectory (first sample only) ───────────────────────────────
        if idx == 0:
            with torch.no_grad():
                snaps = ddpm.sample_trajectory(blurry, num_snapshots=5)
            from utils.visualize import plot_denoising_trajectory
            plot_denoising_trajectory(
                snaps,
                save_path=str(results_dir / "denoising_trajectory.png")
            )

        all_results.append(result)

    # ── Aggregate metrics ──────────────────────────────────────────────────
    summary = metric_tracker.summary()
    print(f"\n{'='*55}")
    print(f"  Evaluation Results ({len(ds)} samples)")
    print(f"  PSNR  Blurry: {summary['psnr_blurry']:.2f} dB  →  "
          f"Deblurred: {summary['psnr_deblurred']:.2f} dB")
    print(f"  SSIM  Blurry: {summary['ssim_blurry']:.3f}    →  "
          f"Deblurred: {summary['ssim_deblurred']:.3f}")
    if cer_before_list:
        print(f"  CER   Blurry: {np.mean(cer_before_list):.1%}    →  "
              f"Deblurred: {np.mean(cer_after_list):.1%}")
    print(f"{'='*55}\n")

    # ── OCR bar chart ──────────────────────────────────────────────────────
    if cer_before_list:
        from utils.visualize import plot_ocr_comparison
        plot_ocr_comparison(
            [r["text"] for r in all_results],
            [r.get("ocr_blurry", "") for r in all_results],
            [r.get("ocr_deblurred", "") for r in all_results],
            cer_before_list, cer_after_list,
            save_path=str(results_dir / "ocr_cer_comparison.png")
        )

    # ── Save metrics JSON ──────────────────────────────────────────────────
    with open(results_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_sample": all_results}, f, indent=2)

    # ── HTML report ────────────────────────────────────────────────────────
    generate_html_report(
        all_results, summary,
        output_path=str(results_dir / "report.html")
    )

    gcam.remove_hooks()
    print(f"All outputs saved in: {results_dir}/")


if __name__ == "__main__":
    evaluate()
