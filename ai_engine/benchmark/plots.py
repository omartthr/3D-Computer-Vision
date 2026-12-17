"""Publication-grade Swiss-editorial benchmark charts and qualitative gallery."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_LABELS = {
    "depth_pointcloud": "Depth Anything V2\n(2.5B Nokta Bulutu)",
    "triposr": "TripoSR\n(Feed-Forward 3B)",
    "zero123_instantmesh": "Zero123++ / InstantMesh\n(Multi-View Diffusion)",
}

MODEL_COLORS = {
    "depth_pointcloud": "#0F766E",  # muted architectural teal
    "triposr": "#1D4ED8",           # royal technical blue
    "zero123_instantmesh": "#334155",  # deep slate
}


def _style_axis(ax) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#334155", labelsize=9)


def plot_metrics_comparison(summary_by_model: Dict[str, Dict[str, Any]], out_path: Path) -> Path:
    """Create a 2x3 grouped bar chart (mean ± std) for geometric and visual benchmark metrics."""
    models = [m for m in ["depth_pointcloud", "triposr", "zero123_instantmesh"] if m in summary_by_model]
    if not models:
        models = list(summary_by_model.keys())

    metric_specs = [
        ("chamfer_l2", "Chamfer Distance (L2) ↓", False),
        ("fscore_005", "F-Score (@0.05) ↑", True),
        ("iou_3d_surface", "3B Yüzey IoU (32³) ↑", True),
        ("psnr", "Çoklu-Açı PSNR (dB) ↑", True),
        ("ssim", "Çoklu-Açı SSIM ↑", True),
        ("inference_sec", "Ortalama Çıkarım Süresi (sn) ↓", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=180)
    fig.patch.set_facecolor("#F9FAFB")
    axes_flat = axes.ravel()

    x = np.arange(len(models))
    labels = [MODEL_LABELS.get(m, m) for m in models]
    colors = [MODEL_COLORS.get(m, "#475569") for m in models]

    for ax, (key, title, _higher_better) in zip(axes_flat, metric_specs):
        _style_axis(ax)
        means = [summary_by_model[m].get(f"{key}_mean", 0.0) or 0.0 for m in models]
        stds = [summary_by_model[m].get(f"{key}_std", 0.0) or 0.0 for m in models]
        bars = ax.bar(x, means, yerr=stds, capsize=4, width=0.52, color=colors, edgecolor="#0F172A", linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ymax = max([m + s for m, s in zip(means, stds)] + [1e-4])
        ax.set_ylim(0, ymax * 1.28)
        for bar, val, std_val in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + std_val + ymax * 0.04,
                f"{val:.3f}" if val < 10 else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )

    fig.suptitle(
        "Tek Görüntüden 3B Nesne Rekonstrüksiyonu — Nicel Benchmark Karşılaştırması (Ortalama ± SS)",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_pareto_tradeoff(summary_by_model: Dict[str, Dict[str, Any]], out_path: Path) -> Path:
    """Plot Speed vs. F-Score and VRAM vs. Chamfer Distance Pareto trade-off panels."""
    models = [m for m in ["depth_pointcloud", "triposr", "zero123_instantmesh"] if m in summary_by_model]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("#F9FAFB")

    # Left: Inference Time (log scale if wide) vs F-Score@0.05
    ax1 = axes[0]
    _style_axis(ax1)
    ax1.grid(axis="x", linestyle="--", linewidth=0.6, color="#E2E8F0", alpha=0.9)
    for m in models:
        t = summary_by_model[m].get("inference_sec_mean") or 0.01
        f1 = summary_by_model[m].get("fscore_005_mean") or 0.0
        ax1.scatter([t], [f1], s=180, color=MODEL_COLORS.get(m, "#475569"), edgecolors="#0F172A", linewidth=1.0, zorder=5)
        ax1.annotate(
            MODEL_LABELS.get(m, m).replace("\n", " "),
            (t, f1),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_xscale("log")
    ax1.set_xlabel("Ortalama Çıkarım Süresi (sn — log ölçek, düşük = hızlı)", fontsize=9.5, color="#334155")
    ax1.set_ylabel("F-Score @0.05 (yüksek = doğru)", fontsize=9.5, color="#334155")
    ax1.set_title("Hız – Geometrik Doğruluk Dengesi", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    # Right: Peak VRAM (or RAM if CPU) vs Chamfer Distance (lower is better)
    ax2 = axes[1]
    _style_axis(ax2)
    ax2.grid(axis="x", linestyle="--", linewidth=0.6, color="#E2E8F0", alpha=0.9)
    use_vram = any((summary_by_model[m].get("peak_vram_mb_mean") or 0) > 0 for m in models)
    mem_key = "peak_vram_mb_mean" if use_vram else "peak_ram_mb_mean"
    mem_lbl = "Tepe GPU VRAM (MB, düşük = hafif)" if use_vram else "Tepe RAM (MB, düşük = hafif)"
    for m in models:
        mem = summary_by_model[m].get(mem_key) or 0.0
        cd = summary_by_model[m].get("chamfer_l2_mean") or 0.0
        ax2.scatter([mem], [cd], s=180, color=MODEL_COLORS.get(m, "#475569"), edgecolors="#0F172A", linewidth=1.0, zorder=5)
        ax2.annotate(
            MODEL_LABELS.get(m, m).replace("\n", " "),
            (mem, cd),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax2.set_xlabel(mem_lbl, fontsize=9.5, color="#334155")
    ax2.set_ylabel("Chamfer Distance L2 (düşük = doğru)", fontsize=9.5, color="#334155")
    ax2.set_title("Bellek Maliyeti – Geometrik Hata Dengesi", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    fig.suptitle(
        "Hesaplama Maliyeti vs. 3B Yeniden Yapılandırma Doğruluğu (Pareto Analizi)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_qualitative_gallery(
    gallery_rows: List[Dict[str, Any]],
    pipelines: List[str],
    out_path: Path,
    max_rows: int = 6,
) -> Path | None:
    """Create a multi-object qualitative visual table: Input | Ground Truth | Model 1 | Model 2 | Model 3."""
    rows = gallery_rows[:max_rows]
    if not rows:
        return None

    col_keys = [("input", "Girdi Fotoğrafı"), ("gt", "Gerçek 3B (GT)")] + [
        (p, MODEL_LABELS.get(p, p).replace("\n", " ")) for p in pipelines
    ]
    n_rows = len(rows)
    n_cols = len(col_keys)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.1 * n_rows), dpi=150)
    fig.patch.set_facecolor("#F9FAFB")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for r_idx, row in enumerate(rows):
        for c_idx, (k, col_title) in enumerate(col_keys):
            ax = axes[r_idx, c_idx]
            img_path = row.get(k)
            if img_path and Path(img_path).is_file():
                ax.imshow(Image.open(img_path).convert("RGB"))
            else:
                ax.set_facecolor("#F1F5F9")
                ax.text(0.5, 0.5, "—", ha="center", va="center", fontsize=14, color="#94A3B8")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.8)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
            if c_idx == 0:
                ax.set_ylabel(
                    f"{row.get('category', '')}\n{row.get('name', '')[:18]}",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#334155",
                    labelpad=6,
                )

    fig.suptitle(
        "Nitel 3B Rekonstrüksiyon Karşılaştırması (ICP Hizalanmış Kanonik Görünüm)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
