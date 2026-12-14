"""3-Way Comparison Sheet & Academic Markdown Table Generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def format_comparison_markdown(report: Dict[str, Any]) -> str:
    """Format experiment_metrics.json into an academic Markdown comparison table."""
    env = report.get("environment", {})
    pp = report.get("preprocessing", {})
    pipes: List[Dict[str, Any]] = report.get("pipelines", [])

    gpu_str = env.get("gpu_name") or "Yok (CPU)"
    lines = [
        "### Üçlü Model Karşılaştırma Özeti",
        "",
        f"- **Donanım:** {gpu_str} | CPU Çekirdek: `{env.get('cpu_logical_cores')}` | RAM: `{env.get('ram_total_gb')} GB`",
        f"- **Girdi:** `{pp.get('input_path')}` (`{pp.get('original_size')}` → `{pp.get('processed_size')}`)",
        f"- **Ön İşleme (`rembg/{pp.get('rembg_model')}`):** `{pp.get('elapsed_sec')} sn` | Ön plan oranı: `{(pp.get('foreground_coverage') or 0) * 100:.1f}%`",
        "",
        "| Model / Hat | Paradigma | Cihaz | Çıkarım (sn) | Toplam (sn) | Tepe RAM (MB) | Tepe VRAM (MB) | Geometri (Nokta / Vertex-Face) | Watertight | Boyut (MB) | Durum |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for p in pipes:
        name = p.get("pipeline_name", "-")
        paradigm = p.get("paradigm", "-")
        status = p.get("status", "unknown")
        sm = p.get("system_metrics") or {}
        gs = p.get("geometry_stats") or {}

        dev = sm.get("device", "-")
        inf_s = f"{sm['inference_sec']:.2f}" if "inference_sec" in sm else "—"
        tot_s = f"{sm['total_sec']:.2f}" if "total_sec" in sm else "—"
        ram_mb = f"{sm['peak_ram_mb']:.1f}" if "peak_ram_mb" in sm else "—"
        vram_mb = f"{sm['peak_vram_mb']:.1f}" if sm.get("peak_vram_mb") is not None else "—"

        out_type = gs.get("output_type")
        if out_type == "point_cloud":
            geom = f"{gs.get('num_points', 0):,} nokta"
            wt = "Hayır (2.5B)"
        elif out_type == "mesh":
            geom = f"{gs.get('num_vertices', 0):,} V / {gs.get('num_faces', 0):,} F"
            wt = "Evet" if gs.get("is_watertight") else "Hayır"
        elif out_type == "multiview_images":
            geom = "6-Açı Görüntü"
            wt = "—"
        else:
            geom = "—"
            wt = "—"

        fsize = f"{gs['primary_file_size_mb']:.2f}" if "primary_file_size_mb" in gs else "—"
        lines.append(
            f"| `{name}` | {paradigm} | {dev} | {inf_s} | {tot_s} | {ram_mb} | {vram_mb} | {geom} | {wt} | {fsize} | {status} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_comparison_figure(report: Dict[str, Any], out_path: Path) -> Optional[Path]:
    """Create a clean editorial side-by-side comparison figure across all completed pipelines."""
    pp = report.get("preprocessing", {})
    pipes: List[Dict[str, Any]] = report.get("pipelines", [])

    panels: List[tuple[str, str, Path]] = []

    rgba_p = Path(pp.get("rgba_path", ""))
    if rgba_p.is_file():
        panels.append(("Ön İşleme (rembg)", f"{pp.get('elapsed_sec', 0):.2f} sn · 512×512", rgba_p))

    for p in pipes:
        if p.get("status") != "success":
            continue
        files = p.get("output_files") or {}
        sm = p.get("system_metrics") or {}
        gs = p.get("geometry_stats") or {}
        preview = files.get("multiview_preview_png") or files.get("multiview_grid_png") or files.get("depth_map_png")
        if preview and Path(preview).is_file():
            vram_txt = f" · VRAM {sm['peak_vram_mb']:.0f} MB" if sm.get("peak_vram_mb") is not None else ""
            if gs.get("output_type") == "point_cloud":
                geom_txt = f"{gs.get('num_points', 0):,} nokta"
            elif gs.get("output_type") == "mesh":
                geom_txt = f"{gs.get('num_vertices', 0):,} V / {gs.get('num_faces', 0):,} F"
            else:
                geom_txt = gs.get("output_type", "")
            sub = f"{sm.get('inference_sec', 0):.2f} sn{vram_txt} · {geom_txt}"
            panels.append((p.get("pipeline_name", "model"), sub, Path(preview)))

    if not panels:
        return None

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.4), dpi=160)
    fig.patch.set_facecolor("#F9FAFB")
    if n == 1:
        axes = [axes]

    for ax, (title, sub, img_path) in zip(axes, panels):
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{title}\n{sub}", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(1.0)

    env = report.get("environment", {})
    hw = env.get("gpu_name") or f"CPU ({env.get('cpu_logical_cores')} çekirdek)"
    fig.suptitle(
        f"Tek Görüntüden 3B Rekonstrüksiyon — Model Karşılaştırması ({hw})",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def generate_comparison_artifacts(output_dir: str | Path, report: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Generate both Markdown comparison table and visual comparison grid inside output_dir."""
    out_dir = Path(output_dir)
    if report is None:
        metrics_path = out_dir / "experiment_metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Metrik dosyası bulunamadı: {metrics_path}")
        report = json.loads(metrics_path.read_text(encoding="utf-8"))

    artifacts: Dict[str, str] = {}

    md_text = format_comparison_markdown(report)
    md_path = out_dir / "comparison_table.md"
    md_path.write_text(md_text, encoding="utf-8")
    artifacts["comparison_table_md"] = str(md_path)

    fig_path = out_dir / "comparison_grid.png"
    saved_fig = build_comparison_figure(report, fig_path)
    if saved_fig is not None:
        artifacts["comparison_grid_png"] = str(saved_fig)

    return artifacts
