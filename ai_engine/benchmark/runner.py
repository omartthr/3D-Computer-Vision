"""Resumable Multi-Object 3D Reconstruction Academic Benchmark Runner (Stage 3)."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ai_engine.benchmark.dataset import (
    BenchmarkObject,
    GSODatasetManager,
    create_synthetic_benchmark_dataset,
)
from ai_engine.benchmark.geometry_metrics import evaluate_geometry
from ai_engine.benchmark.plots import (
    plot_metrics_comparison,
    plot_pareto_tradeoff,
    plot_qualitative_gallery,
)
from ai_engine.benchmark.visual_metrics import VisualEvaluator
from ai_engine.download_models import setup_local_cache_env
from ai_engine.metrics import get_environment_info
from ai_engine.pipelines import DepthPointCloudPipeline, TripoSRPipeline, Zero123Pipeline
from ai_engine.preprocessing import ImagePreprocessor
from ai_engine.schemas import PreprocessConfig, PreprocessResult


NUMERIC_METRIC_KEYS = [
    "chamfer_l2",
    "chamfer_l2_sq",
    "precision_005",
    "recall_005",
    "fscore_005",
    "precision_010",
    "recall_010",
    "fscore_010",
    "iou_3d_volumetric",
    "iou_3d_surface",
    "psnr",
    "ssim",
    "lpips",
    "clip_similarity",
    "inference_sec",
    "total_sec",
    "peak_ram_mb",
    "peak_vram_mb",
    "primary_file_size_mb",
]


def _aggregate_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean and std for every numeric metric across successful rows."""
    agg: Dict[str, Any] = {"count_success": len(rows)}
    for k in NUMERIC_METRIC_KEYS:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if vals:
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 5)
            agg[f"{k}_std"] = round(float(np.std(vals)), 5)
        else:
            agg[f"{k}_mean"] = None
            agg[f"{k}_std"] = None
    return agg


def _fmt_ms(agg: Dict[str, Any], key: str, dec: int = 3) -> str:
    m = agg.get(f"{key}_mean")
    s = agg.get(f"{key}_std")
    if m is None:
        return "—"
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def format_benchmark_markdown(
    summary_by_model: Dict[str, Dict[str, Any]],
    summary_by_category: Dict[str, Dict[str, Dict[str, Any]]],
    env_info: Dict[str, Any],
    num_objects: int,
) -> str:
    """Format academic paper Markdown summary tables (overall + per-category)."""
    gpu = env_info.get("gpu_name") or f"CPU ({env_info.get('cpu_logical_cores')} çekirdek)"
    lines = [
        "# Aşama 3 — Akademik 3B Benchmark Sonuç Özeti",
        "",
        f"- **Donanım:** {gpu} | RAM: `{env_info.get('ram_total_gb')} GB` | PyTorch: `{env_info.get('packages', {}).get('torch')}`",
        f"- **Değerlendirilen Nesne Sayısı:** `{num_objects}`",
        "",
        "## 1. Genel Nicel Karşılaştırma Tablosu (Ortalama ± Standart Sapma)",
        "",
        "| Model | N | Chamfer L2 ↓ | F-Score @0.05 ↑ | Precision @0.05 | Recall @0.05 | F-Score @0.10 ↑ | 3B Vol. IoU ↑ | 3B Yüzey IoU ↑ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | CLIP ↑ | Çıkarım (sn) ↓ | Tepe VRAM (MB) |",
        "| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m, agg in summary_by_model.items():
        lines.append(
            f"| `{m}` | {agg['count_success']} | "
            f"{_fmt_ms(agg, 'chamfer_l2', 4)} | {_fmt_ms(agg, 'fscore_005', 3)} | "
            f"{_fmt_ms(agg, 'precision_005', 3)} | {_fmt_ms(agg, 'recall_005', 3)} | "
            f"{_fmt_ms(agg, 'fscore_010', 3)} | {_fmt_ms(agg, 'iou_3d_volumetric', 3)} | "
            f"{_fmt_ms(agg, 'iou_3d_surface', 3)} | {_fmt_ms(agg, 'psnr', 2)} | "
            f"{_fmt_ms(agg, 'ssim', 3)} | {_fmt_ms(agg, 'lpips', 3)} | "
            f"{_fmt_ms(agg, 'clip_similarity', 3)} | {_fmt_ms(agg, 'inference_sec', 2)} | "
            f"{_fmt_ms(agg, 'peak_vram_mb', 1)} |"
        )

    lines.extend(["", "## 2. Kategori Bazlı Chamfer Distance (L2 ↓) ve F-Score (@0.05 ↑)", ""])
    models = list(summary_by_model.keys())
    header = "| Kategori | " + " | ".join(f"`{m}` (CD ↓ / F@0.05 ↑)" for m in models) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in models) + " |"
    lines.extend([header, sep])
    for cat, m_dict in sorted(summary_by_category.items()):
        cells = []
        for m in models:
            agg = m_dict.get(m)
            if agg and agg.get("chamfer_l2_mean") is not None:
                cells.append(f"{agg['chamfer_l2_mean']:.4f} / {agg['fscore_005_mean']:.3f}")
            else:
                cells.append("—")
        lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    objects: List[BenchmarkObject],
    pipelines: List[str],
    output_dir: str | Path,
    tsr_dir: Optional[str] = None,
    instantmesh_dir: Optional[str] = None,
    instantmesh_config: str = "instant-mesh-large.yaml",
    diffusion_steps: int = 75,
    enable_lpips: bool = True,
    enable_clip: bool = True,
    eval_points: int = 10_000,
    resume: bool = True,
) -> Dict[str, Any]:
    """Execute full multi-object, multi-model benchmark with warm model reuse & resume checkpointing."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    env_info = get_environment_info()

    # Step 1: Preprocess all benchmark objects once with shared rembg session
    preprocessor = ImagePreprocessor(config=PreprocessConfig(rembg_model="u2net", target_size=512))
    pp_map: Dict[str, PreprocessResult] = {}
    print(f"\n[Aşama 3 — 1/3] Ön işleme başlatılıyor ({len(objects)} nesne)...")
    for obj in objects:
        obj_out = out_root / "runs" / obj.object_id
        pp_json = obj_out / "preprocess.json"
        if resume and pp_json.is_file():
            pp_map[obj.object_id] = PreprocessResult(**json.loads(pp_json.read_text(encoding="utf-8")))
            continue
        pp_res = preprocessor.process(obj.input_image_path, obj_out)
        pp_json.write_text(json.dumps(pp_res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        pp_map[obj.object_id] = pp_res
        print(f"  [Ön İşleme] {obj.object_id}: {pp_res.elapsed_sec:.2f} sn (ön plan %{pp_res.foreground_coverage*100:.1f})")

    # Step 2: Run each pipeline warmly across all objects (one model in VRAM at a time!)
    inf_records: Dict[tuple[str, str], Dict[str, Any]] = {}
    print(f"\n[Aşama 3 — 2/3] 3B Çıkarım Hatları Çalıştırılıyor ({pipelines})...")
    for pname in pipelines:
        if pname == "depth_pointcloud":
            pipe = DepthPointCloudPipeline(export_preview=False)
        elif pname == "triposr":
            pipe = TripoSRPipeline(tsr_repo_dir=tsr_dir, export_preview=False)
        elif pname == "zero123":
            pipe = Zero123Pipeline(
                instantmesh_dir=instantmesh_dir,
                config_name=instantmesh_config,
                diffusion_steps=diffusion_steps,
                export_preview=False,
            )
        else:
            continue

        print(f"\n--- Pipeline: {pipe.name} ({pipe.paradigm}) ---")
        for idx, obj in enumerate(objects, start=1):
            obj_out = out_root / "runs" / obj.object_id
            res_json = obj_out / f"inference_{pipe.name}.json"
            if resume and res_json.is_file():
                cached = json.loads(res_json.read_text(encoding="utf-8"))
                if cached.get("status") == "success":
                    inf_records[(obj.object_id, pipe.name)] = cached
                    print(f"  [{idx}/{len(objects)}] {obj.object_id} -> önbellekten yüklendi")
                    continue

            res = pipe.run(pp_map[obj.object_id], obj_out)
            res_dict = res.to_dict()
            res_json.write_text(json.dumps(res_dict, indent=2, ensure_ascii=False), encoding="utf-8")
            inf_records[(obj.object_id, pipe.name)] = res_dict
            if res.status == "success":
                sm = res.system_metrics
                print(f"  [{idx}/{len(objects)}] {obj.object_id} -> OK ({sm.inference_sec:.2f}s, VRAM={sm.peak_vram_mb})")
            else:
                print(f"  [{idx}/{len(objects)}] {obj.object_id} -> {res.status.upper()}: {res.error_message}")

        pipe.unload()

    # Step 3: Evaluate all geometric + multi-view visual metrics against Ground-Truth meshes
    print(f"\n[Aşama 3 — 3/3] Geometrik (CD, F-Score, 3B IoU) ve Görsel (PSNR, SSIM, LPIPS, CLIP) Değerlendirme...")
    vis_eval = VisualEvaluator(enable_lpips=enable_lpips, enable_clip=enable_clip)
    eval_rows: List[Dict[str, Any]] = []
    gallery_rows: List[Dict[str, Any]] = []
    pipeline_canonical_names = [
        {"depth_pointcloud": "depth_pointcloud", "triposr": "triposr", "zero123": "zero123_instantmesh"}[p]
        for p in pipelines
    ]

    for obj in objects:
        renders_dir = out_root / "eval_renders" / obj.object_id
        renders_dir.mkdir(parents=True, exist_ok=True)
        gt_views_cache = None
        g_row: Dict[str, Any] = {
            "object_id": obj.object_id,
            "name": obj.name,
            "category": obj.category,
            "input": obj.input_image_path,
        }

        for pname in pipeline_canonical_names:
            rec = inf_records.get((obj.object_id, pname))
            if not rec or rec.get("status") != "success":
                eval_rows.append(
                    {
                        "object_id": obj.object_id,
                        "name": obj.name,
                        "category": obj.category,
                        "pipeline": pname,
                        "status": rec.get("status", "missing") if rec else "missing",
                        "error_message": rec.get("error_message") if rec else "missing",
                    }
                )
                continue

            files = rec.get("output_files") or {}
            pred_path = files.get("mesh_glb") or files.get("mesh_obj") or files.get("pointcloud_ply")
            sm = rec.get("system_metrics") or {}
            gs = rec.get("geometry_stats") or {}

            try:
                g_metrics, _, pred_aligned, gt_norm = evaluate_geometry(
                    pred_asset_path=pred_path,
                    gt_mesh_path=obj.gt_mesh_path,
                    num_points=eval_points,
                )
                v_metrics, pred_views, gt_views_cache = vis_eval.evaluate_assets(
                    pred_aligned=pred_aligned,
                    gt_norm=gt_norm,
                    gt_views_cache=gt_views_cache,
                )

                # Save canonical front-3/4 view (azimuth 45 deg = index 1) for qualitative gallery
                gt_thumb = renders_dir / "gt_az45.png"
                if not gt_thumb.is_file() and len(gt_views_cache) > 1:
                    Image.fromarray(gt_views_cache[1]).save(gt_thumb)
                g_row["gt"] = str(gt_thumb)

                pred_thumb = renders_dir / f"{pname}_az45.png"
                if len(pred_views) > 1:
                    Image.fromarray(pred_views[1]).save(pred_thumb)
                g_row[pname] = str(pred_thumb)

                row: Dict[str, Any] = {
                    "object_id": obj.object_id,
                    "name": obj.name,
                    "category": obj.category,
                    "pipeline": pname,
                    "status": "success",
                    **g_metrics.to_dict(),
                    **v_metrics.to_dict(),
                    "inference_sec": sm.get("inference_sec"),
                    "total_sec": sm.get("total_sec"),
                    "peak_ram_mb": sm.get("peak_ram_mb"),
                    "peak_vram_mb": sm.get("peak_vram_mb"),
                    "num_points": gs.get("num_points"),
                    "num_vertices": gs.get("num_vertices"),
                    "num_faces": gs.get("num_faces"),
                    "is_watertight": gs.get("is_watertight"),
                    "primary_file_size_mb": gs.get("primary_file_size_mb"),
                }
                eval_rows.append(row)
                print(
                    f"  [Eval] {obj.object_id} | {pname:20s} | CD={g_metrics.chamfer_l2:.4f} | "
                    f"F@0.05={g_metrics.fscore_005:.3f} | PSNR={v_metrics.psnr:.2f} | SSIM={v_metrics.ssim:.3f}"
                )
            except Exception as exc:
                eval_rows.append(
                    {
                        "object_id": obj.object_id,
                        "name": obj.name,
                        "category": obj.category,
                        "pipeline": pname,
                        "status": "eval_failed",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(f"  [Eval HATA] {obj.object_id} | {pname}: {exc}")

        gallery_rows.append(g_row)

    vis_eval.unload()

    # Aggregate overall & per-category summaries
    summary_by_model: Dict[str, Dict[str, Any]] = {}
    summary_by_category: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for pname in pipeline_canonical_names:
        m_rows = [r for r in eval_rows if r.get("pipeline") == pname and r.get("status") == "success"]
        summary_by_model[pname] = _aggregate_stats(m_rows)

    for obj in objects:
        cat = obj.category
        summary_by_category.setdefault(cat, {})
        for pname in pipeline_canonical_names:
            c_rows = [
                r
                for r in eval_rows
                if r.get("category") == cat and r.get("pipeline") == pname and r.get("status") == "success"
            ]
            summary_by_category[cat][pname] = _aggregate_stats(c_rows)

    # Save CSV, JSON, Markdown, and publication figures
    csv_path = out_root / "benchmark_per_object.csv"
    all_fields: List[str] = []
    for r in eval_rows:
        for k in r.keys():
            if k not in all_fields:
                all_fields.append(k)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(eval_rows)

    md_text = format_benchmark_markdown(summary_by_model, summary_by_category, env_info, len(objects))
    md_path = out_root / "benchmark_summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    artifacts: Dict[str, str] = {
        "csv": str(csv_path),
        "summary_md": str(md_path),
    }

    if any(v["count_success"] > 0 for v in summary_by_model.values()):
        artifacts["metrics_plot"] = str(
            plot_metrics_comparison(summary_by_model, out_root / "benchmark_metrics_comparison.png")
        )
        artifacts["pareto_plot"] = str(
            plot_pareto_tradeoff(summary_by_model, out_root / "benchmark_pareto_speed_vs_accuracy.png")
        )
        gal = plot_qualitative_gallery(
            gallery_rows, pipeline_canonical_names, out_root / "benchmark_qualitative_gallery.png"
        )
        if gal is not None:
            artifacts["qualitative_gallery"] = str(gal)

    full_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env_info,
        "num_objects": len(objects),
        "pipelines": pipeline_canonical_names,
        "summary_by_model": summary_by_model,
        "summary_by_category": summary_by_category,
        "per_object": eval_rows,
        "artifacts": artifacts,
    }
    json_path = out_root / "benchmark_results.json"
    json_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Tamamlandı] Benchmark raporu kaydedildi: {json_path}")
    return full_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aşama 3 — Akademik 3B Benchmark Çalıştırıcı")
    parser.add_argument("--dataset-dir", type=str, default="data/gso_benchmark", help="GSO veya sentetik veri seti klasörü")
    parser.add_argument("--num-objects", type=int, default=12, help="GSO alt kümesindeki nesne sayısı")
    parser.add_argument("--synthetic", action="store_true", help="Çevrimdışı test için 2 nesnelik sentetik 3B veri seti kullan")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=["depth_pointcloud", "triposr", "zero123"],
        choices=["depth_pointcloud", "triposr", "zero123"],
        help="Kıyaslanacak 3B modeller",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/stage3_benchmark", help="Benchmark çıktı dizini")
    parser.add_argument("--tsr-dir", type=str, default=None, help="TripoSR repo yolu")
    parser.add_argument("--instantmesh-dir", type=str, default=None, help="InstantMesh repo yolu")
    parser.add_argument("--instantmesh-config", type=str, default="instant-mesh-large.yaml")
    parser.add_argument("--diffusion-steps", type=int, default=75)
    parser.add_argument("--no-lpips", action="store_true", help="LPIPS değerlendirmesini kapat")
    parser.add_argument("--no-clip", action="store_true", help="CLIP değerlendirmesini kapat")
    parser.add_argument("--eval-points", type=int, default=10_000, help="Chamfer/F-Score örnekleme nokta sayısı")
    parser.add_argument("--no-resume", action="store_true", help="Önceki sonuçları yeniden hesapla")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path(".model_cache").exists():
        setup_local_cache_env(".model_cache")

    if args.synthetic:
        objects = create_synthetic_benchmark_dataset(args.dataset_dir)
    else:
        mgr = GSODatasetManager(args.dataset_dir)
        objects = mgr.prepare_subset(num_objects=args.num_objects)

    if not objects:
        raise RuntimeError("Değerlendirilecek benchmark nesnesi hazırlanamadı.")

    run_benchmark(
        objects=objects,
        pipelines=args.pipelines,
        output_dir=args.output_dir,
        tsr_dir=args.tsr_dir,
        instantmesh_dir=args.instantmesh_dir,
        instantmesh_config=args.instantmesh_config,
        diffusion_steps=args.diffusion_steps,
        enable_lpips=not args.no_lpips,
        enable_clip=not args.no_clip,
        eval_points=args.eval_points,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
