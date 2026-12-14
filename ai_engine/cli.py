"""CLI runner for preprocessing and single-image 3D reconstruction pipelines."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from ai_engine.download_models import setup_local_cache_env
from ai_engine.metrics import get_environment_info
from ai_engine.pipelines import DepthPointCloudPipeline, TripoSRPipeline, Zero123Pipeline
from ai_engine.preprocessing import ImagePreprocessor
from ai_engine.schemas import PreprocessConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tek Görüntüden 3B Nesne Modeli Çıkarımı — AI Çıkarım & Kıyaslama CLI"
    )
    parser.add_argument("--image", type=str, required=True, help="Girdi nesne görseli yolu (JPG/PNG/WEBP)")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=["depth_pointcloud"],
        choices=["depth_pointcloud", "triposr", "zero123"],
        help="Çalıştırılacak 3B çıkarım hatları",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/latest", help="Çıktı klasörü")
    parser.add_argument("--rembg-model", type=str, default="u2net", help="rembg segmentasyon modeli (u2net, u2netp, isnet-general-use)")
    parser.add_argument("--target-size", type=int, default=512, help="Ön işleme hedef kare boyutu")
    parser.add_argument("--depth-model", type=str, default="depth-anything/Depth-Anything-V2-Small-hf", help="Depth Anything V2 HF model ID")
    parser.add_argument("--depth-on-masked", action="store_true", help="Derinlik tahmini için arka planı silinmiş görüntüyü kullan (varsayılan: tam bağlam)")
    parser.add_argument("--fov", type=float, default=50.0, help="Varsayılan kamera görüş açısı (derece)")
    parser.add_argument("--allow-low-ram", action="store_true", help="TripoSR CPU düşük RAM korumasını devre dışı bırak")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path(".model_cache").exists():
        setup_local_cache_env(".model_cache")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_info = get_environment_info()
    print(f"[Ortam] CPU cores={env_info['cpu_logical_cores']}, RAM={env_info['ram_total_gb']} GB "
          f"(Boş: {env_info['ram_available_gb']} GB), CUDA={env_info['cuda_available']}")

    # 1. Preprocessing
    pp_cfg = PreprocessConfig(
        rembg_model=args.rembg_model,
        target_size=args.target_size,
    )
    preprocessor = ImagePreprocessor(config=pp_cfg)
    print(f"[Ön İşleme] Başlatılıyor: {args.image} (rembg={args.rembg_model}, size={args.target_size})")
    pp_result = preprocessor.process(args.image, out_dir)
    print(f"[Ön İşleme] Tamamlandı: {pp_result.elapsed_sec:.2f} sn | Ön plan oranı: {pp_result.foreground_coverage*100:.1f}% | "
          f"Tepe RAM: {pp_result.peak_ram_mb:.1f} MB")

    # 2. Pipelines
    results: List[dict] = []
    for name in args.pipelines:
        if name == "depth_pointcloud":
            pipe = DepthPointCloudPipeline(
                model_id=args.depth_model,
                fov_deg=args.fov,
                use_context_rgb=not args.depth_on_masked,
            )
        elif name == "triposr":
            pipe = TripoSRPipeline(allow_low_ram=args.allow_low_ram)
        elif name == "zero123":
            pipe = Zero123Pipeline()
        else:
            continue

        print(f"\n[Model: {pipe.name}] Çalıştırılıyor ({pipe.paradigm})...")
        res = pipe.run(pp_result, out_dir)
        pipe.unload()
        results.append(res.to_dict())

        if res.status == "success":
            sm = res.system_metrics
            gs = res.geometry_stats
            print(
                f"[Model: {pipe.name}] BAŞARILI | Toplam: {sm.total_sec:.2f} sn "
                f"(Yükleme: {sm.model_load_sec:.2f}s, Çıkarım: {sm.inference_sec:.2f}s, Son-işlem: {sm.postprocess_sec:.2f}s) | "
                f"Tepe RAM: {sm.peak_ram_mb:.1f} MB"
            )
            if gs.output_type == "point_cloud":
                print(
                    f"  -> Nokta sayısı: {gs.num_points:,} (SOR öncesi: {gs.num_points_before_filter:,}) | "
                    f"Boyut: {gs.primary_file_size_mb:.2f} MB"
                )
            else:
                print(
                    f"  -> Vertex: {gs.num_vertices:,}, Face: {gs.num_faces:,}, Watertight: {gs.is_watertight} | "
                    f"Boyut: {gs.primary_file_size_mb:.2f} MB"
                )
        else:
            print(f"[Model: {pipe.name}] {res.status.upper()} | {res.error_message}")

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env_info,
        "preprocessing": pp_result.to_dict(),
        "pipelines": results,
    }
    report_path = out_dir / "experiment_metrics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Kayıt] Tüm deney metrikleri kaydedildi: {report_path}")


if __name__ == "__main__":
    main()
