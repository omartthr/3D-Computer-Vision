"""Shared FastAPI REST API serving both Flutter (Mobile) and Vue 3 (Web) clients."""

from __future__ import annotations

import json
import mimetypes
import shutil
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

from ai_engine.metrics import get_environment_info
from ai_engine.pipelines import Hunyuan3DPipeline, TripoSRPipeline, Zero123Pipeline
from backend import __version__
from backend.config import BackendSettings
from backend.database import JobDatabase
from backend.models import (
    HealthResponse,
    JobCreateResponse,
    JobDetailResponse,
    JobListItem,
    JobListResponse,
    PipelineCapability,
)
from backend.worker import JobQueueWorker


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VALID_PIPELINES = {"depth_pointcloud", "triposr", "zero123", "hunyuan3d"}

CUSTOM_MIME_TYPES = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".ply": "application/octet-stream",
    ".obj": "text/plain; charset=utf-8",
    ".json": "application/json",
    ".md": "text/markdown; charset=utf-8",
}


def _parse_pipelines_param(raw: str) -> List[str]:
    text = (raw or "depth_pointcloud").strip().lower()
    if text == "all":
        return ["depth_pointcloud", "triposr", "zero123", "hunyuan3d"]
    items = [x.strip() for x in text.split(",") if x.strip()]
    if not items:
        return ["depth_pointcloud"]
    invalid = [x for x in items if x not in VALID_PIPELINES]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Geçersiz model seçimi: {invalid}. Geçerli seçenekler: depth_pointcloud, triposr, zero123, hunyuan3d, all",
        )
    # Preserve order while deduplicating
    seen: set[str] = set()
    ordered: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _build_capabilities(settings: BackendSettings) -> List[PipelineCapability]:
    has_cuda = bool(torch.cuda.is_available())
    has_remote = bool(settings.remote_gpu_url)
    tsr_info = TripoSRPipeline.check_readiness(tsr_repo_dir=settings.tsr_repo_dir)
    z123_info = Zero123Pipeline.check_readiness(instantmesh_dir=settings.instantmesh_repo_dir)
    hy3d_info = Hunyuan3DPipeline.check_readiness(hunyuan3d_dir=settings.hunyuan3d_repo_dir)

    caps: List[PipelineCapability] = [
        PipelineCapability(
            name="depth_pointcloud",
            display_name="Depth Anything V2 (3B Nokta Bulutu)",
            paradigm="Monocular Depth -> Point Cloud (2.5D)",
            output_formats=[".ply", ".png"],
            available=True,
            execution_target="local_gpu" if has_cuda else "local_cpu",
            note="Anlık önizleme; CPU ve GPU'da çalışır (2.5B ön yüzey).",
        )
    ]

    if has_cuda and tsr_info["ready_for_inference"]:
        caps.append(
            PipelineCapability(
                name="triposr",
                display_name="TripoSR (Hızlı Kapalı 3B Mesh)",
                paradigm="Feed-Forward 3D Generation (Closed Mesh)",
                output_formats=[".glb", ".obj"],
                available=True,
                execution_target="local_gpu",
                note="Önerilen varsayılan tam 3B model (~2-3 sn GPU, 2.4 GB VRAM).",
            )
        )
    elif has_remote:
        caps.append(
            PipelineCapability(
                name="triposr",
                display_name="TripoSR (Hızlı Kapalı 3B Mesh)",
                paradigm="Feed-Forward 3D Generation (Closed Mesh)",
                output_formats=[".glb", ".obj"],
                available=True,
                execution_target="remote_colab_gpu",
                note="Bağlı Colab GPU sunucusu üzerinden çalıştırılır.",
            )
        )
    else:
        caps.append(
            PipelineCapability(
                name="triposr",
                display_name="TripoSR (Hızlı Kapalı 3B Mesh)",
                paradigm="Feed-Forward 3D Generation (Closed Mesh)",
                output_formats=[".glb", ".obj"],
                available=False,
                execution_target="unavailable",
                note="Colab GPU sunucusu veya CUDA GPU gerektirir.",
            )
        )

    if has_cuda and z123_info["ready_for_instantmesh"]:
        caps.append(
            PipelineCapability(
                name="zero123",
                display_name="Zero123++ + InstantMesh (Yüksek Doku 3B)",
                paradigm="Multi-View Diffusion -> 3D Mesh (Closed Mesh)",
                output_formats=[".glb", ".obj", ".png"],
                available=True,
                execution_target="local_gpu",
                note="Çoklu-açı difüzyon ile yüksek doku kalitesi (~40-60 sn GPU, ~8 GB VRAM).",
            )
        )
    elif has_remote:
        caps.append(
            PipelineCapability(
                name="zero123",
                display_name="Zero123++ + InstantMesh (Yüksek Doku 3B)",
                paradigm="Multi-View Diffusion -> 3D Mesh (Closed Mesh)",
                output_formats=[".glb", ".obj", ".png"],
                available=True,
                execution_target="remote_colab_gpu",
                note="Bağlı Colab GPU sunucusu üzerinden çalıştırılır.",
            )
        )
    else:
        caps.append(
            PipelineCapability(
                name="zero123",
                display_name="Zero123++ + InstantMesh (Yüksek Doku 3B)",
                paradigm="Multi-View Diffusion -> 3D Mesh (Closed Mesh)",
                output_formats=[".glb", ".obj", ".png"],
                available=False,
                execution_target="unavailable",
                note="12-16 GB+ CUDA VRAM (Colab GPU sunucusu) gerektirir.",
            )
        )

    if has_cuda and hy3d_info["ready_for_inference"]:
        tex_note = (
            "PBR doku boyama hazır"
            if hy3d_info["ready_for_texture_paint"]
            else "Şekil üretimi hazır (PBR rasterizer opsiyonel)"
        )
        caps.append(
            PipelineCapability(
                name="hunyuan3d",
                display_name="Hunyuan3D-2 (Yeni Nesil DiT + PBR 3B)",
                paradigm="3D Native Flow-Matching DiT + PBR Paint (Closed Mesh)",
                output_formats=[".glb", ".obj", ".png"],
                available=True,
                execution_target="local_gpu",
                note=f"2025/2026 SOTA keskin geometri & PBR doku ({tex_note}; L4/A100 önerilir).",
            )
        )
    elif has_remote:
        caps.append(
            PipelineCapability(
                name="hunyuan3d",
                display_name="Hunyuan3D-2 (Yeni Nesil DiT + PBR 3B)",
                paradigm="3D Native Flow-Matching DiT + PBR Paint (Closed Mesh)",
                output_formats=[".glb", ".obj", ".png"],
                available=True,
                execution_target="remote_colab_gpu",
                note="Bağlı Colab GPU sunucusu üzerinden çalıştırılır.",
            )
        )
    else:
        caps.append(
            PipelineCapability(
                name="hunyuan3d",
                display_name="Hunyuan3D-2 (Yeni Nesil DiT + PBR 3B)",
                paradigm="3D Native Flow-Matching DiT + PBR Paint (Closed Mesh)",
                output_formats=[".glb", ".obj", ".png"],
                available=False,
                execution_target="unavailable",
                note="Colab Pro L4 (22.5 GB) / A100 (40 GB) veya T4 CUDA GPU gerektirir.",
            )
        )

    return caps


def create_app(settings: Optional[BackendSettings] = None) -> FastAPI:
    cfg = settings or BackendSettings()
    cfg.ensure_dirs()
    db = JobDatabase(cfg.db_path)
    worker = JobQueueWorker(cfg, db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        worker.start()
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(
        title="Single-Image 3D Object Reconstruction API",
        description=(
            "Tek görüntüden 3B nesne modeli çıkarımı (Depth Anything V2, TripoSR, Zero123++ / InstantMesh) "
            "ve akademik benchmark sonuçları için ortak Web (Vue 3) & Mobil (Flutter) REST API."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose internals on app.state for inspection/testing
    app.state.settings = cfg
    app.state.db = db
    app.state.worker = worker

    @app.get("/", tags=["System"])
    def root() -> Dict[str, Any]:
        return {
            "service": "Single-Image 3D Object Reconstruction API",
            "version": __version__,
            "docs": "/docs",
            "health": "/api/health",
            "benchmark": "/api/benchmark",
        }

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        env = get_environment_info()
        return HealthResponse(
            status="ok",
            version=__version__,
            device="cuda" if env["cuda_available"] else "cpu",
            gpu_name=env.get("gpu_name"),
            ram_total_gb=float(env["ram_total_gb"]),
            remote_gpu_connected=bool(cfg.remote_gpu_url),
            queue_size=worker.queue_size(),
            active_job_id=worker.active_job_id,
            pipelines=_build_capabilities(cfg),
        )

    @app.post("/api/jobs", response_model=JobCreateResponse, status_code=status.HTTP_202_ACCEPTED, tags=["Jobs"])
    async def create_job(
        file: UploadFile = File(..., description="Tek nesne içeren RGB fotoğraf (JPG, PNG, WEBP)"),
        pipelines: str = Form("depth_pointcloud", description="depth_pointcloud, triposr, zero123 veya all"),
        session_id: Optional[str] = Form(None, description="İstemci oturum veya cihaz kimliği"),
        rembg_model: str = Form("u2net", description="Arka plan temizleme modeli (u2net, u2netp, isnet-general-use)"),
        fov_deg: float = Form(50.0, description="Derinlik geri yansıtma kamera görüş açısı"),
        depth_on_masked: bool = Form(False, description="Derinlik kestirimini maskelenmiş görselde çalıştır"),
        diffusion_steps: int = Form(75, description="Zero123++ difüzyon adım sayısı"),
        instantmesh_config: str = Form("instant-mesh-large.yaml", description="InstantMesh yapılandırması"),
        export_texmap: bool = Form(True, description="Zero123++ / InstantMesh için yüksek çözünürlüklü UV doku kaplaması"),
        triposr_mc_res: int = Form(320, description="TripoSR Marching Cubes çözünürlüğü (GPU: 256-320)"),
        hunyuan3d_variant: str = Form("v2", description="Hunyuan3D-2 varyantı (v2 veya v2mini)"),
        hunyuan3d_steps: int = Form(30, description="Hunyuan3D-2 DiT çıkarım adım sayısı"),
        hunyuan3d_texture: bool = Form(True, description="Hunyuan3D-2 PBR doku boyaması (L4/A100 önerilir)"),
        x_session_id: Optional[str] = Header(default=None),
    ) -> JobCreateResponse:
        selected = _parse_pipelines_param(pipelines)
        eff_session = (session_id or x_session_id or "default").strip()[:64] or "default"

        orig_name = Path(file.filename or "upload.png").name
        ext = Path(orig_name).suffix.lower() or ".png"
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Desteklenmeyen dosya uzantısı ({ext}). Desteklenenler: JPG, PNG, WEBP.",
            )

        raw_bytes = await file.read()
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        if not raw_bytes:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Boş dosya yüklendi.")
        if len(raw_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Dosya boyutu sınırı aşıldı (en fazla {cfg.max_upload_mb} MB).",
            )

        # Validate image integrity before queuing
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Geçersiz veya bozuk görsel dosyası. Lütfen geçerli bir JPG, PNG veya WEBP fotoğraf yükleyin.",
            )

        job_id = uuid.uuid4().hex[:12]
        job_dir = cfg.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / f"input{ext}"
        input_path.write_bytes(raw_bytes)

        options = {
            "rembg_model": rembg_model,
            "fov_deg": fov_deg,
            "depth_on_masked": depth_on_masked,
            "diffusion_steps": max(20, min(100, int(diffusion_steps))),
            "instantmesh_config": instantmesh_config,
            "export_texmap": export_texmap,
            "triposr_mc_res": max(128, min(384, int(triposr_mc_res))),
            "hunyuan3d_variant": hunyuan3d_variant if hunyuan3d_variant in {"v2", "v2mini"} else "v2",
            "hunyuan3d_steps": max(5, min(60, int(hunyuan3d_steps))),
            "hunyuan3d_texture": bool(hunyuan3d_texture),
        }
        job = db.create_job(
            job_id=job_id,
            session_id=eff_session,
            selected_pipelines=selected,
            options=options,
            input_filename=orig_name,
            input_path=str(input_path),
        )
        worker.enqueue(job_id)

        return JobCreateResponse(
            job_id=job["job_id"],
            session_id=job["session_id"],
            status=job["status"],
            stage=job["stage"],
            stage_label=job["stage_label"],
            progress_pct=job["progress_pct"],
            selected_pipelines=job["selected_pipelines"],
            created_at=job["created_at"],
            poll_url=f"/api/jobs/{job['job_id']}",
        )

    @app.get("/api/jobs", response_model=JobListResponse, tags=["Jobs"])
    def list_jobs(
        session_id: Optional[str] = Query(default=None),
        job_status: Optional[str] = Query(default=None, alias="status"),
        search: Optional[str] = Query(default=None),
        limit: int = Query(default=30, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        x_session_id: Optional[str] = Header(default=None),
    ) -> JobListResponse:
        eff_session = session_id if session_id is not None else x_session_id
        total, rows = db.list_jobs(
            session_id=eff_session,
            status=job_status,
            search=search,
            limit=limit,
            offset=offset,
        )
        items: List[JobListItem] = []
        for r in rows:
            in_name = Path(r["input_path"]).name
            pp = r.get("preprocessing") or {}
            rgba_url = (pp.get("urls") or {}).get("rgba_png") if isinstance(pp, dict) else None
            items.append(
                JobListItem(
                    job_id=r["job_id"],
                    session_id=r["session_id"],
                    status=r["status"],
                    stage=r["stage"],
                    stage_label=r["stage_label"],
                    progress_pct=r["progress_pct"],
                    input_filename=r["input_filename"],
                    input_url=f"/api/files/{r['job_id']}/{in_name}",
                    rgba_url=rgba_url,
                    selected_pipelines=r["selected_pipelines"],
                    created_at=r["created_at"],
                    finished_at=r["finished_at"],
                    error_message=r["error_message"],
                )
            )
        return JobListResponse(total=total, items=items)

    @app.get("/api/jobs/{job_id}", response_model=JobDetailResponse, tags=["Jobs"])
    def get_job(job_id: str) -> JobDetailResponse:
        r = db.get_job(job_id)
        if not r:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"İş kaydı bulunamadı: {job_id}")
        in_name = Path(r["input_path"]).name
        return JobDetailResponse(
            job_id=r["job_id"],
            session_id=r["session_id"],
            status=r["status"],
            stage=r["stage"],
            stage_label=r["stage_label"],
            progress_pct=r["progress_pct"],
            input_filename=r["input_filename"],
            input_url=f"/api/files/{r['job_id']}/{in_name}",
            selected_pipelines=r["selected_pipelines"],
            options=r["options"],
            preprocessing=r["preprocessing"],
            pipelines=r["pipelines"],
            comparison=r["comparison"],
            error_message=r["error_message"],
            created_at=r["created_at"],
            started_at=r["started_at"],
            finished_at=r["finished_at"],
        )

    @app.delete("/api/jobs/{job_id}", tags=["Jobs"])
    def delete_job(job_id: str) -> Dict[str, Any]:
        deleted = db.delete_job(job_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"İş kaydı bulunamadı: {job_id}")
        job_dir = cfg.storage_dir / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
        return {"deleted": True, "job_id": job_id}

    @app.get("/api/files/{job_id}/{rel_path:path}", tags=["Files"])
    def get_artifact_file(job_id: str, rel_path: str) -> FileResponse:
        job_root = (cfg.storage_dir / job_id).resolve()
        target = (job_root / rel_path).resolve()
        # Strict path traversal guard
        if not target.is_relative_to(job_root):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Geçersiz dosya yolu.")
        if not target.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="İstenen çıktı dosyası bulunamadı.")

        ext = target.suffix.lower()
        media_type = CUSTOM_MIME_TYPES.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        return FileResponse(path=str(target), media_type=media_type, filename=target.name)

    @app.get("/api/benchmark", tags=["Benchmark"])
    def get_benchmark_results() -> Dict[str, Any]:
        """Serve the archived Stage 3 12-object GSO academic benchmark JSON for Web & Mobile dashboards."""
        if not cfg.benchmark_json_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Benchmark sonuç dosyası bulunamadı: {cfg.benchmark_json_path}",
            )
        return json.loads(cfg.benchmark_json_path.read_text(encoding="utf-8"))

    return app


app = create_app()
