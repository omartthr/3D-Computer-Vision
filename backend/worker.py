"""Single-worker FIFO GPU/CPU job queue preventing concurrent CUDA OOM crashes."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import torch

from ai_engine.compare import generate_comparison_artifacts
from ai_engine.download_models import setup_local_cache_env
from ai_engine.metrics import get_environment_info
from ai_engine.pipelines import DepthPointCloudPipeline, Hunyuan3DPipeline, TripoSRPipeline, Zero123Pipeline
from ai_engine.preprocessing import ImagePreprocessor
from ai_engine.schemas import PreprocessConfig
from backend.config import BackendSettings
from backend.database import JobDatabase, utc_now_iso


STAGE_LABELS = {
    "depth_pointcloud": "Derinlik Tabanlı 3B Nokta Bulutu üretiliyor...",
    "triposr": "TripoSR ile kapalı 3B Mesh üretiliyor...",
    "zero123": "Zero123++ / InstantMesh ile çoklu-açı 3B Mesh üretiliyor...",
    "hunyuan3d": "Hunyuan3D-2 (DiT + PBR) ile yüksek detaylı 3B Mesh üretiliyor...",
}


def _to_file_url(job_id: str, job_dir: Path, path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str).resolve()
    root = job_dir.resolve()
    try:
        rel = p.relative_to(root).as_posix()
        return f"/api/files/{job_id}/{rel}"
    except ValueError:
        return None


class JobQueueWorker:
    """Processes 3D reconstruction jobs strictly sequentially to protect GPU VRAM."""

    def __init__(self, settings: BackendSettings, db: JobDatabase) -> None:
        self.settings = settings
        self.db = db
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.active_job_id: Optional[str] = None

        # Warm local instances for fast repeated CPU/GPU serving
        self._preprocessors: Dict[str, ImagePreprocessor] = {}
        self._depth_pipe: Optional[DepthPointCloudPipeline] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self.settings.model_cache_dir.exists():
            setup_local_cache_env(self.settings.model_cache_dir)

        stale_queued = self.db.recover_stale_jobs()
        for jid in stale_queued:
            self._queue.put(jid)

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="gpu-job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def enqueue(self, job_id: str) -> None:
        self._queue.put(job_id)

    def queue_size(self) -> int:
        return self._queue.qsize()

    def _get_preprocessor(self, rembg_model: str) -> ImagePreprocessor:
        if rembg_model not in self._preprocessors:
            self._preprocessors[rembg_model] = ImagePreprocessor(
                config=PreprocessConfig(rembg_model=rembg_model, target_size=512)
            )
        return self._preprocessors[rembg_model]

    def _get_depth_pipeline(self, fov_deg: float, depth_on_masked: bool) -> DepthPointCloudPipeline:
        if self._depth_pipe is None:
            self._depth_pipe = DepthPointCloudPipeline(
                fov_deg=fov_deg,
                use_context_rgb=not depth_on_masked,
            )
        else:
            self._depth_pipe.fov_deg = fov_deg
            self._depth_pipe.use_context_rgb = not depth_on_masked
        return self._depth_pipe

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                break
            self.active_job_id = job_id
            try:
                self._process_job(job_id)
            except Exception as exc:
                self.db.update_job(
                    job_id,
                    status="failed",
                    stage="failed",
                    stage_label="İşlem sırasında beklenmeyen hata oluştu",
                    error_message=f"{type(exc).__name__}: {exc}",
                    finished_at=utc_now_iso(),
                )
            finally:
                self.active_job_id = None
                self._queue.task_done()

    def _should_delegate_remote(self, selected_pipelines: List[str]) -> bool:
        """Delegate to remote Colab GPU server when local machine has no CUDA and GPU models are requested."""
        if not self.settings.remote_gpu_url:
            return False
        if torch.cuda.is_available():
            return False
        return any(p in {"triposr", "zero123", "hunyuan3d"} for p in selected_pipelines)

    def _delegate_job_to_remote_gpu(self, job: Dict[str, Any], job_dir: Path) -> None:
        """Forward job to remote Colab FastAPI GPU server, poll status, and mirror files locally."""
        job_id = job["job_id"]
        remote_base = self.settings.remote_gpu_url.rstrip("/")  # type: ignore[union-attr]
        options = job["options"]

        self.db.update_job(
            job_id,
            status="processing",
            stage="remote_delegation",
            stage_label="Colab GPU sunucusuna aktarılıyor...",
            progress_pct=10,
            started_at=utc_now_iso(),
        )

        input_path = Path(job["input_path"])
        with httpx.Client(timeout=120.0, headers={"ngrok-skip-browser-warning": "true"}) as client:
            with open(input_path, "rb") as f:
                files = {"file": (job["input_filename"], f, "application/octet-stream")}
                data = {
                    "pipelines": ",".join(job["selected_pipelines"]),
                    "session_id": job["session_id"],
                    "rembg_model": options.get("rembg_model", "u2net"),
                    "fov_deg": str(options.get("fov_deg", 50.0)),
                    "depth_on_masked": str(bool(options.get("depth_on_masked", False))).lower(),
                    "diffusion_steps": str(options.get("diffusion_steps", 75)),
                    "export_texmap": str(bool(options.get("export_texmap", True))).lower(),
                    "triposr_mc_res": str(options.get("triposr_mc_res", 320)),
                    "hunyuan3d_variant": str(options.get("hunyuan3d_variant", "v2")),
                    "hunyuan3d_steps": str(options.get("hunyuan3d_steps", 30)),
                    "hunyuan3d_texture": str(bool(options.get("hunyuan3d_texture", True))).lower(),
                }
                resp = client.post(f"{remote_base}/api/jobs", files=files, data=data)
                resp.raise_for_status()
                remote_job_id = resp.json()["job_id"]

            # Poll remote GPU server until completed or failed
            while True:
                time.sleep(2.0)
                st_resp = client.get(f"{remote_base}/api/jobs/{remote_job_id}")
                st_resp.raise_for_status()
                remote_detail = st_resp.json()

                self.db.update_job(
                    job_id,
                    stage=remote_detail.get("stage", "processing"),
                    stage_label=f"[Colab GPU] {remote_detail.get('stage_label', 'İşleniyor...')}",
                    progress_pct=min(95, int(remote_detail.get("progress_pct", 50))),
                )

                if remote_detail["status"] in {"completed", "failed"}:
                    break

            if remote_detail["status"] == "failed":
                self.db.update_job(
                    job_id,
                    status="failed",
                    stage="failed",
                    stage_label="Colab GPU işleminde hata oluştu",
                    error_message=remote_detail.get("error_message") or "Uzak GPU hatası",
                    finished_at=utc_now_iso(),
                )
                return

            # Mirror remote output files into local job_dir so local /api/files/{job_id}/... stays valid offline
            def _mirror_url(remote_rel_url: Optional[str]) -> Optional[str]:
                if not remote_rel_url:
                    return None
                prefix = f"/api/files/{remote_job_id}/"
                if not remote_rel_url.startswith(prefix):
                    return remote_rel_url
                rel_path = remote_rel_url[len(prefix) :]
                dst = job_dir / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dl = client.get(f"{remote_base}{remote_rel_url}")
                if dl.status_code == 200:
                    dst.write_bytes(dl.content)
                    return f"/api/files/{job_id}/{rel_path}"
                return f"{remote_base}{remote_rel_url}"

            pp = remote_detail.get("preprocessing")
            if isinstance(pp, dict) and isinstance(pp.get("urls"), dict):
                pp["urls"] = {k: _mirror_url(v) for k, v in pp["urls"].items()}

            mirrored_pipes = []
            for p_res in remote_detail.get("pipelines", []):
                if isinstance(p_res.get("output_urls"), dict):
                    p_res["output_urls"] = {k: _mirror_url(v) for k, v in p_res["output_urls"].items()}
                mirrored_pipes.append(p_res)

            mirrored_comp = {k: _mirror_url(v) for k, v in (remote_detail.get("comparison") or {}).items()}

        self.db.update_job(
            job_id,
            status="completed",
            stage="completed",
            stage_label="Tamamlandı (Colab GPU)",
            progress_pct=100,
            preprocessing=pp,
            pipelines=mirrored_pipes,
            comparison={k: v for k, v in mirrored_comp.items() if v},
            finished_at=utc_now_iso(),
        )

    def _process_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if not job:
            return

        job_dir = self.settings.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        selected_pipelines: List[str] = job["selected_pipelines"]
        options: Dict[str, Any] = job["options"]

        if self._should_delegate_remote(selected_pipelines):
            self._delegate_job_to_remote_gpu(job, job_dir)
            return

        # 1) Preprocessing
        self.db.update_job(
            job_id,
            status="processing",
            stage="preprocessing",
            stage_label="Arka plan temizleniyor (rembg)...",
            progress_pct=15,
            started_at=utc_now_iso(),
        )

        rembg_model = options.get("rembg_model", "u2net")
        preprocessor = self._get_preprocessor(rembg_model)
        pp_res = preprocessor.process(job["input_path"], job_dir)
        pp_dict = pp_res.to_dict()
        pp_dict["urls"] = {
            "rgba_png": _to_file_url(job_id, job_dir, pp_res.rgba_path),
            "rgb_on_bg_png": _to_file_url(job_id, job_dir, pp_res.rgb_on_bg_path),
            "context_rgb_png": _to_file_url(job_id, job_dir, pp_res.context_rgb_path),
            "mask_png": _to_file_url(job_id, job_dir, pp_res.mask_path),
        }
        self.db.update_job(job_id, preprocessing=pp_dict, progress_pct=28)

        # 2) Sequential pipeline execution (1 model in VRAM at a time)
        results_list: List[Dict[str, Any]] = []
        n_pipes = max(1, len(selected_pipelines))
        fov_deg = float(options.get("fov_deg", 50.0))
        depth_on_masked = bool(options.get("depth_on_masked", False))

        for idx, pname in enumerate(selected_pipelines):
            pct_start = 30 + int((idx / n_pipes) * 60)
            self.db.update_job(
                job_id,
                stage=f"running_{pname}",
                stage_label=STAGE_LABELS.get(pname, f"{pname} çalıştırılıyor..."),
                progress_pct=pct_start,
            )

            unload_after = True
            if pname == "depth_pointcloud":
                pipe = self._get_depth_pipeline(fov_deg=fov_deg, depth_on_masked=depth_on_masked)
                # Keep lightweight depth model warm when running alone on CPU; unload before heavy GPU models
                unload_after = any(p in {"triposr", "zero123", "hunyuan3d"} for p in selected_pipelines)
            elif pname == "triposr":
                pipe = TripoSRPipeline(
                    tsr_repo_dir=self.settings.tsr_repo_dir,
                    mc_resolution=int(options.get("triposr_mc_res", 320)),
                )
            elif pname == "zero123":
                pipe = Zero123Pipeline(
                    instantmesh_dir=self.settings.instantmesh_repo_dir,
                    config_name=options.get("instantmesh_config", "instant-mesh-large.yaml"),
                    diffusion_steps=int(options.get("diffusion_steps", 75)),
                    export_texmap=bool(options.get("export_texmap", True)),
                )
            elif pname == "hunyuan3d":
                pipe = Hunyuan3DPipeline(
                    hunyuan3d_dir=self.settings.hunyuan3d_repo_dir,
                    variant=str(options.get("hunyuan3d_variant", "v2")),
                    num_inference_steps=int(options.get("hunyuan3d_steps", 30)),
                    enable_texture=bool(options.get("hunyuan3d_texture", True)),
                )
            else:
                continue

            res = pipe.run(pp_res, job_dir)
            if unload_after:
                pipe.unload()
                if pname == "depth_pointcloud":
                    self._depth_pipe = None

            res_dict = res.to_dict()
            res_dict["output_urls"] = {
                k: _to_file_url(job_id, job_dir, v)
                for k, v in (res.output_files or {}).items()
                if _to_file_url(job_id, job_dir, v) is not None
            }
            results_list.append(res_dict)
            self.db.update_job(job_id, pipelines=results_list)

        # 3) Save standard experiment_metrics.json & generate comparison grid when >= 2 pipelines or on request
        env_info = get_environment_info()
        report = {
            "timestamp_utc": utc_now_iso(),
            "environment": env_info,
            "preprocessing": pp_res.to_dict(),
            "pipelines": results_list,
        }
        (job_dir / "experiment_metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        comparison_urls: Dict[str, str] = {}
        if len(results_list) >= 1 and any(r.get("status") == "success" for r in results_list):
            self.db.update_job(
                job_id,
                stage="comparing",
                stage_label="Sonuçlar ve karşılaştırma tablosu hazırlanıyor...",
                progress_pct=94,
            )
            try:
                comp = generate_comparison_artifacts(job_dir, report=report)
                for k, v in comp.items():
                    u = _to_file_url(job_id, job_dir, v)
                    if u:
                        comparison_urls[k] = u
            except Exception:
                pass

        any_success = any(r.get("status") == "success" for r in results_list)
        final_status = "completed" if any_success else "failed"
        final_label = "Tamamlandı" if any_success else "Seçilen modeller çalıştırılamadı"
        final_err = None if any_success else "; ".join(
            f"{r['pipeline_name']}: {r.get('error_message')}" for r in results_list if r.get("error_message")
        )

        self.db.update_job(
            job_id,
            status=final_status,
            stage=final_status,
            stage_label=final_label,
            progress_pct=100 if any_success else 100,
            pipelines=results_list,
            comparison=comparison_urls,
            error_message=final_err,
            finished_at=utc_now_iso(),
        )
