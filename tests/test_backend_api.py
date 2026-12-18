"""End-to-end integration tests for the Stage 4 FastAPI Backend & Async GPU Job Queue."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings


def _make_test_client(tmp_path: Path) -> TestClient:
    settings = BackendSettings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "jobs.db",
        benchmark_json_path=Path("docs/benchmark_stage3/benchmark_results.json"),
        model_cache_dir=Path(".model_cache"),
    )
    app = create_app(settings)
    return TestClient(app)


def test_health_and_root_endpoints(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["health"] == "/api/health"

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        data = r_health.json()
        assert data["status"] == "ok"
        assert len(data["pipelines"]) == 4
        names = [p["name"] for p in data["pipelines"]]
        assert names == ["depth_pointcloud", "triposr", "zero123", "hunyuan3d"]
        assert data["pipelines"][0]["available"] is True


def test_benchmark_endpoint_serves_stage3_gso_results(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        r = client.get("/api/benchmark")
        assert r.status_code == 200
        data = r.json()
        assert data["num_objects"] == 12
        assert set(data["pipelines"]) == {"depth_pointcloud", "triposr", "zero123_instantmesh"}
        assert "summary_by_model" in data
        assert len(data["per_object"]) == 36


def test_upload_validation_and_security_guards(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        # 1) Invalid file extension
        r1 = client.post(
            "/api/jobs",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"pipelines": "depth_pointcloud"},
        )
        assert r1.status_code == 400

        # 2) Corrupt image bytes with valid extension
        r2 = client.post(
            "/api/jobs",
            files={"file": ("broken.png", b"not-a-real-png", "image/png")},
            data={"pipelines": "depth_pointcloud"},
        )
        assert r2.status_code == 400

        # 3) Invalid pipeline name
        r3 = client.post(
            "/api/jobs",
            files={"file": ("sample.jpg", Path("data/samples/sample_sneaker.jpg").read_bytes(), "image/jpeg")},
            data={"pipelines": "nonexistent_model"},
        )
        assert r3.status_code == 400

        # 4) Nonexistent job
        assert client.get("/api/jobs/doesnotexist").status_code == 404

        # 5) Path traversal guard
        r_trav = client.get("/api/files/abc123/../../README.md")
        assert r_trav.status_code in {403, 404}


def test_end_to_end_async_depth_job_and_file_download(tmp_path: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    sample_img = Path("data/samples/sample_sneaker.jpg")
    assert sample_img.is_file()

    with _make_test_client(tmp_path) as client:
        # Submit job asynchronously -> must immediately return 202 Accepted
        t0 = time.perf_counter()
        r_post = client.post(
            "/api/jobs",
            files={"file": ("sample_sneaker.jpg", sample_img.read_bytes(), "image/jpeg")},
            data={"pipelines": "depth_pointcloud", "session_id": "mobile_session_01"},
        )
        post_elapsed = time.perf_counter() - t0
        assert r_post.status_code == 202, r_post.text
        assert post_elapsed < 3.0, f"POST /api/jobs blocked too long: {post_elapsed:.2f}s"

        created = r_post.json()
        job_id = created["job_id"]
        assert created["session_id"] == "mobile_session_01"

        # Poll until background worker completes
        detail = None
        deadline = time.perf_counter() + 90.0
        while time.perf_counter() < deadline:
            r_get = client.get(f"/api/jobs/{job_id}")
            assert r_get.status_code == 200
            detail = r_get.json()
            if detail["status"] in {"completed", "failed"}:
                break
            time.sleep(0.5)

        assert detail is not None and detail["status"] == "completed", f"Job did not complete: {detail}"
        assert detail["progress_pct"] == 100
        assert detail["preprocessing"]["urls"]["rgba_png"].startswith(f"/api/files/{job_id}/")
        assert len(detail["pipelines"]) == 1
        p0 = detail["pipelines"][0]
        assert p0["status"] == "success"
        assert p0["geometry_stats"]["num_points"] > 50_000

        # Download generated PLY file and verify valid binary PLY header
        ply_url = p0["output_urls"]["pointcloud_ply"]
        r_ply = client.get(ply_url)
        assert r_ply.status_code == 200
        assert r_ply.content.startswith(b"ply\n")
        assert len(r_ply.content) > 100_000

        # Verify session history listing
        r_list = client.get("/api/jobs", params={"session_id": "mobile_session_01"})
        assert r_list.status_code == 200
        listed = r_list.json()
        assert listed["total"] == 1
        assert listed["items"][0]["job_id"] == job_id

        # Delete job and confirm cleanup
        r_del = client.delete(f"/api/jobs/{job_id}")
        assert r_del.status_code == 200
        assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_stage4_colab_server_notebook_valid_json() -> None:
    nb_path = Path("notebooks/stage4_colab_gpu_server.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4
