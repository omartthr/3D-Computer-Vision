"""Timing, memory (RAM/VRAM), and 3D geometry metric utilities."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional

import psutil


class ResourceMonitor:
    """Measures elapsed wall time, peak process RSS RAM, and peak CUDA VRAM."""

    def __init__(self, poll_interval_sec: float = 0.05) -> None:
        self._poll_interval = poll_interval_sec
        self._process = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.start_time: float = 0.0
        self.elapsed_sec: float = 0.0
        self.start_ram_mb: float = 0.0
        self.peak_ram_mb: float = 0.0
        self.ram_delta_mb: float = 0.0
        self.peak_vram_mb: Optional[float] = None

    def _current_ram_mb(self) -> float:
        return self._process.memory_info().rss / (1024 * 1024)

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            rss = self._current_ram_mb()
            if rss > self.peak_ram_mb:
                self.peak_ram_mb = rss
            time.sleep(self._poll_interval)

    def start(self) -> None:
        self.start_ram_mb = self._current_ram_mb()
        self.peak_ram_mb = self.start_ram_mb
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        self.start_time = time.perf_counter()

    def stop(self) -> None:
        self.elapsed_sec = time.perf_counter() - self.start_time
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        end_ram = self._current_ram_mb()
        if end_ram > self.peak_ram_mb:
            self.peak_ram_mb = end_ram
        self.ram_delta_mb = max(0.0, self.peak_ram_mb - self.start_ram_mb)

        try:
            import torch

            if torch.cuda.is_available():
                self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        except Exception:
            self.peak_vram_mb = None


@contextmanager
def track_resources(poll_interval_sec: float = 0.05) -> Iterator[ResourceMonitor]:
    """Context manager yielding a ResourceMonitor with timing & memory stats."""
    monitor = ResourceMonitor(poll_interval_sec=poll_interval_sec)
    monitor.start()
    try:
        yield monitor
    finally:
        monitor.stop()


def file_size_mb(path: str | Path) -> float:
    """Return file size in megabytes (MB)."""
    p = Path(path)
    if not p.exists():
        return 0.0
    return round(p.stat().st_size / (1024 * 1024), 4)


def get_environment_info() -> Dict[str, object]:
    """Collect hardware and key package version metadata for reproducibility."""
    import platform

    vm = psutil.virtual_memory()
    info: Dict[str, object] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "cuda_available": False,
        "gpu_name": None,
        "packages": {},
    }

    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    for pkg in ["torch", "torchvision", "transformers", "rembg", "onnxruntime", "open3d", "trimesh", "numpy", "cv2", "PIL"]:
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            info["packages"][pkg] = None

    return info
