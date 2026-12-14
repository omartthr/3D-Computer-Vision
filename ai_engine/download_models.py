"""Helper to download required local CPU models into workspace .model_cache."""

from __future__ import annotations

import os
from pathlib import Path


def setup_local_cache_env(cache_root: str | Path = ".model_cache") -> Path:
    root = Path(cache_root).resolve()
    u2net_dir = root / "u2net"
    hf_dir = root / "huggingface"
    u2net_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)
    os.environ["U2NET_HOME"] = str(u2net_dir)
    os.environ["HF_HOME"] = str(hf_dir)
    return root


def main() -> None:
    root = setup_local_cache_env()
    print(f"Cache root: {root}")

    print("1/2 Downloading rembg u2net model...")
    from rembg import new_session

    new_session("u2net")
    print("    rembg u2net ready.")

    print("2/2 Downloading Depth-Anything-V2-Small-hf...")
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    AutoImageProcessor.from_pretrained(model_id)
    AutoModelForDepthEstimation.from_pretrained(model_id)
    print("    Depth-Anything-V2-Small-hf ready.")


if __name__ == "__main__":
    main()
