"""Multi-View Visual Similarity Metrics: PSNR, SSIM, LPIPS, and CLIP Cosine Similarity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import trimesh
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ai_engine.benchmark.renderer import render_canonical_views


@dataclass
class VisualMetrics:
    """Mean multi-view visual quality metrics across canonical viewpoints."""

    psnr: float
    ssim: float
    lpips: Optional[float] = None
    clip_similarity: Optional[float] = None
    num_views: int = 8

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VisualEvaluator:
    """Computes PSNR, SSIM, and optional LPIPS / CLIP similarity over rendered views."""

    def __init__(
        self,
        azimuths: List[float] = [0, 45, 90, 135, 180, 225, 270, 315],
        elevation_deg: float = 15.0,
        image_size: int = 256,
        enable_lpips: bool = True,
        enable_clip: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.azimuths = list(azimuths)
        self.elevation_deg = elevation_deg
        self.image_size = image_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._lpips_fn = None
        self._clip_model = None
        self._clip_processor = None

        if enable_lpips:
            try:
                import lpips

                self._lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
            except Exception:
                self._lpips_fn = None

        if enable_clip:
            try:
                from transformers import CLIPModel, CLIPProcessor

                clip_id = "openai/clip-vit-base-patch32"
                self._clip_processor = CLIPProcessor.from_pretrained(clip_id)
                self._clip_model = CLIPModel.from_pretrained(clip_id).to(self.device).eval()
            except Exception:
                self._clip_model = None
                self._clip_processor = None

    def _compute_lpips(self, img_a: np.ndarray, img_b: np.ndarray) -> Optional[float]:
        if self._lpips_fn is None:
            return None
        ta = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 127.5 - 1.0
        tb = torch.from_numpy(img_b).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 127.5 - 1.0
        with torch.no_grad():
            val = self._lpips_fn(ta, tb).item()
        return float(val)

    def _compute_clip_batch(self, imgs_a: List[np.ndarray], imgs_b: List[np.ndarray]) -> Optional[float]:
        if self._clip_model is None or self._clip_processor is None:
            return None
        pil_a = [Image.fromarray(x) for x in imgs_a]
        pil_b = [Image.fromarray(x) for x in imgs_b]
        with torch.no_grad():
            inp_a = self._clip_processor(images=pil_a, return_tensors="pt").to(self.device)
            inp_b = self._clip_processor(images=pil_b, return_tensors="pt").to(self.device)
            fa = self._clip_model.get_image_features(**inp_a)
            fb = self._clip_model.get_image_features(**inp_b)
            # Handle transformers versions returning BaseModelOutputWithPooling vs Tensor
            if not isinstance(fa, torch.Tensor):
                fa = fa.pooler_output
            if not isinstance(fb, torch.Tensor):
                fb = fb.pooler_output
            fa = torch.nn.functional.normalize(fa, dim=-1)
            fb = torch.nn.functional.normalize(fb, dim=-1)
            sims = (fa * fb).sum(dim=-1)
            return float(sims.mean().item())

    def evaluate_assets(
        self,
        pred_aligned: trimesh.Trimesh | trimesh.points.PointCloud,
        gt_norm: trimesh.Trimesh,
        gt_views_cache: Optional[List[np.ndarray]] = None,
    ) -> Tuple[VisualMetrics, List[np.ndarray], List[np.ndarray]]:
        """Render aligned predicted and GT assets from canonical views and compute mean visual metrics."""
        gt_views = (
            gt_views_cache
            if gt_views_cache is not None
            else render_canonical_views(
                gt_norm,
                azimuths=self.azimuths,
                elevation_deg=self.elevation_deg,
                image_size=self.image_size,
            )
        )
        pred_views = render_canonical_views(
            pred_aligned,
            azimuths=self.azimuths,
            elevation_deg=self.elevation_deg,
            image_size=self.image_size,
        )

        psnrs: List[float] = []
        ssims: List[float] = []
        lpips_vals: List[float] = []

        for g_img, p_img in zip(gt_views, pred_views):
            # Avoid infinite PSNR on exact synthetic matches by clamping MSE cleanly
            if np.array_equal(g_img, p_img):
                psnrs.append(50.0)
            else:
                psnrs.append(float(peak_signal_noise_ratio(g_img, p_img, data_range=255)))
            ssims.append(float(structural_similarity(g_img, p_img, channel_axis=2, data_range=255)))
            lp = self._compute_lpips(g_img, p_img)
            if lp is not None:
                lpips_vals.append(lp)

        clip_sim = self._compute_clip_batch(gt_views, pred_views)

        metrics = VisualMetrics(
            psnr=round(float(np.mean(psnrs)), 3),
            ssim=round(float(np.mean(ssims)), 4),
            lpips=round(float(np.mean(lpips_vals)), 4) if lpips_vals else None,
            clip_similarity=round(clip_sim, 4) if clip_sim is not None else None,
            num_views=len(self.azimuths),
        )
        return metrics, pred_views, gt_views

    def unload(self) -> None:
        self._lpips_fn = None
        self._clip_model = None
        self._clip_processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
