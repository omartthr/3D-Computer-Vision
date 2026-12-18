"""Pydantic v2 API response schemas shared by Web (Vue 3) and Mobile (Flutter) clients."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PipelineCapability(BaseModel):
    name: str
    display_name: str
    paradigm: str
    output_formats: List[str]
    available: bool
    execution_target: str  # "local_cpu" | "local_gpu" | "remote_colab_gpu" | "unavailable"
    note: str


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    device: str
    gpu_name: Optional[str] = None
    ram_total_gb: float
    remote_gpu_connected: bool = False
    queue_size: int = 0
    active_job_id: Optional[str] = None
    pipelines: List[PipelineCapability]


class JobCreateResponse(BaseModel):
    job_id: str
    session_id: str
    status: str
    stage: str
    stage_label: str
    progress_pct: int
    selected_pipelines: List[str]
    created_at: str
    poll_url: str


class JobListItem(BaseModel):
    job_id: str
    session_id: str
    status: str
    stage: str
    stage_label: str
    progress_pct: int
    input_filename: str
    input_url: Optional[str] = None
    rgba_url: Optional[str] = None
    selected_pipelines: List[str]
    created_at: str
    finished_at: Optional[str] = None
    error_message: Optional[str] = None


class JobDetailResponse(BaseModel):
    job_id: str
    session_id: str
    status: str
    stage: str
    stage_label: str
    progress_pct: int
    input_filename: str
    input_url: Optional[str] = None
    selected_pipelines: List[str]
    options: Dict[str, Any] = Field(default_factory=dict)
    preprocessing: Optional[Dict[str, Any]] = None
    pipelines: List[Dict[str, Any]] = Field(default_factory=list)
    comparison: Dict[str, str] = Field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class JobListResponse(BaseModel):
    total: int
    items: List[JobListItem]
