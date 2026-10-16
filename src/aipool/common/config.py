from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class BatchCfg(BaseModel):
    max_size: int = 8
    max_wait_ms: int = 100


class LoraCfg(BaseModel):
    base_path: str
    max_rank: int = 16


class VllmCfg(BaseModel):
    gpu_memory_utilization: float | None = None
    max_model_len: int = 4096
    max_num_seqs: int = 64
    max_concurrency: int = 32
    dtype: str = "auto"
    quantization: str | None = None
    enforce_eager: bool = False
    lora: LoraCfg | None = None
    extra_args: list[str] = Field(default_factory=list)


class InstanceCfg(BaseModel):
    profile: str
    vllm_gpu_memory_utilization: float = 0.90
    torch_cap_gb: float | None = None


class ModelCfg(BaseModel):
    name: str = ""
    instance: str
    engine: Literal["vllm", "torch"]
    path: str
    idle_timeout_s: int = 300
    max_wait_s: int = 60
    est_vram_gb: float = 1.0
    batch: BatchCfg = Field(default_factory=BatchCfg)
    vllm: VllmCfg = Field(default_factory=VllmCfg)
    options: dict[str, Any] = Field(default_factory=dict)

    @property
    def queue(self) -> str:
        return f"queue_{self.name}"


class GatewayCfg(BaseModel):
    max_queue_len: int = 1000
    max_upload_mb: int = 20


class Config(BaseModel):
    models_root: str
    gateway: GatewayCfg = Field(default_factory=GatewayCfg)
    instances: dict[str, InstanceCfg]
    models: dict[str, ModelCfg]

    def models_for(self, instance: str, engine: str) -> dict[str, ModelCfg]:
        return {n: m for n, m in self.models.items() if m.instance == instance and m.engine == engine}


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> Config:
    path = path or os.environ.get("AIPOOL_CONFIG", "config/models_config.yaml")
    with open(path) as f:
        raw_text = f.read()
    root = yaml.safe_load(raw_text)["models_root"]
    data = yaml.safe_load(re.sub(r"\$\{models_root\}", root, raw_text))
    cfg = Config(**data)
    for name, m in cfg.models.items():
        m.name = name
        if m.instance not in cfg.instances:
            raise ValueError(f"model '{name}': istanza sconosciuta '{m.instance}'")
    return cfg
