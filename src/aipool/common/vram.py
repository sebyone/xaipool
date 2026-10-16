"""Utility VRAM.

Parte NVML (nessuna dipendenza da torch, usabile dal manager vLLM) e parte torch
(import lazy) con la routine di rilascio memoria robusta contro la frammentazione.
"""
from __future__ import annotations

import gc
import logging
import os
import time

log = logging.getLogger(__name__)

GB = 1024**3
_nvml_warned = False


class VramLeak(RuntimeError):
    """Dopo un unload la memoria allocata non e' tornata al valore atteso."""


# ----------------------------- NVML ---------------------------------------
def _nvml_handle():
    """Handle NVML dell'istanza assegnata al processo (CUDA_VISIBLE_DEVICES=MIG-<uuid>)."""
    import os

    import pynvml

    pynvml.nvmlInit()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    if vis.startswith(("MIG-", "GPU-")):
        try:
            return pynvml, pynvml.nvmlDeviceGetHandleByUUID(vis.encode())
        except Exception:  # noqa: BLE001  (alcune versioni di nvidia-ml-py vogliono str)
            return pynvml, pynvml.nvmlDeviceGetHandleByUUID(vis)
    return pynvml, pynvml.nvmlDeviceGetHandleByIndex(int(vis or 0))


def nvml_mem_gb() -> tuple[float, float] | None:
    """(free_gb, total_gb) dell'istanza visibile, oppure None se NVML non e' disponibile."""
    try:
        pynvml, h = _nvml_handle()
        info = pynvml.nvmlDeviceGetMemoryInfo(h)
        return info.free / GB, info.total / GB
    except Exception as e:  # noqa: BLE001
        global _nvml_warned
        if not _nvml_warned:  # una volta sola: il chiamante interroga NVML di continuo
            log.warning("NVML non disponibile (CUDA_VISIBLE_DEVICES=%s): %s",
                        os.environ.get("CUDA_VISIBLE_DEVICES", ""), e)
            _nvml_warned = True
        return None


def wait_until_free_gb(needed_gb: float, timeout_s: float = 60.0) -> bool:
    """Attende che l'istanza abbia almeno needed_gb liberi (dopo lo stop di vLLM)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        mem = nvml_mem_gb()
        if mem is None:
            time.sleep(5)  # fallback cieco
            return True
        if mem[0] >= needed_gb:
            return True
        time.sleep(1)
    log.error("VRAM non liberata entro %.0fs (servono %.1f GB)", timeout_s, needed_gb)
    return False


# ----------------------------- torch --------------------------------------
def free_cuda_memory() -> dict:
    """Rilascia il caching allocator in modo robusto.

    Ordine importante: prima i riferimenti Python (gc), poi si attende la GPU
    (synchronize), poi si restituisce la cache al driver (empty_cache), poi si
    chiudono gli handle IPC. Un secondo giro gc+empty_cache cattura i blocchi
    liberati dai finalizer del primo.
    """
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return cuda_stats()


def cuda_stats() -> dict:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_gb": torch.cuda.memory_allocated() / GB,
        "reserved_gb": torch.cuda.memory_reserved() / GB,
        "free_gb": free / GB,
        "total_gb": total / GB,
    }
