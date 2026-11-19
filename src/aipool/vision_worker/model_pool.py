"""Pool di modelli torch con residenza VRAM controllata.

Regole:
  - acquire(name): se il modello non e' residente fa eviction LRU degli altri finche' lo stima (est_vram_gb)
    entra nel budget, poi lo carica;
  - unload_idle(): scarica i modelli inutilizzati da piu' di idle_timeout_s (solo se impostato: di default
    un modello resta in VRAM finche' lo spazio non serve a un altro);
  - ogni unload passa da free_cuda_memory() e verifica che la memoria allocata sia tornata al valore atteso,
    altrimenti solleva VramLeak (il worker si riavvia: e' l'unico rimedio sicuro a una perdita).
"""
import logging
import time
from collections import OrderedDict

import torch

from aipool.common.config import ModelCfg
from aipool.common.vram import GB, VramLeak, cuda_stats, free_cuda_memory
from aipool.vision_worker.models import build_model
from aipool.vision_worker.models.base import VisionModel

log = logging.getLogger(__name__)

LEAK_TOLERANCE = 256 * 1024**2  # overhead legittimo (cuDNN/cuBLAS workspace, ...)
HEADROOM = 0.25 * GB            # margine per attivazioni oltre la stima


class ModelPool:
    def __init__(self, cfgs: dict[str, ModelCfg], cap_gb: float | None):
        self.cfgs = cfgs
        self.device = torch.device("cuda", 0)
        self.cap = cap_gb * GB if cap_gb else None
        if self.cap:  # tetto rigido dell'allocator: un overshoot da' OOM nel nostro processo, non nel vicino
            total = torch.cuda.mem_get_info()[1]
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.cap / total))
        self.loaded: OrderedDict[str, VisionModel] = OrderedDict()  # ordine = LRU (il primo e' il meno recente)
        self.last_used: dict[str, float] = {}

    # ------------------------------------------------------------------ budget
    def _free_budget(self) -> float:
        free_dev = torch.cuda.mem_get_info()[0]
        if self.cap is None:
            return free_dev
        return min(free_dev, self.cap - torch.cuda.memory_reserved())

    def _expected_allocated(self) -> int:
        return sum(m.mem_bytes for m in self.loaded.values())

    # ------------------------------------------------------------------- API
    def acquire(self, name: str) -> VisionModel:
        if name in self.loaded:
            self.loaded.move_to_end(name)
            self.last_used[name] = time.monotonic()
            return self.loaded[name]
        need = self.cfgs[name].est_vram_gb * GB + HEADROOM
        free_cuda_memory()
        while self._free_budget() < need and self.loaded:
            victim = next(iter(self.loaded))  # LRU
            log.info("VRAM scarsa (free=%.2f GB, serve=%.2f GB): eviction di %s",
                     self._free_budget() / GB, need / GB, victim)
            self.unload(victim)
        return self._load(name)

    def _load(self, name: str) -> VisionModel:
        model = build_model(self.cfgs[name])
        before = torch.cuda.memory_allocated()
        t0 = time.monotonic()
        try:
            model.load(self.device)
            torch.cuda.synchronize()
        except BaseException:
            model.unload()
            del model
            free_cuda_memory()
            raise
        model.mem_bytes = max(0, torch.cuda.memory_allocated() - before)
        self.loaded[name] = model
        self.last_used[name] = time.monotonic()
        log.info("caricato %s in %.1fs (%.2f GB) %s", name, time.monotonic() - t0, model.mem_bytes / GB, cuda_stats())
        return model

    def unload(self, name: str) -> None:
        model = self.loaded.pop(name, None)
        self.last_used.pop(name, None)
        if model is None:
            return
        model.unload()
        del model
        stats = free_cuda_memory()
        leaked = torch.cuda.memory_allocated() - self._expected_allocated()
        log.info("scaricato %s: %s", name, stats)
        if leaked > LEAK_TOLERANCE:
            raise VramLeak(f"dopo unload di {name} restano {leaked / GB:.2f} GB allocati")

    def evict_others(self, keep: str) -> None:
        for n in [n for n in self.loaded if n != keep]:
            self.unload(n)

    def unload_idle(self) -> None:
        now = time.monotonic()
        for n in list(self.loaded):
            timeout = self.cfgs[n].idle_timeout_s
            if timeout and now - self.last_used[n] > timeout:
                log.info("idle timeout: scarico %s", n)
                self.unload(n)

    def unload_all(self) -> None:
        for n in list(self.loaded):
            self.unload(n)
