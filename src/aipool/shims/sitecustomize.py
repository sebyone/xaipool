"""Workaround vLLM + MIG su bare metal (caricato da Python in ogni processo che ha questa cartella in PYTHONPATH).

vLLM traduce CUDA_VISIBLE_DEVICES=MIG-<uuid> in un indice con nvmlDeviceGetIndex(), che per un'istanza MIG
e' l'indice *dentro* la GPU (0..3), poi lo passa a nvmlDeviceGetHandleByIndex(), che conosce solo le GPU
fisiche -> NVMLError_InvalidArgument. Qui, dopo l'import di vllm.platforms.cuda, sostituiamo quella funzione
con una che restituisce il handle della GPU genitore dell'istanza MIG assegnata al processo.

Si attiva solo se CUDA_VISIBLE_DEVICES e' un UUID MIG. Agganciato all'import (non a un modulo vendored) per
funzionare anche nei processi figli (engine core / worker) che ereditano PYTHONPATH.
"""
import importlib.machinery
import os
import sys

_TARGET = "vllm.platforms.cuda"
_UUID = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]


def _patch(module):
    nvml = getattr(module, "pynvml", None)
    if nvml is None or getattr(nvml, "_aipool_mig_patched", False):
        return
    orig = nvml.nvmlDeviceGetHandleByIndex

    def by_index(index):
        try:
            mig = nvml.nvmlDeviceGetHandleByUUID(_UUID)
            return nvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(mig)  # GPU genitore
        except Exception:  # noqa: BLE001
            return orig(index)

    nvml.nvmlDeviceGetHandleByIndex = by_index
    nvml._aipool_mig_patched = True


class _Finder:
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


if _UUID.startswith("MIG-"):
    sys.meta_path.insert(0, _Finder())
