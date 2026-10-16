from abc import ABC, abstractmethod

from aipool.common.config import ModelCfg


class VisionModel(ABC):
    """Interfaccia comune dei backend vision.

    infer_batch riceve i byte grezzi delle immagini e restituisce un risultato JSON-serializzabile
    per ciascuna, nello stesso ordine. Un backend futuro (es. tracker NVIDIA) implementa la stessa interfaccia.
    """

    def __init__(self, cfg: ModelCfg):
        self.cfg = cfg
        self.mem_bytes = 0  # memoria CUDA allocata dal load (misurata dal pool)

    @abstractmethod
    def load(self, device) -> None: ...

    @abstractmethod
    def unload(self) -> None:
        """Azzera TUTTI i riferimenti a tensori/moduli CUDA (il pool poi fa gc + empty_cache)."""

    @abstractmethod
    def infer_batch(self, blobs: list[bytes]) -> list[dict]: ...
