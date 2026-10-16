from aipool.common.config import ModelCfg
from aipool.vision_worker.models.base import VisionModel


def build_model(cfg: ModelCfg) -> VisionModel:
    """Registro dei backend torch. Per aggiungere un modello: nuova classe + riga qui."""
    if cfg.name == "yolo":
        from aipool.vision_worker.models.yolo import YoloModel
        return YoloModel(cfg)
    if cfg.name == "ppocr":
        from aipool.vision_worker.models.ppocr import PPOCRModel
        return PPOCRModel(cfg)
    raise KeyError(f"nessun backend torch per '{cfg.name}'")
