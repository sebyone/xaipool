"""YOLOv8 (checkpoint Ultralytics .pt) eseguito come nn.Module PyTorch puro con batch di tensori.

Il pacchetto `ultralytics` serve solo per deserializzare il checkpoint e per la NMS; il forward e il
batching sono nostri.
"""
import cv2
import numpy as np
import torch

from aipool.vision_worker.models.base import VisionModel


def _letterbox(img: np.ndarray, size: int):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, left, top


class YoloModel(VisionModel):
    def load(self, device) -> None:
        o = self.cfg.options
        self.device = device
        self.imgsz = int(o.get("imgsz", 640))
        self.conf = float(o.get("conf", 0.25))
        self.iou = float(o.get("iou", 0.45))
        ckpt = torch.load(self.cfg.path, map_location="cpu", weights_only=False)
        net = (ckpt.get("ema") or ckpt["model"]) if isinstance(ckpt, dict) else ckpt
        del ckpt  # il checkpoint contiene anche optimizer/ema: non deve restare vivo
        net = net.float().fuse().eval() if hasattr(net, "fuse") else net.float().eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.names = net.names
        self.net = net.to(device).half()
        with torch.inference_mode():  # warmup: inizializza kernel/workspace prima della misura
            self.net(torch.zeros(1, 3, self.imgsz, self.imgsz, device=device, dtype=torch.half))

    def unload(self) -> None:
        self.net = None
        self.names = None

    @torch.inference_mode()
    def infer_batch(self, blobs: list[bytes]) -> list[dict]:
        try:
            from ultralytics.utils.nms import non_max_suppression  # ultralytics recenti (verificato su 8.4.178)
        except ImportError:
            from ultralytics.utils.ops import non_max_suppression

        imgs, meta = [], []
        for b in blobs:
            bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("immagine non decodificabile")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            canvas, r, left, top = _letterbox(rgb, self.imgsz)
            imgs.append(canvas)
            meta.append((r, left, top, rgb.shape[1], rgb.shape[0]))
        x = torch.from_numpy(np.stack(imgs)).to(self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).half().div_(255)  # [B,3,H,W] unico tensore per tutto il batch
        out = self.net(x)
        pred = out[0] if isinstance(out, (list, tuple)) else out
        dets = non_max_suppression(pred, self.conf, self.iou)
        results = []
        for d, (r, left, top, w, h) in zip(dets, meta):
            d = d.float().cpu().numpy()
            items = []
            for x1, y1, x2, y2, conf, cls in d[:, :6]:  # le versioni recenti possono aggiungere colonne extra
                box = [(x1 - left) / r, (y1 - top) / r, (x2 - left) / r, (y2 - top) / r]
                box = [float(np.clip(box[0], 0, w)), float(np.clip(box[1], 0, h)),
                       float(np.clip(box[2], 0, w)), float(np.clip(box[3], 0, h))]
                items.append({"box": box, "conf": float(conf), "cls": int(cls), "name": self.names[int(cls)]})
            results.append({"image_size": [w, h], "detections": items})
        return results
