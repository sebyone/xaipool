"""PP-OCR (detection DB + recognition CTC) in PyTorch.

NON TESTATO: il formato dei pesi non era noto alla scrittura. Assunzioni, da verificare sui file reali:
  - {path}/det.pt  e {path}/rec.pt  sono moduli TorchScript (torch.jit.save);
  - det: input [B,3,H,W] normalizzato ImageNet, output prob-map [B,1,H,W];
  - rec: input [B,3,48,W] normalizzato (x/255-0.5)/0.5, output logits [B,T,C] con classe 0 = blank CTC;
  - {path}/dict.txt: un carattere per riga (indice 1..N, 0 e' il blank).
Nomi file e batch di recognition sono in `options` nel YAML. Se i pesi sono in un altro formato,
modificare solo `_load_nets`.
"""
import cv2
import numpy as np
import torch

from aipool.vision_worker.models.base import VisionModel

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class PPOCRModel(VisionModel):
    def _load_nets(self, device):
        o, p = self.cfg.options, self.cfg.path
        det = torch.jit.load(f"{p}/{o.get('det_weights', 'det.pt')}", map_location=device)
        rec = torch.jit.load(f"{p}/{o.get('rec_weights', 'rec.pt')}", map_location=device)
        return det.half().eval(), rec.half().eval()

    def load(self, device) -> None:
        o = self.cfg.options
        self.device = device
        self.det, self.rec = self._load_nets(device)
        with open(f"{self.cfg.path}/{o.get('charset', 'dict.txt')}", encoding="utf-8") as f:
            self.charset = ["<blank>"] + [line.rstrip("\n") for line in f] + [" "]
        self.rec_batch = int(o.get("rec_batch", 32))
        self.det_side = int(o.get("det_max_side", 960))

    def unload(self) -> None:
        self.det = self.rec = None

    # ---------------------------------------------------------------- detection
    def _prep_det(self, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        r = min(1.0, self.det_side / max(h, w))
        nh, nw = max(32, round(h * r / 32) * 32), max(32, round(w * r / 32) * 32)
        img = cv2.resize(rgb, (nw, nh)).astype(np.float32) / 255.0
        return ((img - _MEAN) / _STD), (nw / w, nh / h)

    def _boxes(self, prob: np.ndarray, sx: float, sy: float, w: int, h: int):
        mask = (prob > 0.3).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            if cv2.contourArea(c) < 12:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if float(prob[y:y + bh, x:x + bw].mean()) < 0.5:
                continue
            d = bw * bh * 1.5 / (2 * (bw + bh))  # unclip DB: la mappa e' piu' stretta del testo
            x1, y1 = max(0, (x - d) / sx), max(0, (y - d) / sy)
            x2, y2 = min(w, (x + bw + d) / sx), min(h, (y + bh + d) / sy)
            if x2 - x1 > 3 and y2 - y1 > 3:
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
        return sorted(boxes, key=lambda b: (b[1] // 10, b[0]))

    # -------------------------------------------------------------- recognition
    def _recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        out: list[tuple[str, float] | None] = [None] * len(crops)
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / crops[i].shape[0])
        for s in range(0, len(order), self.rec_batch):
            idx = order[s:s + self.rec_batch]
            wmax = max(int(np.ceil(48 * crops[i].shape[1] / crops[i].shape[0])) for i in idx)
            batch = np.zeros((len(idx), 3, 48, wmax), np.float32)
            for k, i in enumerate(idx):
                c = crops[i]
                w = int(np.ceil(48 * c.shape[1] / c.shape[0]))
                c = cv2.resize(c, (w, 48)).astype(np.float32) / 255.0
                batch[k, :, :, :w] = ((c - 0.5) / 0.5).transpose(2, 0, 1)
            logits = self.rec(torch.from_numpy(batch).to(self.device).half())
            probs = logits.float().softmax(-1)
            conf, ids = probs.max(-1)
            for k, i in enumerate(idx):
                out[i] = self._ctc_decode(ids[k].tolist(), conf[k].tolist())
        return out  # type: ignore[return-value]

    def _ctc_decode(self, ids: list[int], conf: list[float]) -> tuple[str, float]:
        chars, scores, prev = [], [], 0
        for t, c in zip(ids, conf):
            if c and t != prev and t != 0 and t < len(self.charset):
                chars.append(self.charset[t])
                scores.append(c)
            prev = t
        return "".join(chars), float(np.mean(scores)) if scores else 0.0

    # --------------------------------------------------------------------- API
    @torch.inference_mode()
    def infer_batch(self, blobs: list[bytes]) -> list[dict]:
        rgbs = []
        for b in blobs:
            bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("immagine non decodificabile")
            rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        # det: un solo tensore per tutto il batch (padding al massimo H,W)
        prepped = [self._prep_det(im) for im in rgbs]
        H = max(p[0].shape[0] for p in prepped)
        W = max(p[0].shape[1] for p in prepped)
        x = np.zeros((len(rgbs), 3, H, W), np.float32)
        for i, (img, _) in enumerate(prepped):
            x[i, :, :img.shape[0], :img.shape[1]] = img.transpose(2, 0, 1)
        prob = self.det(torch.from_numpy(x).to(self.device).half()).float()[:, 0].cpu().numpy()

        # rec: tutti i crop di tutte le immagini insieme
        all_boxes, crops, owner = [], [], []
        for i, im in enumerate(rgbs):
            (img, (sx, sy)) = prepped[i]
            h, w = im.shape[:2]
            bxs = self._boxes(prob[i, :img.shape[0], :img.shape[1]], sx, sy, w, h)
            all_boxes.append(bxs)
            for x1, y1, x2, y2 in bxs:
                crops.append(im[y1:y2, x1:x2])
                owner.append(i)
        texts = self._recognize(crops) if crops else []

        results = [{"image_size": [im.shape[1], im.shape[0]], "lines": []} for im in rgbs]
        k = 0
        for i, bxs in enumerate(all_boxes):
            for box in bxs:
                text, score = texts[k]
                k += 1
                results[i]["lines"].append({"box": list(box), "text": text, "score": score})
        return results
