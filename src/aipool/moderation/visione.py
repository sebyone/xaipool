import logging

import cv2
import torch
from nudenet import NudeDetector
from ultralytics import YOLO


logger = logging.getLogger(__name__)

# Da sfocare: persone (YOLO non conosce l'eta') e veicoli.
TARGET_CLASSES = {
    "person",
    "car", "truck", "bus", "motorcycle", "motorbike",
}

# Parti esposte di NudeNet; le _COVERED e i volti non sono nudita'.
NUDITY_CLASSES = {
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}


class YoloCV:

    def __init__(self, model_path="yolo11n.pt", extra_model_paths=None, conf=0.3,
                 nudity_conf=0.25, blur_strength=0.16, detect_nudity=True):
        self.model_path = model_path
        self.extra_model_paths = extra_model_paths or []
        self.conf = conf  # soglia bassa: un falso positivo costa solo una macchia sfocata
        self.nudity_conf = nudity_conf
        self.blur_strength = blur_strength  # kernel di sfocatura, in frazione del box
        self.detect_nudity = detect_nudity
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = [self.load_model(path) for path in [model_path] + self.extra_model_paths]
        self.nudity_detector = NudeDetector() if detect_nudity else None

    def load_model(self, path):
        logger.info(f"Loading YOLO model from {path}")
        model = YOLO(path)
        names = {name.lower() for name in model.names.values()}
        if not names & TARGET_CLASSES:
            logger.warning(f"Model {path} has none of the target classes: {sorted(names)[:10]}")
        return model

    def copy(self):
        """Un'altra istanza, con pesi propri."""
        return YoloCV(self.model_path, self.extra_model_paths, self.conf,
                      self.nudity_conf, self.blur_strength, self.detect_nudity)

    def detect(self, frame):
        """[(label, confidenza, (x1, y1, x2, y2))] delle regioni da nascondere."""
        detections = []
        for model in self.models:
            results = model.predict(frame, conf=self.conf, device=self.device, verbose=False)
            for result in results:
                for box in result.boxes:
                    label = result.names[int(box.cls[0])].lower()
                    if label not in TARGET_CLASSES:
                        continue
                    x1, y1, x2, y2 = (int(value) for value in box.xyxy[0])
                    detections.append((label, float(box.conf[0]), (x1, y1, x2, y2)))
        return detections + self.detect_nudity_regions(frame)

    def detect_nudity_regions(self, frame):
        if self.nudity_detector is None:
            return []
        detections = []
        for found in self.nudity_detector.detect(frame):
            if found["class"] not in NUDITY_CLASSES or found["score"] < self.nudity_conf:
                continue
            x, y, width, height = found["box"]  # NudeNet usa x, y, w, h
            detections.append((found["class"].lower(), found["score"], (x, y, x + width, y + height)))
        return detections

    def blur(self, frame, detections):
        for _, _, (x1, y1, x2, y2) in detections:
            region = frame[y1:y2, x1:x2]
            if region.size == 0:
                continue
            # dispari e con un minimo: sui box piccoli si riconoscerebbe ancora tutto
            kernel = max(9, int(min(region.shape[:2]) * self.blur_strength) | 1) | 1
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(region, (kernel, kernel), 0)
        return frame
