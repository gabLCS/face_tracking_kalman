import cv2
import numpy as np


class FaceDetector:
    """
    Detector de faces usando Haar Cascade (OpenCV).
    Atua como "sensor": fornece medições ruidosas/intermitentes da posição do rosto.
    """

    def __init__(self, cascade_path=None, scale_factor=1.1, min_neighbors=5,
                 min_size=(60, 60)):
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Não foi possível carregar o classificador Haar: {cascade_path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, frame_bgr):
        """
        Detecta faces no frame.
        Retorna lista de medições [cx, cy, w, h] (centro e tamanho da caixa).
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        measurements = []
        for (x, y, w, h) in faces:
            cx = x + w / 2.0
            cy = y + h / 2.0
            measurements.append(np.array([cx, cy, w, h], dtype=float))

        return measurements

    @staticmethod
    def bbox_from_state(state):
        """Converte [cx, cy, w, h, ...] para (x, y, w, h) canto superior esquerdo."""
        cx, cy, w, h = state[:4]
        x = int(round(cx - w / 2.0))
        y = int(round(cy - h / 2.0))
        return x, y, int(round(w)), int(round(h))

    @staticmethod
    def clip_bbox(bbox, frame_w, frame_h):
        x, y, w, h = bbox
        x = max(0, min(x, frame_w - 1))
        y = max(0, min(y, frame_h - 1))
        w = max(1, min(w, frame_w - x))
        h = max(1, min(h, frame_h - y))
        return x, y, w, h
