import cv2
import numpy as np
from collections import deque


# Cores BGR (seguindo convenção da aula)
COLOR_MEASUREMENT = (255, 0, 0)    # azul
COLOR_PREDICTION = (0, 0, 255)     # vermelho
COLOR_ESTIMATE = (0, 165, 255)     # laranja
COLOR_TEXT = (255, 255, 255)
COLOR_DARK = (0, 255, 255)         # amarelo para aviso "no escuro"
COLOR_SEARCH = (0, 200, 0)         # verde para região de busca


def draw_bbox(frame, bbox, color, label, thickness=2):
    x, y, w, h = [int(v) for v in bbox]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    if label:
        cv2.putText(frame, label, (x, max(15, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_cross(frame, center, color, size=8, thickness=2):
    cx, cy = int(center[0]), int(center[1])
    cv2.drawMarker(frame, (cx, cy), color, markerType=cv2.MARKER_CROSS,
                   markerSize=size * 2, thickness=thickness)


def bbox_from_cxcywh(state):
    cx, cy, w, h = state[:4]
    x = int(round(cx - w / 2.0))
    y = int(round(cy - h / 2.0))
    return (x, y, int(round(w)), int(round(h)))


class Visualizer:
    def __init__(self, trail_maxlen=120):
        self.trail = deque(maxlen=trail_maxlen)

    def reset_trail(self):
        self.trail.clear()

    def draw(self, frame, result, search_region=None, fps=None, show_search_region=True):
        out = frame.copy()

        measurement = result.get("measurement")
        prediction = result.get("prediction")
        estimate = result.get("estimate")
        in_dark = result.get("in_dark", False)
        matched = result.get("matched", False)
        missing = result.get("missing_count", 0)
        lost = result.get("lost", False)

        # Região de busca (derivada da covariância prevista)
        if show_search_region and search_region is not None and not lost:
            center, axes, angle = search_region
            if axes[0] > 0 and axes[1] > 0 and axes[0] < 2000 and axes[1] < 2000:
                cv2.ellipse(out, center, axes, angle, 0, 360, COLOR_SEARCH, 1)

        # Medição (azul)
        if measurement is not None:
            mb = bbox_from_cxcywh(measurement)
            draw_bbox(out, mb, COLOR_MEASUREMENT, "Medicao (detector)", 2)
            draw_cross(out, measurement[:2], COLOR_MEASUREMENT, 6, 1)

        # Predição (vermelho)
        if prediction is not None and not lost:
            pb = bbox_from_cxcywh(prediction)
            draw_bbox(out, pb, COLOR_PREDICTION, "Predicao", 1)
            draw_cross(out, prediction[:2], COLOR_PREDICTION, 6, 1)

        # Estimativa corrigida (laranja)
        if estimate is not None and not lost:
            eb = bbox_from_cxcywh(estimate)
            draw_bbox(out, eb, COLOR_ESTIMATE, "Estimativa (Kalman)", 2)
            draw_cross(out, estimate[:2], COLOR_ESTIMATE, 6, 2)
            self.trail.append((int(estimate[0]), int(estimate[1])))

        # Trajetória estimada
        pts = list(self.trail)
        for i in range(1, len(pts)):
            # fade leve
            thickness = 2
            cv2.line(out, pts[i - 1], pts[i], COLOR_ESTIMATE, thickness)

        # Indicador de "no escuro" (sem medição)
        if in_dark and not lost:
            cv2.putText(out, f"NO ESCURO (sem medicao) - predicao apenas ({missing} frames)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_DARK, 2, cv2.LINE_AA)
            # borda de aviso
            cv2.rectangle(out, (5, 5), (out.shape[1] - 5, out.shape[0] - 5), COLOR_DARK, 2)

        if lost:
            cv2.putText(out, "TRILHA PERDIDA - aguardando deteccao para reiniciar",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        # Status
        status = "DETECCAO OK" if matched else ("PREDICAO APENAS" if not lost else "SEM TRILHA")
        cv2.putText(out, f"Status: {status}", (10, out.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1, cv2.LINE_AA)

        if fps is not None:
            cv2.putText(out, f"FPS: {fps:.1f}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1, cv2.LINE_AA)

        # Legenda
        legend_y = out.shape[0] - 70
        cv2.putText(out, "Azul: medicao | Vermelho: predicao | Laranja: estimativa",
                    (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)

        return out
