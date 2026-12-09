import numpy as np
from kalman import KalmanFilter


class FaceTracker:
    """
    Rastreador de um rosto com filtro de Kalman.

    - Prediz a cada quadro.
    - Associa uma detecção usando gating (distância de Mahalanobis) e vizinho mais próximo.
    - Corrige quando há medição válida; segue só com predição quando não há.
    - Reinicializa após muitos quadros sem medição ("trilha perdida").
    """

    def __init__(self, dt=1.0, max_missing=30, gating_threshold=9.21,
                 q_pos=1.0, q_vel=10.0, q_size=1.0, q_vsize=10.0,
                 r_pos=10.0, r_size=10.0):
        """
        gating_threshold: limiar para distância de Mahalanobis (d^2).
          Para 4 dimensões de medição, 9.21 corresponde a ~99% (chi-quadrado).
          5.99 ~ 95%. Ajuste conforme a cena.
        max_missing: número máximo de quadros só com predição antes de reiniciar.
        """
        self.dt = dt
        self.max_missing = max_missing
        self.gating_threshold = gating_threshold

        self.kf_params = dict(
            dt=dt, q_pos=q_pos, q_vel=q_vel, q_size=q_size, q_vsize=q_vsize,
            r_pos=r_pos, r_size=r_size,
        )
        self.kf = KalmanFilter(**self.kf_params)

        self.missing_count = 0
        self.total_frames = 0
        self.frames_with_detection = 0
        self.frames_predicted_only = 0
        self.reinitializations = 0

        # Histórico para visualização/experimentos
        self.history = []  # lista de dicts por frame

    def _new_kf(self):
        return KalmanFilter(**self.kf_params)

    def update(self, detections):
        """
        Processa um quadro.
        detections: lista de np.array([cx, cy, w, h])

        Retorna dict com:
          measurement, prediction, estimate, matched, missing_count, in_dark, lost
        """
        self.total_frames += 1
        result = {
            "frame": self.total_frames,
            "measurement": None,
            "prediction": None,
            "estimate": None,
            "matched": False,
            "in_dark": False,
            "lost": False,
            "missing_count": self.missing_count,
            "gating_threshold": self.gating_threshold,
        }

        # Se não está inicializado, precisa de uma detecção para começar
        if not self.kf.initialized:
            if len(detections) > 0:
                # pega a maior detecção (heurística simples para inicialização)
                z = max(detections, key=lambda d: d[2] * d[3])
                self.kf.initialize(z)
                result["measurement"] = z.copy()
                result["prediction"] = z.copy()
                result["estimate"] = self.kf.get_measurement_prediction().copy()
                result["estimate_state"] = self.kf.get_state().copy()
                result["matched"] = True
                self.frames_with_detection += 1
            else:
                result["lost"] = True
            self.history.append(result)
            return result

        # 1) PREDIÇÃO (sempre)
        self.kf.predict()
        prediction = self.kf.get_measurement_prediction().copy()
        result["prediction"] = prediction

        # 2) ASSOCIAÇÃO (gating + vizinho mais próximo)
        matched_z = None
        best_dist = None
        if len(detections) > 0:
            for z in detections:
                d2 = self.kf.gating_distance(z)
                if d2 <= self.gating_threshold:
                    if best_dist is None or d2 < best_dist:
                        best_dist = d2
                        matched_z = z

        # 3) CORREÇÃO ou "NO ESCURO"
        if matched_z is not None:
            self.kf.correct(matched_z)
            self.missing_count = 0
            result["measurement"] = matched_z.copy()
            result["matched"] = True
            result["in_dark"] = False
            self.frames_with_detection += 1
        else:
            # Sem medição válida: fica só com a predição
            self.missing_count += 1
            result["matched"] = False
            result["in_dark"] = True
            self.frames_predicted_only += 1

        result["estimate"] = self.kf.get_measurement_prediction().copy()
        result["estimate_state"] = self.kf.get_state().copy()
        result["missing_count"] = self.missing_count

        # 4) TRILHA PERDIDA -> reinicializa
        if self.missing_count > self.max_missing:
            result["lost"] = True
            self.kf = self._new_kf()
            self.missing_count = 0
            self.reinitializations += 1
            # mantém estimate/prediction como última predição para visualização do frame

        self.history.append(result)
        return result

    def get_search_region(self):
        """
        Retorna elipse/região de busca baseada na covariância prevista no espaço de medição.
        Retorna (center, axes, angle) para cv2.ellipse, ou None se não inicializado.
        """
        if not self.kf.initialized:
            return None
        S = self.kf.get_predicted_covariance_measurement()
        # usa submatriz 2x2 da posição (cx, cy)
        S_pos = S[0:2, 0:2]
        vals, vecs = np.linalg.eigh(S_pos)
        vals = np.maximum(vals, 1e-6)
        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        # raio proporcional a sqrt(limiar) para coincidir com gating
        k = np.sqrt(self.gating_threshold)
        axes = (int(np.ceil(k * np.sqrt(vals[0]))), int(np.ceil(k * np.sqrt(vals[1]))))
        center = self.kf.get_measurement_prediction()[:2]
        return (int(center[0]), int(center[1])), axes, float(angle)

    def stats(self):
        return {
            "total_frames": self.total_frames,
            "frames_with_detection": self.frames_with_detection,
            "frames_predicted_only": self.frames_predicted_only,
            "reinitializations": self.reinitializations,
            "detection_rate": (self.frames_with_detection / self.total_frames) if self.total_frames else 0.0,
        }


