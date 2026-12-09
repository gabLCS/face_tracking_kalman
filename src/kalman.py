import numpy as np


class KalmanFilter:
    """
    Filtro de Kalman linear implementado manualmente.

    Estado (8D): [cx, cy, w, h, vx, vy, vw, vh]^T
      - (cx, cy): centro da caixa do rosto
      - (w, h): largura e altura da caixa
      - (vx, vy, vw, vh): velocidades correspondentes

    Medição (4D): [cx, cy, w, h]^T
      - apenas posição/tamanho observados; velocidades são inferidas pelo filtro.

    Modelo: velocidade constante (para centro e para tamanho da caixa).
    """

    def __init__(self, dt=1.0, q_pos=1.0, q_vel=10.0, q_size=1.0, q_vsize=10.0,
                 r_pos=10.0, r_size=10.0):
        self.dt = float(dt)

        # Matriz de transição de estado (D) - modelo de velocidade constante
        # x_k = D * x_{k-1}
        self.D = np.array([
            [1, 0, 0, 0, dt, 0,  0,  0],
            [0, 1, 0, 0, 0,  dt, 0,  0],
            [0, 0, 1, 0, 0,  0,  dt, 0],
            [0, 0, 0, 1, 0,  0,  0,  dt],
            [0, 0, 0, 0, 1,  0,  0,  0],
            [0, 0, 0, 0, 0,  1,  0,  0],
            [0, 0, 0, 0, 0,  0,  1,  0],
            [0, 0, 0, 0, 0,  0,  0,  1],
        ], dtype=float)

        # Matriz de medição (M) - observamos apenas [cx, cy, w, h]
        self.M = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
        ], dtype=float)

        # Covariância do ruído do processo (Qd / Q)
        # Controla o quanto confiamos no modelo de movimento.
        # Valores maiores => filtro mais "nervoso" (acompanha mais a medição).
        # Valores menores  => filtro mais "teimoso" (suaviza mais, mais atraso).
        self.Q = np.diag([
            q_pos, q_pos, q_size, q_size,
            q_vel, q_vel, q_vsize, q_vsize
        ]).astype(float)

        # Covariância do ruído de medição (Qm / R)
        # Controla o quanto confiamos no detector.
        self.R = np.diag([r_pos, r_pos, r_size, r_size]).astype(float)

        # Estado inicial e covariância inicial
        self.x = np.zeros((8, 1), dtype=float)  # estado
        self.P = np.eye(8, dtype=float) * 500.0  # incerteza inicial alta

        self.I = np.eye(8, dtype=float)
        self.initialized = False

    def initialize(self, measurement):
        """Inicializa o estado a partir da primeira medição [cx, cy, w, h]."""
        z = np.asarray(measurement, dtype=float).reshape(4, 1)
        self.x = np.zeros((8, 1), dtype=float)
        self.x[0:4] = z
        # velocidades começam em zero
        self.P = np.eye(8, dtype=float) * 500.0
        self.P[4:, 4:] *= 10.0  # incerteza maior nas velocidades
        self.initialized = True

    def predict(self):
        """
        Etapa de PREDIÇÃO:
          x_pred = D * x
          P_pred = D * P * D^T + Q
        """
        self.x = self.D @ self.x
        self.P = self.D @ self.P @ self.D.T + self.Q
        return self.x.copy(), self.P.copy()

    def correct(self, measurement):
        """
        Etapa de CORREÇÃO:
          y = z - M * x_pred              (inovação/resíduo)
          S = M * P_pred * M^T + R        (covariância da inovação)
          K = P_pred * M^T * S^-1         (ganho de Kalman)
          x = x_pred + K * y
          P = (I - K * M) * P_pred
        """
        z = np.asarray(measurement, dtype=float).reshape(4, 1)

        # Inovação
        y = z - (self.M @ self.x)

        # Covariância da inovação
        S = self.M @ self.P @ self.M.T + self.R

        # Ganho de Kalman
        K = self.P @ self.M.T @ np.linalg.inv(S)

        # Atualização do estado e da covariância
        self.x = self.x + (K @ y)
        self.P = (self.I - K @ self.M) @ self.P

        return self.x.copy(), self.P.copy()

    def gating_distance(self, measurement):
        """
        Distância de Mahalanobis da medição em relação à predição atual.
        Usa a covariância da inovação S = M*P*M^T + R.
        Útil para rejeitar medições espúrias (gating).
        """
        z = np.asarray(measurement, dtype=float).reshape(4, 1)
        y = z - (self.M @ self.x)
        S = self.M @ self.P @ self.M.T + self.R
        d2 = float((y.T @ np.linalg.inv(S) @ y).item())
        return d2

    def get_state(self):
        """Retorna (cx, cy, w, h, vx, vy, vw, vh) como vetor 1D."""
        return self.x.flatten()

    def get_measurement_prediction(self):
        """Retorna a predição projetada no espaço de medição [cx, cy, w, h]."""
        return (self.M @ self.x).flatten()

    def get_predicted_covariance_measurement(self):
        """Retorna S_pred = M*P*M^T (covariância da predição no espaço de medição)."""
        return self.M @ self.P @ self.M.T
