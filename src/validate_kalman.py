"""
Validação da implementação manual do Kalman contra cv2.KalmanFilter.
Requisito do trabalho: "A classe cv2.KalmanFilter pode ser usada somente para validar
a sua implementação: os resultados devem coincidir."

Executar:
  python src/validate_kalman.py
"""

import numpy as np
import cv2
from kalman import KalmanFilter


def make_cv2_kalman(dt, q_pos, q_vel, q_size, q_vsize, r_pos, r_size):
    kf = cv2.KalmanFilter(8, 4)  # 8 estados, 4 medições
    kf.transitionMatrix = np.array([
        [1, 0, 0, 0, dt, 0,  0,  0],
        [0, 1, 0, 0, 0,  dt, 0,  0],
        [0, 0, 1, 0, 0,  0,  dt, 0],
        [0, 0, 0, 1, 0,  0,  0,  dt],
        [0, 0, 0, 0, 1,  0,  0,  0],
        [0, 0, 0, 0, 0,  1,  0,  0],
        [0, 0, 0, 0, 0,  0,  1,  0],
        [0, 0, 0, 0, 0,  0,  0,  1],
    ], dtype=np.float32)

    kf.measurementMatrix = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
    ], dtype=np.float32)

    kf.processNoiseCov = np.diag([
        q_pos, q_pos, q_size, q_size,
        q_vel, q_vel, q_vsize, q_vsize
    ]).astype(np.float32)

    kf.measurementNoiseCov = np.diag([r_pos, r_pos, r_size, r_size]).astype(np.float32)
    kf.errorCovPost = np.eye(8, dtype=np.float32) * 500.0
    kf.errorCovPost[4:, 4:] *= 10.0
    return kf


def main():
    dt = 1.0
    params = dict(q_pos=1.0, q_vel=10.0, q_size=1.0, q_vsize=10.0, r_pos=25.0, r_size=25.0)

    my = KalmanFilter(dt=dt, **params)
    cvk = make_cv2_kalman(dt=dt, **params)

    # Sequência sintética com ruído e algumas falhas (None = sem medição)
    rng = np.random.default_rng(42)
    true_states = []
    cx, cy, w, h = 100.0, 100.0, 80.0, 90.0
    vx, vy = 2.0, 1.0
    for i in range(80):
        cx += vx + rng.normal(0, 0.5)
        cy += vy + rng.normal(0, 0.5)
        true_states.append([cx, cy, w, h])

    measurements = []
    for i, (cx, cy, w, h) in enumerate(true_states):
        # simula falhas de detecção em alguns intervalos
        if 30 <= i < 45 or 65 <= i < 70:
            measurements.append(None)
        else:
            measurements.append(np.array([
                cx + rng.normal(0, 5),
                cy + rng.normal(0, 5),
                w + rng.normal(0, 2),
                h + rng.normal(0, 2),
            ], dtype=float))

    # Inicializa ambos com a primeira medição
    first = measurements[0]
    my.initialize(first)
    cvk.statePost = np.array([[first[0]], [first[1]], [first[2]], [first[3]],
                              [0], [0], [0], [0]], dtype=np.float32)

    max_state_diff = 0.0
    max_pred_diff = 0.0
    rows = []

    for i, z in enumerate(measurements):
        # PREDIÇÃO
        my_pred, _ = my.predict()
        cv_pred = cvk.predict()

        pred_diff = float(np.max(np.abs(my_pred.flatten() - cv_pred.flatten())))
        max_pred_diff = max(max_pred_diff, pred_diff)

        # CORREÇÃO (apenas se houver medição)
        if z is not None:
            my_est, _ = my.correct(z)
            cv_est = cvk.correct(z.astype(np.float32).reshape(4, 1))
            est_diff = float(np.max(np.abs(my_est.flatten() - cv_est.flatten())))
        else:
            # sem medição: só predição (estado já é o predito)
            my_est = my.get_state().reshape(-1, 1)
            cv_est = cv_pred
            # para o cv2, quando não corrigimos, o statePost permanece como o predito
            # já que predict() atualiza statePre e retorna predição; statePost só muda no correct().
            # Para manter equivalência, sincronizamos o post com o pre quando não há medição:
            cvk.statePost = cv_pred.copy()
            cvk.errorCovPost = cvk.errorCovPre.copy()
            est_diff = float(np.max(np.abs(my_est.flatten() - cv_est.flatten())))

        max_state_diff = max(max_state_diff, est_diff)
        rows.append((i, z is not None, pred_diff, est_diff))

    print("=== Validação: implementação manual vs cv2.KalmanFilter ===")
    print(f"Quadros testados: {len(measurements)}")
    print(f"Maior diferença absoluta na PREDIÇÃO:  {max_pred_diff:.10f}")
    print(f"Maior diferença absoluta na ESTIMATIVA: {max_state_diff:.10f}")
    tol = 1e-3
    if max_state_diff < tol and max_pred_diff < tol:
        print(f"\nOK: resultados coincidem (diferença < {tol}).")
    else:
        print(f"\nATENÇÃO: diferença acima de {tol}. Verificar implementação.")

    # Mostra alguns quadros
    print("\nAmostra (frame, tem_medicao, diff_pred, diff_est):")
    for r in rows[:5] + rows[30:35] + rows[-5:]:
        print(f"  frame={r[0]:2d}  medicao={str(r[1]):5s}  diff_pred={r[2]:.8f}  diff_est={r[3]:.8f}")


if __name__ == "__main__":
    main()
