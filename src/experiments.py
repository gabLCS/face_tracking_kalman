"""
Experimentos para o relatório (Opção 2).

Gera:
- CSVs/logs por configuração
- Gráficos de trajetória (bruta vs filtrada)
- Comparação de 3 configurações de Qd (teimoso, intermediário, nervoso)
- Métricas: variância da posição, atraso (lag) aproximado, frames recuperados na oclusão

Uso:
  python src/experiments.py --video videos/meu_video.mp4 --out outputs/exp1

Para comparar 3 Qd no mesmo vídeo:
  python src/experiments.py --video videos/meu_video.mp4 --out outputs/exp_qd --compare-qd

Para avaliar com ground truth anotado (CSV com colunas frame,cx,cy):
  python src/experiments.py --video videos/meu_video.mp4 --out outputs/exp_gt --gt outputs/ground_truth.csv
"""

import argparse
import csv
import math
import os

import cv2
import numpy as np

from detector import FaceDetector
from tracker import FaceTracker


PRESETS_QD = {
    "teimoso":      dict(q_pos=0.01, q_vel=0.1,  q_size=0.01, q_vsize=0.1),
    "intermediario": dict(q_pos=1.0,  q_vel=10.0, q_size=1.0,  q_vsize=10.0),
    "nervoso":      dict(q_pos=50.0, q_vel=200.0, q_size=20.0, q_vsize=100.0),
}


def run_tracker_on_video(video_path, tracker_params, max_frames=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir: {video_path}")
    detector = FaceDetector()
    tracker = FaceTracker(**tracker_params)

    rows = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        detections = detector.detect(frame)
        result = tracker.update(detections)

        def g(arr, i):
            return float(arr[i]) if arr is not None else np.nan
        est_state = result.get("estimate_state")
        rows.append({
            "frame": frame_idx,
            "detected": len(detections),
            "matched": int(result.get("matched", False)),
            "in_dark": int(result.get("in_dark", False)),
            "lost": int(result.get("lost", False)),
            "missing_count": result.get("missing_count", 0),
            "meas_cx": g(result.get("measurement"), 0),
            "meas_cy": g(result.get("measurement"), 1),
            "pred_cx": g(result.get("prediction"), 0),
            "pred_cy": g(result.get("prediction"), 1),
            "est_cx": g(result.get("estimate"), 0),
            "est_cy": g(result.get("estimate"), 1),
            "est_vx": g(est_state, 4),
            "est_vy": g(est_state, 5),
        })
        if max_frames and frame_idx >= max_frames:
            break

    cap.release()
    return rows, tracker.stats()


def save_rows_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_ground_truth(path):
    gt = {}
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            gt[int(row["frame"])] = (float(row["cx"]), float(row["cy"]))
    return gt


def compute_metrics(rows, gt=None):
    meas = np.array([[r["meas_cx"], r["meas_cy"]] for r in rows], dtype=float)
    est = np.array([[r["est_cx"], r["est_cy"]] for r in rows], dtype=float)
    valid_meas = ~np.isnan(meas[:, 0])
    valid_est = ~np.isnan(est[:, 0])

    metrics = {}
    # Variância da posição estimada (quanto menor, mais suave)
    if valid_est.any():
        metrics["var_est_cx"] = float(np.nanvar(est[:, 0]))
        metrics["var_est_cy"] = float(np.nanvar(est[:, 1]))
        metrics["var_est_total"] = float(np.nanvar(est[:, 0]) + np.nanvar(est[:, 1]))
    # Variância da medição bruta
    if valid_meas.any():
        metrics["var_meas_cx"] = float(np.nanvar(meas[:, 0]))
        metrics["var_meas_cy"] = float(np.nanvar(meas[:, 1]))
        metrics["var_meas_total"] = float(np.nanvar(meas[:, 0]) + np.nanvar(meas[:, 1]))

    # Jitter (diferença quadro-a-quadro) - proxy de suavidade
    def jitter(arr, mask):
        pts = arr[mask]
        if len(pts) < 2:
            return float("nan")
        d = np.diff(pts, axis=0)
        return float(np.mean(np.sqrt((d ** 2).sum(axis=1))))
    metrics["jitter_meas_px"] = jitter(meas, valid_meas)
    metrics["jitter_est_px"] = jitter(est, valid_est)

    # Erro vs ground truth (referência marcada à mão)
    if gt:
        errs_meas, errs_est = [], []
        for r in rows:
            f = r["frame"]
            if f in gt:
                gx, gy = gt[f]
                if not np.isnan(r["meas_cx"]):
                    errs_meas.append(math.hypot(r["meas_cx"] - gx, r["meas_cy"] - gy))
                if not np.isnan(r["est_cx"]):
                    errs_est.append(math.hypot(r["est_cx"] - gx, r["est_cy"] - gy))
        if errs_meas:
            metrics["mae_meas_vs_gt_px"] = float(np.mean(errs_meas))
        if errs_est:
            metrics["mae_est_vs_gt_px"] = float(np.mean(errs_est))
        metrics["gt_points"] = len(gt)

    # Oclusão / "no escuro"
    dark_frames = sum(1 for r in rows if r["in_dark"])
    metrics["frames_no_escuro"] = dark_frames
    metrics["total_frames"] = len(rows)
    # maior sequência contínua no escuro
    max_run = run = 0
    for r in rows:
        if r["in_dark"]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    metrics["maior_seq_no_escuro"] = max_run

    # Atraso (lag) aproximado por correlação cruzada no eixo X (quando há movimento)
    if valid_meas.sum() > 10 and valid_est.sum() > 10:
        # interpola medição nos frames sem detecção para correlação simples
        m = meas[:, 0].copy()
        e = est[:, 0].copy()
        idx = np.arange(len(m))
        good_m = ~np.isnan(m)
        good_e = ~np.isnan(e)
        if good_m.sum() > 10 and good_e.sum() > 10:
            m_i = np.interp(idx, idx[good_m], m[good_m])
            e_i = np.interp(idx, idx[good_e], e[good_e])
            m_i = m_i - m_i.mean()
            e_i = e_i - e_i.mean()
            corr = np.correlate(m_i, e_i, mode="full")
            lags = np.arange(-(len(m_i) - 1), len(m_i))
            # limita busca a +/- 30 frames
            window = (lags >= -30) & (lags <= 30)
            lags_w = lags[window]
            corr_w = corr[window]
            best_lag = int(lags_w[np.argmax(corr_w)])
            metrics["lag_estimado_frames"] = best_lag
    return metrics


def plot_trajectories(rows, out_path, title="Trajetória: detector vs Kalman"):
    import matplotlib.pyplot as plt

    meas = np.array([[r["meas_cx"], r["meas_cy"]] for r in rows], dtype=float)
    est = np.array([[r["est_cx"], r["est_cy"]] for r in rows], dtype=float)
    pred = np.array([[r["pred_cx"], r["pred_cy"]] for r in rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # plano XY
    ax = axes[0]
    ax.plot(meas[:, 0], meas[:, 1], "b.-", alpha=0.4, label="Medição (detector)")
    ax.plot(pred[:, 0], pred[:, 1], "r--", alpha=0.4, label="Predição")
    ax.plot(est[:, 0], est[:, 1], color="orange", linewidth=2, label="Estimativa (Kalman)")
    ax.set_title("Trajetória no plano (X,Y)")
    ax.set_xlabel("cx (px)")
    ax.set_ylabel("cy (px)")
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)

    # X ao longo do tempo
    ax = axes[1]
    frames = [r["frame"] for r in rows]
    ax.plot(frames, meas[:, 0], "b.-", alpha=0.4, label="Medição cx")
    ax.plot(frames, est[:, 0], color="orange", linewidth=2, label="Estimativa cx")
    # marca períodos no escuro
    in_dark = np.array([r["in_dark"] for r in rows], dtype=bool)
    if in_dark.any():
        ax.fill_between(frames, np.nanmin(meas[:, 0]) - 10, np.nanmax(meas[:, 0]) + 10,
                        where=in_dark, color="yellow", alpha=0.2, label="No escuro")
    ax.set_title("Coordenada X ao longo do tempo")
    ax.set_xlabel("Frame")
    ax.set_ylabel("cx (px)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Gráfico salvo: {out_path}")


def plot_qd_comparison(results_by_name, out_path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results_by_name), 1, figsize=(12, 3.5 * len(results_by_name)), sharex=False)
    if len(results_by_name) == 1:
        axes = [axes]

    for ax, (name, rows) in zip(axes, results_by_name.items()):
        frames = [r["frame"] for r in rows]
        meas = np.array([r["meas_cx"] for r in rows], dtype=float)
        est = np.array([r["est_cx"] for r in rows], dtype=float)
        in_dark = np.array([r["in_dark"] for r in rows], dtype=bool)
        ax.plot(frames, meas, "b.-", alpha=0.35, label="Medição cx")
        ax.plot(frames, est, color="orange", linewidth=2, label="Estimativa cx")
        if in_dark.any():
            ymin = np.nanmin([np.nanmin(meas), np.nanmin(est)]) - 10
            ymax = np.nanmax([np.nanmax(meas), np.nanmax(est)]) + 10
            ax.fill_between(frames, ymin, ymax, where=in_dark, color="yellow", alpha=0.2, label="No escuro")
        ax.set_title(f"Qd = {name}")
        ax.set_xlabel("Frame")
        ax.set_ylabel("cx (px)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Comparação de Qd: teimoso x intermediário x nervoso")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Gráfico salvo: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Caminho do vídeo")
    ap.add_argument("--out", default="outputs/experimento", help="Pasta de saída")
    ap.add_argument("--gt", default=None, help="CSV de ground truth (frame,cx,cy)")
    ap.add_argument("--compare-qd", action="store_true", help="Roda presets teimoso/intermediario/nervoso")
    ap.add_argument("--max-missing", type=int, default=30)
    ap.add_argument("--gating-threshold", type=float, default=9.21)
    ap.add_argument("--r-pos", type=float, default=25.0)
    ap.add_argument("--r-size", type=float, default=25.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gt = load_ground_truth(args.gt) if args.gt else None

    base = dict(
        dt=1.0, max_missing=args.max_missing, gating_threshold=args.gating_threshold,
        r_pos=args.r_pos, r_size=args.r_size,
    )

    if args.compare_qd:
        results = {}
        summary = []
        for name, qd in PRESETS_QD.items():
            params = {**base, **qd}
            rows, stats = run_tracker_on_video(args.video, params)
            results[name] = rows
            save_rows_csv(rows, os.path.join(args.out, f"log_{name}.csv"))
            m = compute_metrics(rows, gt)
            m["preset"] = name
            m.update({f"stat_{k}": v for k, v in stats.items()})
            summary.append(m)
            print(f"\n[{name}] {m}")
        plot_qd_comparison(results, os.path.join(args.out, "comparacao_qd.png"))
        # também salva trajetórias individuais
        for name, rows in results.items():
            plot_trajectories(rows, os.path.join(args.out, f"traj_{name}.png"),
                              title=f"Trajetória - Qd {name}")
        # salva resumo
        save_rows_csv(summary, os.path.join(args.out, "resumo_metricas.csv"))
        print(f"\nResumo salvo em {os.path.join(args.out, 'resumo_metricas.csv')}")
    else:
        params = {**base, **PRESETS_QD["intermediario"]}
        rows, stats = run_tracker_on_video(args.video, params)
        save_rows_csv(rows, os.path.join(args.out, "log.csv"))
        m = compute_metrics(rows, gt)
        m.update({f"stat_{k}": v for k, v in stats.items()})
        save_rows_csv([m], os.path.join(args.out, "metricas.csv"))
        plot_trajectories(rows, os.path.join(args.out, "trajetoria.png"))
        print("\nMétricas:")
        for k, v in m.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

