import argparse
import csv
import json
import os
import time
from collections import deque

import cv2
import numpy as np

from detector import FaceDetector
from tracker import FaceTracker
from visualization import Visualizer, bbox_from_cxcywh


def parse_args():
    p = argparse.ArgumentParser(description="Opção 2 - Rastreamento de rosto com Kalman + enquadramento automático")
    p.add_argument("--source", default="0", help="Índice da webcam (ex: 0) ou caminho de vídeo")
    p.add_argument("--output", default="outputs/output_tracking.mp4", help="Vídeo de saída anotado")
    p.add_argument("--output-crop", default="outputs/output_autoframe.mp4", help="Vídeo de saída com enquadramento automático")
    p.add_argument("--csv", default="outputs/log.csv", help="CSV com histórico para análise")
    p.add_argument("--width", type=int, default=640, help="Largura de captura/saída")
    p.add_argument("--height", type=int, default=480, help="Altura de captura/saída")
    p.add_argument("--max-missing", type=int, default=30, help="Máx. quadros só com predição antes de reiniciar")
    p.add_argument("--gating-threshold", type=float, default=9.21, help="Limiar de gating (Mahalanobis d^2)")
    # Ruído de processo (Qd)
    p.add_argument("--q-pos", type=float, default=1.0, help="Ruído de processo - posição")
    p.add_argument("--q-vel", type=float, default=10.0, help="Ruído de processo - velocidade")
    p.add_argument("--q-size", type=float, default=1.0, help="Ruído de processo - tamanho")
    p.add_argument("--q-vsize", type=float, default=10.0, help="Ruído de processo - velocidade do tamanho")
    # Ruído de medição (Qm/R)
    p.add_argument("--r-pos", type=float, default=25.0, help="Ruído de medição - posição")
    p.add_argument("--r-size", type=float, default=25.0, help="Ruído de medição - tamanho")
    # Auto-framing
    p.add_argument("--crop-scale", type=float, default=2.2, help="Fator de zoom do recorte (maior = mais contexto)")
    p.add_argument("--smooth-crop", type=float, default=0.85, help="Suavização do recorte [0-1], maior = mais suave")
    p.add_argument("--no-show", action="store_true", help="Não abrir janelas (útil para processar vídeo offline)")
    p.add_argument("--save-raw", default=None, help="Salvar vídeo bruto capturado em caminho informado")
    return p.parse_args()


def open_source(source, width, height):
    if source.isdigit():
        # CAP_DSHOW melhora latência no Windows; em outros SO usa backend padrão
        if os.name == "nt":
            cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(int(source))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def make_writer(path, fps, width, height):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (width, height))


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def compute_crop_box(estimate, frame_w, frame_h, crop_scale, prev_box, smooth):
    """
    Calcula caixa de recorte centrada na estimativa do rosto.
    prev_box: caixa anterior para suavização temporal.
    smooth: 0..1 (quanto maior, mais suave/lerdo).
    """
    cx, cy, w, h = estimate[:4]
    # tamanho do recorte baseado no tamanho do rosto
    face_size = max(w, h, 60)
    crop_w = int(face_size * crop_scale)
    crop_h = int(face_size * crop_scale)
    # mantém proporção do frame
    aspect = frame_w / frame_h
    if crop_w / crop_h > aspect:
        crop_h = int(crop_w / aspect)
    else:
        crop_w = int(crop_h * aspect)
    # não maior que o frame
    crop_w = min(crop_w, frame_w)
    crop_h = min(crop_h, frame_h)

    x = int(cx - crop_w / 2)
    y = int(cy - crop_h / 2)
    x = clamp(x, 0, frame_w - crop_w)
    y = clamp(y, 0, frame_h - crop_h)

    new_box = np.array([x, y, crop_w, crop_h], dtype=float)
    if prev_box is None:
        return new_box
    # suavização exponencial para evitar tremor no recorte
    return smooth * prev_box + (1.0 - smooth) * new_box


def main():
    args = parse_args()
    cap = open_source(args.source, args.width, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a fonte: {args.source}")

    # FPS
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or np.isnan(fps):
        fps = 30.0

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Não foi possível ler o primeiro frame.")
    frame_h, frame_w = frame.shape[:2]

    detector = FaceDetector()
    tracker = FaceTracker(
        dt=1.0,
        max_missing=args.max_missing,
        gating_threshold=args.gating_threshold,
        q_pos=args.q_pos, q_vel=args.q_vel, q_size=args.q_size, q_vsize=args.q_vsize,
        r_pos=args.r_pos, r_size=args.r_size,
    )
    viz = Visualizer(trail_maxlen=150)

    out_writer = make_writer(args.output, fps, frame_w, frame_h)
    crop_writer = make_writer(args.output_crop, fps, frame_w, frame_h)
    raw_writer = make_writer(args.save_raw, fps, frame_w, frame_h) if args.save_raw else None

    csv_path = args.csv
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=[
        "frame", "time_s", "detected", "matched", "in_dark", "lost", "missing_count",
        "meas_cx", "meas_cy", "meas_w", "meas_h",
        "pred_cx", "pred_cy", "pred_w", "pred_h",
        "est_cx", "est_cy", "est_w", "est_h",
        "est_vx", "est_vy",
    ])
    csv_writer.writeheader()

    prev_crop_box = None
    frame_idx = 0
    t0 = time.time()
    fps_smooth = None
    last_tick = time.time()

    print("Controles: [q] sair | [r] resetar trilha | [s] screenshot | [c] alternar região de busca")
    print(f"Fonte: {args.source}  |  Saída: {args.output}")
    print(f"Parâmetros Qd: q_pos={args.q_pos} q_vel={args.q_vel}  |  Qm: r_pos={args.r_pos} r_size={args.r_size}")

    show_search_region = True

    try:
        while True:
            if frame_idx > 0:
                ret, frame = cap.read()
                if not ret:
                    break

            frame_idx += 1
            now = time.time()
            dt_real = now - last_tick
            last_tick = now
            inst_fps = 1.0 / dt_real if dt_real > 0 else 0.0
            fps_smooth = inst_fps if fps_smooth is None else (0.9 * fps_smooth + 0.1 * inst_fps)

            if raw_writer is not None:
                raw_writer.write(frame)

            # 1) DETECÇÃO
            detections = detector.detect(frame)

            # 2) TRACKING (predição + associação + correção)
            result = tracker.update(detections)

            # 3) VISUALIZAÇÃO
            search_region = tracker.get_search_region()
            annotated = viz.draw(frame, result, search_region=search_region,
                                 fps=fps_smooth, show_search_region=show_search_region)

            # 4) ENQUADRAMENTO AUTOMÁTICO (aplicação)
            crop_frame = frame.copy()
            estimate = result.get("estimate")
            if estimate is not None and not result.get("lost", False):
                prev_crop_box = compute_crop_box(estimate, frame_w, frame_h,
                                                 args.crop_scale, prev_crop_box, args.smooth_crop)
                x, y, cw, ch = [int(v) for v in prev_crop_box]
                crop = frame[y:y + ch, x:x + cw]
                if crop.size > 0:
                    crop_frame = cv2.resize(crop, (frame_w, frame_h))
                # desenha retângulo do crop no frame anotado
                cv2.rectangle(annotated, (x, y), (x + cw, y + ch), (255, 255, 0), 2)
                cv2.putText(annotated, "Auto-frame", (x, max(15, y - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            else:
                # sem estimativa: mostra frame inteiro
                cv2.putText(crop_frame, "Aguardando deteccao...", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

            # Monta visualização lado a lado (reduzida para caber na tela)
            combined = np.hstack([annotated, crop_frame])
            display = combined
            if combined.shape[1] > 1400:
                scale = 1400 / combined.shape[1]
                display = cv2.resize(combined, (int(combined.shape[1] * scale), int(combined.shape[0] * scale)))

            out_writer.write(annotated)
            crop_writer.write(crop_frame)

            # 5) LOG CSV
            def v(a, i):
                return float(a[i]) if a is not None else ""
            est_state = result.get("estimate_state")
            row = {
                "frame": frame_idx,
                "time_s": round(time.time() - t0, 4),
                "detected": len(detections),
                "matched": int(result.get("matched", False)),
                "in_dark": int(result.get("in_dark", False)),
                "lost": int(result.get("lost", False)),
                "missing_count": result.get("missing_count", 0),
                "meas_cx": v(result.get("measurement"), 0), "meas_cy": v(result.get("measurement"), 1),
                "meas_w": v(result.get("measurement"), 2), "meas_h": v(result.get("measurement"), 3),
                "pred_cx": v(result.get("prediction"), 0), "pred_cy": v(result.get("prediction"), 1),
                "pred_w": v(result.get("prediction"), 2), "pred_h": v(result.get("prediction"), 3),
                "est_cx": v(result.get("estimate"), 0), "est_cy": v(result.get("estimate"), 1),
                "est_w": v(result.get("estimate"), 2), "est_h": v(result.get("estimate"), 3),
                "est_vx": float(est_state[4]) if est_state is not None else "",
                "est_vy": float(est_state[5]) if est_state is not None else "",
            }
            csv_writer.writerow(row)

            if not args.no_show:
                cv2.imshow("Tracking (esq) | Auto-framing (dir)", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    viz.reset_trail()
                    print("Trilha visual resetada.")
                elif key == ord("s"):
                    os.makedirs("outputs", exist_ok=True)
                    shot = f"outputs/screenshot_{frame_idx:05d}.png"
                    cv2.imwrite(shot, annotated)
                    print(f"Screenshot salvo: {shot}")
                elif key == ord("c"):
                    show_search_region = not show_search_region
                    print(f"Região de busca: {'ON' if show_search_region else 'OFF'}")

    finally:
        cap.release()
        out_writer.release()
        crop_writer.release()
        if raw_writer is not None:
            raw_writer.release()
        csv_file.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass  # ambiente sem suporte a GUI (ex.: opencv headless)

    st = tracker.stats()
    print("\n=== Estatísticas ===")
    for k, v in st.items():
        print(f"  {k}: {v}")
    print(f"CSV salvo em: {csv_path}")
    print(f"Vídeo anotado salvo em: {args.output}")
    print(f"Vídeo auto-framing salvo em: {args.output_crop}")

    # Salva metadados da execução (útil para organizar experimentos/relatório)
    meta = {
        "source": args.source,
        "output": args.output,
        "output_crop": args.output_crop,
        "csv": args.csv,
        "width": frame_w,
        "height": frame_h,
        "fps": fps,
        "params": {
            "max_missing": args.max_missing,
            "gating_threshold": args.gating_threshold,
            "q_pos": args.q_pos, "q_vel": args.q_vel,
            "q_size": args.q_size, "q_vsize": args.q_vsize,
            "r_pos": args.r_pos, "r_size": args.r_size,
            "crop_scale": args.crop_scale, "smooth_crop": args.smooth_crop,
        },
        "stats": st,
    }
    meta_path = os.path.splitext(csv_path)[0] + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Metadados salvos em: {meta_path}")


if __name__ == "__main__":
    main()





