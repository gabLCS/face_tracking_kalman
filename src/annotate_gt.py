"""
Ferramenta simples para marcar ground truth (referência) em alguns quadros.
Requisito: "erro médio em relação a uma referência marcada à mão em alguns quadros".

Uso:
  python src/annotate_gt.py --video videos/meu_video.mp4 --out outputs/ground_truth.csv

Controles:
  - Clique esquerdo: marca o centro do rosto no frame atual
  - n: próximo frame
  - p: frame anterior
  - s: pular 10 frames
  - d: apagar marca do frame atual
  - q: salvar e sair
"""

import argparse
import csv
import os
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs/ground_truth.csv")
    ap.add_argument("--every", type=int, default=10, help="Sugestão: anotar a cada N frames (mostra aviso)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir: {args.video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_cache = {}

    def get_frame(idx):
        if idx in frames_cache:
            return frames_cache[idx].copy()
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, f = cap.read()
        if not ret:
            return None
        frames_cache[idx] = f
        return f.copy()

    annotations = {}  # frame_idx(1-based) -> (cx, cy)
    # carrega existente se houver
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                annotations[int(row["frame"])] = (float(row["cx"]), float(row["cy"]))
        print(f"Carregadas {len(annotations)} anotações existentes.")

    state = {"idx": 0}  # 0-based index

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            annotations[state["idx"] + 1] = (float(x), float(y))
            print(f"Frame {state['idx']+1}: marcado ({x}, {y})")

    cv2.namedWindow("Anotar GT")
    cv2.setMouseCallback("Anotar GT", on_mouse)

    print("Clique para marcar centro do rosto. [n] prox [p] ant [s] +10 [d] apaga [q] salvar/sair")
    while True:
        frame = get_frame(state["idx"])
        if frame is None:
            print("Fim do vídeo.")
            state["idx"] = max(0, state["idx"] - 1)
            frame = get_frame(state["idx"])
        disp = frame.copy()
        f1 = state["idx"] + 1
        cv2.putText(disp, f"Frame {f1}/{total}  |  anotados: {len(annotations)}  |  sugestao: a cada {args.every}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(disp, "[click]=marcar [n]=prox [p]=ant [s]=+10 [d]=apagar [q]=salvar",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if f1 in annotations:
            cx, cy = annotations[f1]
            cv2.drawMarker(disp, (int(cx), int(cy)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(disp, f"GT: ({cx:.0f},{cy:.0f})", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if f1 % args.every == 0 and f1 not in annotations:
            cv2.putText(disp, "SUGESTAO: anotar este frame", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Anotar GT", disp)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("n"):
            state["idx"] = min(total - 1, state["idx"] + 1)
        elif key == ord("p"):
            state["idx"] = max(0, state["idx"] - 1)
        elif key == ord("s"):
            state["idx"] = min(total - 1, state["idx"] + 10)
        elif key == ord("d"):
            annotations.pop(f1, None)
            print(f"Frame {f1}: anotação removida")

    cap.release()
    cv2.destroyAllWindows()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "cx", "cy"])
        w.writeheader()
        for frame_idx in sorted(annotations.keys()):
            cx, cy = annotations[frame_idx]
            w.writerow({"frame": frame_idx, "cx": cx, "cy": cy})
    print(f"Salvo {len(annotations)} pontos em {args.out}")


if __name__ == "__main__":
    main()
