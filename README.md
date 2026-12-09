# Rastreamento de Rosto com Webcam e Enquadramento Automático (Filtro de Kalman)

Trabalho final da disciplina de Visão Computacional (UFPI/CCN/BCC, 2026.2) — Opção 2.

## Descrição
Este projeto implementa um sistema de rastreamento de rosto em vídeo usando detecção facial com Haar Cascade e um Filtro de Kalman implementado manualmente. O sistema estima posição e tamanho da face ao longo do tempo, mantém a predição quando a detecção falha e gera uma aplicação de enquadramento automático.

## Funcionalidades
- Detecção de faces com Haar Cascade (OpenCV).
- Filtro de Kalman manual com etapas de predição e correção.
- Modelo de velocidade constante com estado `[cx, cy, w, h, vx, vy, vw, vh]`.
- Gating por distância de Mahalanobis e associação por vizinho mais próximo.
- Modo "no escuro" (somente predição) quando não há medição válida.
- Reinicialização da trilha após limite de frames sem detecção.
- Visualização com medição, predição, estimativa, trajetória e região de busca.
- Enquadramento automático baseado na estimativa filtrada.
- Geração de logs CSV e metadados da execução.
- Scripts de validação e experimentos (comparação de Qd e métricas).

## Estrutura
```text
face_tracking_kalman/
  src/
    kalman.py            # Filtro de Kalman manual (D, M, Qd, R)
    detector.py          # Detecção de faces (Haar)
    tracker.py           # Associação/gating e ciclo de vida da trilha
    visualization.py     # Sobreposições e visualização
    main.py              # Aplicação principal (webcam/vídeo + auto-framing)
    validate_kalman.py   # Validação contra cv2.KalmanFilter
    experiments.py       # Experimentos e gráficos
    annotate_gt.py       # Marcação de ground truth
  requirements.txt
  README.md
```

## Requisitos
- Python 3.10+
- OpenCV (`opencv-python`)
- NumPy
- Matplotlib

Instalação:
```bash
pip install -r requirements.txt
```

## Execução

### Webcam em tempo real
```bash
python src/main.py --source 0
```

### Processar vídeo
```bash
python src/main.py --source videos/video.mp4 --output outputs/tracking.mp4 --output-crop outputs/autoframe.mp4 --csv outputs/log.csv --no-show
```

### Validação do Kalman
```bash
python src/validate_kalman.py
```

### Experimentos (comparação de Qd)
```bash
python src/experiments.py --video videos/video.mp4 --out outputs/exp_qd --compare-qd
```

## Controles
- `q`: sair
- `r`: resetar trilha visual
- `s`: salvar screenshot
- `c`: mostrar/ocultar região de busca
