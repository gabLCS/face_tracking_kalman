# Rastreamento de Rosto com Webcam (Filtro de Kalman) — Opção 2

Parte de implementação (Gabriel Leonardo Cunha Santos) do trabalho final da disciplina de Visão Computacional (UFPI/CCN/BCC, 2026.2).

Esta parte contém o núcleo da aplicação:
- detector de faces (Haar Cascade);
- filtro de Kalman implementado manualmente (predição/correção);
- lógica de rastreamento (gating por Mahalanobis, modo "no escuro", reinicialização);
- visualização e aplicação de enquadramento automático;
- script de validação do Kalman manual contra `cv2.KalmanFilter`.

> Os arquivos de experimentos/análise e os materiais de relatório foram organizados separadamente pela dupla.

## Estrutura
```text
face_tracking_kalman_gabriel/
  src/
    kalman.py            # Filtro de Kalman manual (D, M, Qd, R)
    detector.py          # Detecção de faces (Haar)
    tracker.py           # Associação/gating e ciclo de vida da trilha
    visualization.py     # Sobreposições (medição/predição/estimativa)
    main.py              # App principal (webcam/vídeo + auto-framing)
    validate_kalman.py   # Validação contra cv2.KalmanFilter
  requirements.txt
  README.md
```

## Requisitos
- Python 3.10+
- OpenCV com suporte a GUI (`opencv-python`)

## Instalação
```bash
pip install -r requirements.txt
```

## Execução
Webcam em tempo real:
```bash
python src/main.py --source 0
```

Processar um vídeo (offline):
```bash
python src/main.py --source caminho\video.mp4 --output outputs/tracking.mp4 --output-crop outputs/autoframe.mp4 --csv outputs/log.csv --no-show
```

Validação do Kalman manual:
```bash
python src/validate_kalman.py
```

## Controles (modo janela)
- `q`: sair
- `r`: resetar trilha visual
- `s`: salvar screenshot
- `c`: mostrar/ocultar região de busca
