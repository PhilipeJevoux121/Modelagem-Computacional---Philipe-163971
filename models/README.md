# Modelo (YOLO)
`best.pt` é gerado pelo notebook `notebooks/02_treino_yolo_colab.ipynb` e registrado em `pesos_info.json` (SHA-256, versões, configuração).
Configuração padrão: YOLO11n (Ultralytics), imgsz 960, 40 épocas (parada antecipada com paciência 12), lote 16, semente 7, `deterministic=True`; aumento de dados: mosaic 0,5; fliplr 0,5; flipud 0; mixup 0; degrees 0; translate 0,1; scale 0,3; HSV (0,015 / 0,5 / 0,3). Todos os valores finais ficam em `results/config_yolo.json` e `results/yolo_args.yaml`.
Treino em dados **externos** (Pyro-SDIS + IJmond; rodada 1, só Pyro, em `results/run1_pyro_only/`); o vídeo próprio é só teste. Carregue apenas pesos que você mesmo gerou (checkpoints PyTorch podem executar código).
