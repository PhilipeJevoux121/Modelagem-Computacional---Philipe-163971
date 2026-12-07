# Reprodução (ordem de execução)
1. **Local ou Colab (sem GPU):** `python scripts/01_extrair_e_segmentar.py` → `python scripts/02_analise_era5_figuras.py` → `python scripts/03_superresolucao.py <caminho EDSR_x3.pb>` (opcional). Gera quadros, máscaras clássicas, QC, ERA5, SR.
2. **Colab (GPU T4): `notebooks/02_treino_yolo_colab.ipynb`** — treina o YOLO em dados externos, avalia, roda no vídeo. Baixa `saida_yolo.zip`; **suba ao GitHub**: `models/best.pt`, `models/pesos_info.json`, `results/metrics/yolo_*.csv`, `results/metrics/deteccoes_video_yolo.csv`, `results/metrics/manifesto_yolo.csv`, `results/config_yolo.json`, `results/yolo_args.yaml`, `results/figures/yolo_*.png`.
3. **Colab (GPU T4): `notebooks/01_sam2_atributos_era5_colab.ipynb`** — SAM 2 a partir das caixas do YOLO, folha de revisão, atributos, Δc, ERA5.
4. Preencher `results/metrics/revisao_visual.csv` (manual) e rodar as células finais.
Versões e sementes: `results/versoes*.json`, `requirements.txt`. Sementes: 7. O treino do YOLO usa `deterministic=True`, mas pode haver pequenas variações entre GPUs.
- Pesos EDSR ×3 (scripts/03): baixe `EDSR_x3.pb` de https://github.com/Saafke/EDSR_Tensorflow/tree/master/models e passe o caminho como argumento; requer `opencv-contrib-python`.
