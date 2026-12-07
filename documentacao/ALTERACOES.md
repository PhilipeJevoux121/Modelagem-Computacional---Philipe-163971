# Registro de decisões e alterações
| # | Decisão | Motivo |
|---|---|---|
| 1 | Vídeo único e real da usina (06/11/2026) como **teste independente** | O enunciado pede validar com o vídeo capturado; o treino não pode usar quadros dele (quadros vizinhos vazariam). |
| 2 | Primeira versão do notebook treinava o YOLO **no próprio vídeo** (blocos temporais) → **substituída** por treino em dados externos (`02_treino_yolo_colab`) | Violava a regra de não separar quadros parecidos entre treino e teste. |
| 3 | 2 quadros/s (47 quadros) | Movimento visível entre quadros sem redundância excessiva; JPEG qualidade 95; sem redimensionar. |
| 4 | Estabilização da câmera por ORB+RANSAC (similaridade) na metade inferior | Filmagem em mão (deslocamentos de até ~270 px); Δc só faz sentido no quadro de referência. |
| 5 | Quadros 21–23 **reprovados** (|dy| > 150 px) | A inclinação brusca faz o modelo de céu falhar e a máscara vazar para a neblina do horizonte. Registrado como `quadro_reprovado_qc`, sem interpolar. |
| 6 | Método clássico (modelo de céu + GrabCut) usado como linha de base e para gerar sugestões de caixas | Ambiente de desenvolvimento sem GPU; **não é referência de verdade**. |
| 7 | SAM 2 com prompt de caixa **do YOLO**; máscara tratada como proposta a revisar | Seção 7 do enunciado. |
| 8 | Revisão visual manual obrigatória (`revisao_visual.csv`); atributos só de máscaras aprovadas | "A partir de uma máscara validada, podem ser extraídos atributos". |
| 9 | Atributos em pixels/proporções; sem metros | Sem calibração da câmera. |
| 10 | Associação temporal: IoU ≥ 0,3 e distância ≤ 100 px; lacunas explícitas | Seção 8 do enunciado. |
| 11 | ERA5 interpolado (bilinear + linear no tempo) no ponto da câmera; comparação **qualitativa** (um único instante) | ERA5 é horário e grade de ~25 km; o vídeo dura 23 s. |
| 12 | Posição, azimute e horário aproximados informados pelo autor do vídeo; sensibilidade ao azimute (76°–116°) | Incerteza de geolocalização exigida pelo enunciado. |
| 13 | Super-resolução ×3 (EDSR via OpenCV, local) avaliada nos mesmos quadros com e sem SR | Seção 5; Real-ESRGAN pode ser adicionado no Colab. |
- 02_treino_yolo_colab: IJmond desativado por padrão (USAR_IJMOND=False); só Pyro-SDIS. Nova limitação registrada: diferença de domínio (floresta × chaminé).
- 01_sam2_atributos_era5_colab: REPO_URL corrigido; revisão das máscaras por listas (REJEITADAS/PARCIAIS/REVISADO) em vez de editar CSV; célula final baixa saida_sam2.zip.
- Rodada 2 do YOLO: IJmond ligado (USAR_IJMOND=True), kooks_2 dividida por clipe (80/20), teste em kooks_1 + hoogovens; avaliação separada por fonte; scale=0.6, 50 épocas. coco_para_yolo agora acha as imagens em test/images/ (ignora cropped/ e masks/). Rodada 1 (só Pyro) preservada em results/run1_pyro_only/.
- Rodada 2 do YOLO executada (Pyro+IJmond): 0/44 quadros do vídeo detectados (README §7). Novo notebook 03 (diagnóstico de escala via imgsz, exploratório). Notebook 01 aceita deteccoes_video_yolo_multiescala.csv se o padrão não tiver detecções. Observação: a amostra do Pyro-SDIS (streaming, semente 7) não foi idêntica entre as rodadas (110 de 1 025 arquivos em comum); vale o manifesto de cada rodada.
- Notebook 03 executado: nenhum imgsz (960..160) detectou a pluma (conf>=0,25 em 0/44; conf máx. mediana 0,01-0,03). Hipótese de escala de inferência não confirmada; não gerou deteccoes_video_yolo_multiescala.csv, então o notebook 01 usa caixas do método clássico.
