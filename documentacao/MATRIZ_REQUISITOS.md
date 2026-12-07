# Matriz: requisitos do enunciado × estado do projeto
Legenda: ✅ feito e verificado localmente · 🟡 feito, mas depende de rodar no Colab / ação do autor · ❌ pendente
| Seção | Requisito | Estado | Evidência |
|---|---|---|---|
| 1 | Detectar a região da pluma | 🟡 | `02_treino_yolo_colab` (YOLO em dados externos) |
| 1 | Segmentar e estimar atributos (área, largura, altura, orientação, centroide) | ✅ clássico / 🟡 SAM 2 | `results/metrics/caracterizacao_pluma.csv`; `01_…` |
| 1 | Acompanhar posição e forma | ✅ | `deslocamentos_temporais.csv`, `figures/deslocamentos.png` |
| 1 | Associar a coordenadas, horários e ERA5 | ✅ | `data/metadados.json`, `dados_era5.csv` |
| 1 | Comparar evolução visual × vento | ✅ (qualitativo) | `resumo_era5.csv`, `sensibilidade_azimute.csv` |
| 1 | Avaliar desempenho e limites em cenários diferentes | 🟡 | YOLO: validação Pyro + IJmond (câmeras inéditas) + vídeo; SR; QC |
| 1 | Definir o que é "pluma" | ✅ | README §3; `GUIA_ANOTACAO.md` |
| 2 | Perguntas de pesquisa verificáveis | ✅ | README §2 |
| 2 | Avaliar em dados independentes, sem separar quadros parecidos | 🟡 | divisão por grupo + `checar_vazamento` no notebook 02 |
| 3.1 | Vídeo documentado (fonte, data, horário, local, câmera, resolução, condições) | ✅ (incerteza em metros: pendente do autor) | `dados/README.md`, `data/metadados.json` |
| 3.1 | Exemplos de estruturas parecidas que não são pluma | 🟡 | negativos do Pyro-SDIS (nuvens/neblina); taxa de falso alarme no notebook 02 |
| 3.1 | Validar o modelo com o vídeo capturado | 🟡 | `test_video` no notebook 02 (com anotação manual: ❌ pendente) |
| 3.2 | Metadados geográficos e temporais (UTC, fuso, incerteza) | ✅ | `data/metadados.json` |
| 4 | Divisão treino/validação/teste por sequência/local/data | 🟡 | `manifesto_yolo.csv` |
| 5 | Pré-processamento registrado; cópia dos originais | ✅ | README §4; vídeo original preservado; `SHA256SUMS.txt` |
| 5 | Super-resolução: original e ampliada vinculadas; com e sem SR; inspeção de artefatos | ✅ (método clássico + EDSR) | `results/metrics/superres_*.csv`, `figures/super_resolucao_*.png` |
| 6 | Treino YOLO com versão, imgsz, épocas, sementes, aumento | 🟡 | `config_yolo.json`, `yolo_args.yaml` |
| 6 | Examinar imagens com anotação e predição | 🟡 | `figures/yolo_video_anotacao_vs_predicao.png` |
| 7 | Caixas do YOLO como candidatas ao SAM; revisar máscaras | 🟡 | `01_…` seções 3–5; `revisao_visual.csv` |
| 7 | Atributos em pixels/proporções (sem calibração) | ✅ | `caracterizacao_pluma*.csv` |
| 8 | Δc, critérios de associação, períodos sem detecção | ✅ | `src/pluma/temporal.py`; coluna `motivo` |
| 8 | Distinguir deslocamento aparente × vento × trajetória prevista | ✅ | README §6 |
| 9 | ERA5: produto, variáveis, unidades, nível, resoluções, período, extração | ✅ | README §6 (tabela) |
| 9 | Convenções, sinais, unidades; perspectiva; superfície × níveis | ✅ | `src/pluma/era5_nc.py`; README §6 |
| 10 | Registro de experimentos, divisão, transformações, configuração, métricas, figuras, decisões | ✅ | `documentacao/ALTERACOES.md`, `results/` |
| 10 | Pesos e previsões com identificador de versão | 🟡 | `models/pesos_info.json` (SHA-256) |
| 10 | Código repete preparação, inferência e análise | ✅ | `scripts/`, `notebooks/`, `documentacao/REPRODUCAO.md` |
