# Projeto Final — Modelagem Computacional
**Detecção, segmentação e análise temporal de uma pluma de usina de cana-de-açúcar, com comparação ao vento ERA5**

Autor: Philipe Costa Jevoux (RA 163971) · Instituição: UNIFESP · Disciplina: Modelagem Computacional

## 1. Introdução
Plumas de fumaça variam em forma, extensão, orientação, densidade aparente e contraste com o fundo. Este projeto aplica técnicas de visão computacional a um **vídeo real** de uma usina de cana-de-açúcar para segmentar a pluma, extrair atributos geométricos aparentes, medir deslocamentos entre quadros e verificar a compatibilidade com o vento do reanálise ERA5.

## 2. Objetivos
- Segmentar a pluma (SAM 2 com *prompts* de caixa/ponto; método clássico como linha de base).
- Extrair atributos geométricos (área, largura/altura, centroide, orientação, deslocamento em relação à fonte).
- Estimar o movimento da câmera (filmagem em mão) e reprovar quadros instáveis.
- Analisar deslocamentos aparentes entre quadros consecutivos.
- Integrar o ERA5 (u10, v10, t2m) e decompor o vento em relação ao azimute da câmera.
- Registrar limitações e reprodutibilidade.

## 3. Dados utilizados
**Vídeo (real).** Usina São Martinho, Pradópolis-SP; 06/11/2026, ~14:00 (UTC-3 = 17:00 UTC); Samsung Galaxy S22; 1920×1080, 29,97 fps, 23,5 s (704 quadros); câmera aproximadamente em (-21,3172; -48,1297), apontada a ≈ 96° (Leste). Gravado por familiar do autor (Ribeirão Preto), com autorização. Duas chaminés visíveis; a pluma da chaminé principal se mistura à da secundária. O vídeo é um único plano contínuo, sem cortes, com a câmera em mão (deslocamentos de até ~270 px).
**Quadros analisados:** 47 (2 por segundo) em `data/frames/` (regeráveis pelo script 01).
**Meteorologia (real).** ERA5 *single levels*, 06/11/2026, 12–22 UTC, grade 0,25°, caixa N -21,00 / W -48,50 / S -21,75 / E -47,75: `data/meteorologia/era5_pradopolis_2026-11-06.nc`.
**Incertezas de metadados:** posição "aproximada", azimute aproximado (sem bússola calibrada) e horário "~14:00" informados pelo autor do vídeo. O instante exato do 1º quadro é assumido como 14:00 local.

## 4. Metodologia
1. Extração de quadros (0,5 s) e metadados (`data/metadados.json`).
2. Movimento da câmera: ORB + RANSAC (similaridade) na metade inferior da imagem (árvores/construções); quadros com |deslocamento vertical| > 150 px ou área anômala são reprovados (controle de qualidade, `qc_ok`).
3. Segmentação **clássica** (linha de base): modelo robusto de céu em Lab + resíduo de cor com histerese + GrabCut; mantém componentes ligados às chaminés.
4. Segmentação **SAM 2** (Colab): caixa + ponto por quadro, derivados da máscara clássica — ver `notebooks/projeto_pluma_real.ipynb`.
5. Atributos geométricos (pixels; sem calibração): área, ocupação, largura, altura, razão, centroide, orientação do eixo (PCA), alongamento, deslocamento em relação à fonte.
6. Deslocamentos temporais: máscaras levadas ao quadro de referência; associação por IoU ≥ 0,3 e distância ≤ 100 px.
7. ERA5: interpolação bilinear (espaço) e linear (tempo); decomposição transversal/ao longo da visada.
8. YOLO (opcional, Colab): caixas das máscaras; divisão temporal em blocos.

## 5. Resultados (método clássico; SAM 2 e YOLO a executar no Colab)
**Controle de qualidade:** 44 de 47 quadros válidos; quadros 21–23 reprovados (inclinação brusca da câmera, de até 267 px; a máscara vaza para a neblina do horizonte). `results/figures/camera_movimento.png`.

**Segmentação.** A máscara captura bem o núcleo branco e denso da pluma e **subestima a fumaça fina e acinzentada** (baixo contraste com o céu) e as baforadas destacadas. Não há máscara manual de referência; portanto **não há IoU contra a verdade**. Exemplos: `results/figures/triptico_quadros.png`; vídeo: `results/demo_segmentacao_classica.mp4`.

**Atributos (44 quadros válidos, medianas):** área 92 500 px (4,5% da imagem); largura 789 px; altura 341 px; razão largura/altura 2,4; inclinação do eixo 4,7°; alongamento 3,2; centroide 352 px à direita e 123 px acima da chaminé principal (direção 17° acima da horizontal). Tabela completa: `results/metrics/caracterizacao_pluma.csv`; série temporal: `results/figures/atributos_tempo.png`.

**Deslocamentos temporais (câmera estabilizada).** 42 pares consecutivos válidos; 32 associados (IoU ≥ 0,3 e dist. ≤ 100 px); IoU mediano 0,62; deslocamento mediano do centroide 29 px por 0,5 s (≈ 58 px/s; percentil 90: 293 px/s, associado a fusões/separações da máscara). Esses deslocamentos são **movimento aparente da máscara**, não velocidade do vento. `results/figures/deslocamentos.png`.

## 6. Integração meteorológica (ERA5)
Ponto: (-21,3172; -48,1297) · instante: 06/11/2026 17:00 UTC (14:00 local).

| Variável | Resultado |
|---|---|
| Componente U (leste) | 1,18 m/s |
| Componente V (norte) | -0,41 m/s |
| Velocidade do vento (10 m) | 1,25 m/s (4,5 km/h) |
| Direção de destino | 109° (ESE) |
| Direção de origem | 289° (WNW) |
| Temperatura a 2 m | 33,5 °C |
| Componente transversal à câmera (az 96°) | +0,28 m/s (para a direita da imagem) |
| Componente ao longo da visada | +1,21 m/s (afastando-se da câmera) |

Na imagem, a pluma se desloca **para a direita** da chaminé (dx/largura ≈ 0,18; IQR 0,17–0,23): o **sentido** concorda com o sinal do vento transversal ERA5. Porém o ERA5 a 10 m (grade de ~25 km) prevê transporte quase **ao longo da visada**, o que deveria produzir pouco deslocamento lateral; a pluma observada se estende bem mais para o lado. Explicações possíveis, **não testadas**: vento na altura da pluma diferente do de 10 m (giro com a altitude), incerteza no azimute da câmera (com az = 76°, o transversal sobe para +0,68 m/s; `results/metrics/sensibilidade_azimute.csv`), perspectiva e empuxo térmico. Como o ERA5 é horário e o vídeo dura 23 s, há **um único instante** de vento: a comparação é qualitativa, sem estatística.

## 7. Estrutura do repositório
```
projeto_pluma_real/
|-- data/
|   |-- video/usina_sao_martinho_20261106.mp4
|   |-- meteorologia/era5_pradopolis_2026-11-06.nc
|   |-- metadados.json
|-- models/                  (best.pt do YOLO após rodar o notebook)
|-- notebooks/projeto_pluma_real.ipynb
|-- results/
|   |-- figures/  masks/  metrics/  demo_segmentacao_classica.mp4
|-- scripts/                 (01 extrair+segmentar, 02 análise+ERA5+figuras, make_notebook)
|-- src/pluma/               (era5_nc, segmentacao_real, atributos, viz, metrics)
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## 8. Reprodutibilidade
Local (sem GPU): `python scripts/01_extrair_e_segmentar.py && python scripts/02_analise_era5_figuras.py`. SAM 2 e YOLO: abrir `notebooks/projeto_pluma_real.ipynb` no Colab com GPU. Versões em `requirements.txt`. O leitor do ERA5 usa xarray quando disponível; caso contrário, um leitor mínimo de HDF5 específico para este tipo de arquivo.

## 9. Limitações
- SAM 2 e YOLO **ainda não executados** (resultados acima são do método clássico).
- Sem anotação manual: não há métricas de acurácia (IoU/Dice) nem de detecção (mAP). Recomenda-se anotar ~5–10 quadros.
- Um único vídeo, uma única câmera e um único instante meteorológico; qualquer divisão treino/teste é temporal e otimista.
- Atributos em pixels (sem calibração de câmera); metadados de posição, azimute e horário aproximados.
- Fumaça fina/acinzentada subestimada pelo método clássico.

## 10. Declaração de uso de ferramentas
Código e análise elaborados pelo autor com apoio de um assistente de IA (Claude, Anthropic) para a programação e a organização do repositório; o autor revisou e é responsável pelo conteúdo. *(Ajuste conforme a política da disciplina.)*

## 11. Conclusão
O fluxo completo — extração, estabilização, segmentação, atributos, deslocamentos e integração com o ERA5 — funcionou em um vídeo real de uma usina de cana. A pluma ocupa ~4,5% da imagem, é alongada (razão ≈ 2,4) e quase horizontal; o sentido do deslocamento lateral concorda com o ERA5, mas a magnitude exige cautela. Os próximos passos são executar SAM 2 e YOLO no Colab, anotar quadros de referência e testar outros azimutes/horários.

## 12. Referências
- SAM 2: https://github.com/facebookresearch/sam2 · Ultralytics YOLO: https://docs.ultralytics.com/
- Copernicus Climate Data Store (ERA5): https://cds.climate.copernicus.eu/ · Hersbach et al. (2023), ERA5 hourly data on single levels.
- OpenCV: https://opencv.org/
