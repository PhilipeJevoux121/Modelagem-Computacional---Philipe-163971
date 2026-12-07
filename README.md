# Projeto Final — Modelagem Computacional
**Detecção, segmentação e análise temporal de uma pluma de usina de cana-de-açúcar, com comparação ao vento ERA5**

Autor: Philipe Costa Jevoux (RA 163971) · UNIFESP · Disciplina: Modelagem Computacional (Profa. Raquel Lobosco)

> **Estado atual (honesto).** Executados e verificados: extração de quadros, estabilização da câmera, controle de qualidade, segmentação clássica, atributos, Δc, ERA5, super-resolução. **Preparados, mas ainda não executados no Colab (GPU): treino/validação do YOLO em dados externos e SAM 2.** Sem anotação manual do vídeo, ainda não há métricas de acurácia (IoU/mAP) contra verdade de campo.

## 1. Introdução e objetivo
Plumas variam em forma, extensão, orientação, densidade aparente e contraste. O projeto monta um fluxo reprodutível — detecção (YOLO) → segmentação (SAM 2) → atributos → deslocamento aparente → comparação com o vento ERA5 — e o aplica a um **vídeo real** de usina de cana (São Martinho, Pradópolis-SP), deixando explícitas as incertezas de resolução, geolocalização e escala meteorológica.

## 2. Perguntas de pesquisa (verificáveis com os dados)
| # | Pergunta | Como é respondida | Estado |
|---|---|---|---|
| P1 | O detector identifica a pluma do vídeo, treinado só em outras câmeras? Há confusão com nuvens/neblina? | `02_treino_yolo_colab`: validação externa (câmeras Pyro-SDIS não vistas no treino), teste no vídeo, taxa de falso alarme em negativos | a executar |
| P2 | A segmentação representa de forma consistente a forma visível? | máscara do SAM 2 × clássica (consistência) e **revisão visual** (aprovada/parcial/rejeitada); IoU contra máscaras manuais, se houver | parcial |
| P3 | Como área, orientação e centroide variam entre quadros consecutivos? | `caracterizacao_pluma.csv`, `deslocamentos_temporais.csv` | **respondida (clássico)**: área 4,5% (mediana), inclinação ~5°, Δc mediano 29 px/0,5 s |
| P4 | O sentido do deslocamento na imagem é compatível com o vento do ERA5? | decomposição do ERA5 em relação ao azimute + sensibilidade | **respondida (qualitativa)**: sinal concorda; magnitude não |
| P5 | A super-resolução melhora a detecção/segmentação sem criar erros? | `scripts/03_superresolucao.py`, mesmas imagens com e sem SR | **respondida (só segmentação clássica)**, ver §5 |

**Definição de "pluma" (adotada):** toda a fumaça/vapor visível que sai das duas chaminés e forma um corpo contínuo, do topo das chaminés até onde ainda se distingue do céu. **Fora:** fumaça de outras fontes ao fundo, nuvens e neblina do horizonte. Baforadas destacadas só entram se ainda estiverem ligadas à pluma. A pluma é branca/acinzentada (vapor condensado + fumaça), de baixo contraste em partes.

## 3. Dados e metadados (detalhes em [`dados/README.md`](dados/README.md))
- **Vídeo (real):** Usina São Martinho, Pradópolis-SP; 06/11/2026, ~14:00 locais (UTC-3) = 17:00 UTC; Samsung Galaxy S22; 1920×1080, 29,97 fps, 23,5 s; mão livre; céu encoberto. Gravado por um familiar do autor (autorização de uso: *a confirmar*). Câmera ≈ (-21,3172; -48,1297), azimute ≈ 96° (Leste), **ambos aproximados**. 47 quadros (2/s).
- **Treino/validação do YOLO (externos):** Pyro-SDIS v2.0 (Apache-2.0), dividido **por parceiro/câmera**; **teste independente:** o vídeo inteiro da usina. O IJmond (fumaça industrial, CC BY 4.0) é opcional no notebook (`USAR_IJMOND`) e **não foi usado nesta versão**.
- **ERA5 (real):** *single levels*, 06/11/2026 12–22 UTC.
- **Exemplos que não são pluma:** negativos do Pyro-SDIS (nuvens, neblina, falsos alarmes).

## 4. Pré-processamento (registro)
| Etapa | Transformação |
|---|---|
| Original | `data/video/*.mp4` preservado (SHA-256 em `SHA256SUMS.txt`) |
| Quadros | 1 a cada 0,5 s por *seek* em OpenCV; JPEG qualidade 95; **sem** redimensionar/normalizar |
| Alinhamento | ORB + RANSAC (similaridade) entre quadros consecutivos, metade inferior; matrizes em `results/metrics/camera_M.npy` |
| Controle de qualidade | reprova \|dy\| > 150 px ou área anômala (quadros 21–23) |
| YOLO | *letterbox* para 960 px (Ultralytics); aumento de dados em `results/config_yolo.json` |
| Segmentação clássica | modelo de céu em Lab a 1/4 de resolução; GrabCut a 1/2 |
| Super-resolução | degradação ×3 (INTER_AREA) → ampliação; originais e ampliadas vinculadas por quadro |

## 5. Metodologia e resultados
**Segmentação e atributos (método clássico; SAM 2 a executar).** Máscaras via modelo robusto de céu + histerese + GrabCut. Captam o núcleo branco/denso; **subestimam a fumaça fina e acinzentada**. Atributos em pixels/proporções (sem calibração), 44 quadros válidos, medianas: área 92 500 px (4,5% da imagem), largura 789 px, altura 341 px, razão 2,4, inclinação do eixo 4,7°, alongamento 3,2, centroide 352 px à direita e 123 px acima da chaminé principal. [`caracterizacao_pluma.csv`](results/metrics/caracterizacao_pluma.csv) · ![](results/figures/triptico_quadros.png)

**Controle de qualidade.** 44/47 quadros válidos; 21–23 reprovados (inclinação brusca da câmera). ![](results/figures/camera_movimento.png)

**Super-resolução (×3, 15 quadros válidos, mesmas imagens com e sem SR; referência = máscara clássica no quadro original).**
| Variante | IoU da máscara vs original | área relativa | erro mediano \|dx\| (px) | erro mediano incl. (°) | PSNR (dB) | SSIM | nitidez de borda |
|---|---|---|---|---|---|---|---|
| original (referência) | 1.000 | 1.00 | 0.0 | 0.00 | — | 1.000 | 14.28 |
| baixa res. (pixels repetidos, sem SR) | 0.898 | 0.98 | 6.9 | 0.84 | 42.6 | 0.984 | 49.77 |
| bilinear | 0.929 | 0.99 | 3.2 | 0.88 | 44.8 | 0.989 | 4.49 |
| bicúbica | 0.934 | 1.00 | 2.6 | 0.67 | 46.6 | 0.991 | 3.81 |
| Lanczos | 0.948 | 1.00 | 3.3 | 0.37 | 46.8 | 0.991 | 3.62 |
| EDSR ×3 (rede neural) | 0.908 | 0.99 | 8.1 | 1.15 | 47.1 | 0.991 | 4.11 |

(15 quadros válidos, 1 a cada 3; [`superres_resumo.csv`](results/metrics/superres_resumo.csv), [`superres_por_quadro.csv`](results/metrics/superres_por_quadro.csv).) **Cuidado na leitura:** a referência é a máscara clássica no quadro original, não uma verdade de campo; logo o IoU mede a *consistência* do resultado ao degradar e restaurar a imagem, não a acurácia. A degradação ×3 foi simulada a partir do próprio quadro. Ficam por testar: SR sobre uma gravação realmente em baixa resolução e o efeito no YOLO/SAM 2.

![](results/figures/super_resolucao_recortes.png) ![](results/figures/super_resolucao_metricas.png)

**Leitura (limitada).** (i) Em PSNR/SSIM a EDSR é a que mais se aproxima do original (47,1 dB), mas, na **máscara**, é a pior das ampliações com interpolação: IoU 0,91 e erro mediano de |dx| de 8,1 px, contra 0,95 e 3,3 px da Lanczos; (ii) todas as diferenças são pequenas frente ao tamanho da pluma (centenas de px), e a máscara clássica foi calibrada no original, o que favorece a referência; (iii) a nitidez de borda das versões ampliadas (3,6–4,5) fica bem abaixo da do original (14,3): a degradação ×3 perde detalhe que nenhum método recupera por completo, e a EDSR recupera só um pouco mais (4,1 contra 3,6–3,8 de bicúbica/Lanczos); a coluna "baixa res." tem valor alto (49,8) só por causa das bordas de bloco, então **não** indica nitidez real; (iv) como conclusão provisória, **neste quadro e com este segmentador, a super-resolução não melhorou a máscara** e a EDSR pode deslocar bordas (aparência de detalhe que não existia). Isso precisa ser reavaliado com o YOLO/SAM 2 e com máscaras manuais.


**Análise temporal.** Δc_t = c_{t+1} − c_t, em pixels, com as máscaras levadas ao quadro de referência (câmera estabilizada). Associação por IoU ≥ 0,3 e distância ≤ 100 px; pares sem máscara válida ficam como lacuna (`motivo`). 42 pares válidos, 32 associados, IoU mediano 0,62, |Δc| mediano 29 px por 0,5 s (≈ 58 px/s; p90 293 px/s por fusões/separações da máscara). ![](results/figures/deslocamentos.png)

**Três conceitos distintos (seção 8 do enunciado).** (i) *Deslocamento aparente* = Δc medido na imagem, em pixels; (ii) *vento* = dado do ERA5 (grade de ~25 km, 10 m); (iii) *trajetória prevista* = exigiria modelo físico, condições iniciais e validação — **não é feita aqui**. Δc não é velocidade do vento.

## 6. Integração com o ERA5
| Item | Valor |
|---|---|
| Produto | ERA5 hourly data on single levels (DOI 10.24381/cds.adbb2d47) |
| Variáveis / unidades | u10, v10 (m/s; u>0 leste, v>0 norte); t2m (K → °C) |
| Nível | superfície, 10 m (vento) e 2 m (temperatura) |
| Resolução | 0,25° (~25 km); horária |
| Período e área | 06/11/2026, 12:00–22:00 UTC; N -21,00 · W -48,50 · S -21,75 · E -47,75 (4×4 pontos) |
| Extração | formulário do CDS (NetCDF, não arquivado), arquivo em `data/meteorologia/` |
| Associação | interpolação **bilinear** (espaço) e **linear** (tempo) no ponto da câmera; horários em UTC (local = UTC−3) |
| Convenções | direção "para onde vai" = (90° − atan2(v,u)) mod 360°; "de onde vem" = +180°; transversal = u·cos(az) − v·sin(az) (+ = direita da imagem); ao longo = u·sin(az) + v·cos(az) |

Resultado às 17:00 UTC (14:00 local): u = 1,18, v = −0,41 m/s; **1,25 m/s (4,5 km/h)** para 109° (ESE), de 289° (WNW); t2m 33,5 °C; **transversal +0,28 m/s**, ao longo da visada +1,21 m/s (afastando-se). Na imagem a pluma se desloca para a **direita** (dx/largura ≈ 0,18): o **sentido** é compatível, mas o ERA5 prevê transporte quase ao longo da visada, e a pluma se estende bem mais para o lado. Hipóteses **não testadas**: vento na altura da pluma ≠ vento a 10 m; azimute impreciso (com 76° o transversal sobe a +0,68 m/s; [`sensibilidade_azimute.csv`](results/metrics/sensibilidade_azimute.csv)); perspectiva; empuxo térmico. Há **um único instante** de vento (vídeo de 23 s): comparação qualitativa; compatibilidade de direção é evidência de associação possível, **não prova causal**. ![](results/figures/era5_vento.png)

## 7. Treinamento do YOLO e validação (a executar)
`notebooks/02_treino_yolo_colab.ipynb`: YOLO11n, 960 px, 40 épocas, semente 7, aumento registrado; **treino/validação em imagens externas (por câmera)**; teste no vídeo próprio (IJmond opcional, desligado); figura com anotação × predição; taxa de falsos alarmes em negativos; pesos em `models/best.pt`. Guia de anotação manual: [`documentacao/GUIA_ANOTACAO.md`](documentacao/GUIA_ANOTACAO.md).

## 8. Estrutura do repositório
```
projeto_pluma_real/
|-- anotacoes/ (yolo/ = manuais · sugestao_automatica/)
|-- data/ (video/ · frames/ · meteorologia/ · metadados.json)
|-- dados/README.md          (fontes e licenças)
|-- documentacao/            (MATRIZ_REQUISITOS · REPRODUCAO · ALTERACOES · GUIA_ANOTACAO)
|-- models/ (best.pt após o treino · README.md)
|-- notebooks/ (01_sam2_atributos_era5_colab · 02_treino_yolo_colab)
|-- results/ (figures/ · masks/ · metrics/)
|-- scripts/ (01 extrair+segmentar · 02 análise+ERA5 · 03 super-resolução · geradores dos notebooks)
|-- src/pluma/ (era5_nc · segmentacao_real · atributos · temporal · superres · dados_yolo · viz · metrics)
|-- requirements.txt · SHA256SUMS.txt · .gitignore · README.md
```

## 9. Reprodutibilidade
Ordem e comandos em [`documentacao/REPRODUCAO.md`](documentacao/REPRODUCAO.md); decisões em [`documentacao/ALTERACOES.md`](documentacao/ALTERACOES.md); requisitos × evidências em [`documentacao/MATRIZ_REQUISITOS.md`](documentacao/MATRIZ_REQUISITOS.md). Sementes: 7. Versões: `requirements.txt` e `results/versoes*.json`.

## 10. Limitações
- O Pyro-SDIS é de fumaça **florestal** (câmeras de torre); o vídeo é de **chaminé industrial** (vapor branco): há diferença de domínio e o desempenho no vídeo pode ser baixo. Sem fumaça industrial no treino, a única avaliação nesse domínio é o vídeo próprio.
- YOLO e SAM 2 ainda não executados; resultados de segmentação são do método clássico (linha de base).
- Um único vídeo, câmera e instante meteorológico; sem anotação manual não há acurácia real.
- Atributos em pixels (sem calibração); posição, azimute e horário aproximados; incerteza da localização ainda a informar.
- Fumaça fina/acinzentada subestimada; super-resolução avaliada só com a segmentação clássica.

## 11. Declaração de uso de ferramentas
Código e análise elaborados pelo autor com apoio de um assistente de IA (Claude, Anthropic) na programação e organização; o autor revisa e responde pelo conteúdo. *(Ajuste conforme a política da disciplina.)*

## 12. Referências
Hersbach et al. (2023), ERA5 hourly data on single levels (C3S/ECMWF) · Ravi et al., SAM 2 (Meta AI) · Ultralytics YOLO · Hsu & Touska (2026), IJmond Industrial Smoke Segmentation Dataset, arXiv:2603.23754 · Pyronear, Pyro-SDIS · Bradski, OpenCV.
