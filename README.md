# Detecção, segmentação e análise temporal de uma pluma de usina de cana-de-açúcar com dados ERA5

**Philipe Costa Jevoux** (RA 163971) · UNIFESP · Modelagem Computacional · Profa. Raquel Lobosco · dezembro de 2026

Projeto final: detecção, segmentação e análise temporal de uma pluma de fumaça em vídeo real, com comparação com o vento do ERA5.

Vídeo resumo: https://youtu.be/mXburlS06MY

## Sumário

- [1. Introdução e objetivo](#1-introdução-e-objetivo)
- [2. Perguntas de pesquisa e respostas](#2-perguntas-de-pesquisa-e-respostas)
- [3. Dados e metadados](#3-dados-e-metadados)
- [4. Pré-processamento e controle de qualidade](#4-pré-processamento-e-controle-de-qualidade)
- [5. Segmentação e atributos da pluma](#5-segmentação-e-atributos-da-pluma)
- [6. Análise temporal: deslocamento aparente](#6-análise-temporal-deslocamento-aparente)
- [7. Integração com o ERA5](#7-integração-com-o-era5)
- [8. Detecção com YOLO](#8-detecção-com-yolo)
- [9. Super-resolução](#9-super-resolução)
- [10. O que se pode concluir](#10-o-que-se-pode-concluir)
- [11. Limitações e próximos passos](#11-limitações-e-próximos-passos)
- [12. Reprodutibilidade](#12-reprodutibilidade)
- [Referências](#referências)

## 1. Introdução e objetivo

Montei e executei um fluxo reprodutível para caracterizar uma pluma de usina de cana-de-açúcar em vídeo real: detecção com YOLO, segmentação com SAM 2, atributos geométricos, deslocamento aparente entre quadros e comparação com o vento do ERA5. O vídeo é da Usina São Martinho (Pradópolis-SP), gravado por meu tio em 06/11/2026, por volta das 14h, com um Samsung Galaxy S22.

Os resultados mais sólidos são a caracterização geométrica e temporal da pluma e a comparação qualitativa com o ERA5. O resultado mais instrutivo é negativo: o detector YOLO, treinado com fumaça de outras câmeras, não encontrou a pluma do meu vídeo em nenhum quadro. Registro aqui o que fiz, o que medi, o que isso permite concluir e o que não permite.

## 2. Perguntas de pesquisa e respostas

Formuladas cinco perguntas que os dados permitem verificar. A tabela resume a resposta de cada uma; os detalhes estão nas seções seguintes.

| # | Pergunta | Resposta | Seção |
| --- | --- | --- | --- |
| P1 | Um detector treinado só em outras câmeras identifica a pluma do meu vídeo? | **Não.** 0 de 44 quadros com detecção (confiança ≥ 0,25), em duas rodadas e em oito resoluções de entrada. O mesmo modelo acerta fumaça industrial de câmeras inéditas (mAP50 0,59). | 8 |
| P2 | A segmentação representa de forma consistente a forma visível da pluma? | **Em parte.** O SAM 2 segue bem o corpo denso (29 de 44 máscaras aprovadas), mas perde o ramo cinza e fino em 15 quadros. | 5 |
| P3 | Como área, orientação e centroide variam entre quadros? | Área de 7,4% da imagem, razão largura/altura 2,4, eixo quase horizontal (4°), centroide 441 px à direita da chaminé (medianas SAM 2). | 5 |
| P4 | O sentido do deslocamento na imagem é compatível com o vento do ERA5? | **Sim no sinal, frágil.** O ERA5 dá componente transversal +0,28 m/s (para a direita), mas o sinal inverte com \~12° de erro no azimute. | 7 |
| P5 | A super-resolução melhora a segmentação sem criar erros? | **Não neste teste.** Nenhuma ampliação superou a interpolação Lanczos na consistência da máscara. | 9 |

## 3. Dados e metadados

Trabalhei com um vídeo próprio, um arquivo meteorológico real e dois conjuntos externos de fumaça para o treino do detector. O vídeo nunca entra no treino.

| Fonte | O que é | Uso |
| --- | --- | --- |
| Vídeo da usina | Usina São Martinho, Pradópolis-SP; 06/11/2026, \~14:00 locais (UTC-3) = 17:00 UTC; Samsung Galaxy S22; 1920×1080, 29,97 fps, 23,5 s; mão livre; céu encoberto. Duas chaminés visíveis. | Teste do detector, segmentação, atributos, análise temporal |
| Câmera | Posição ≈ (-21,3172; -48,1297); azimute ≈ 96° (Leste). Ambos aproximados, informados por quem gravou; sem bússola calibrada. | Decomposição do vento |
| ERA5 | *Hourly data on single levels*, u10, v10 (m/s) e t2m; 06/11/2026, 12–22 UTC; grade de 0,25°; área N -21,00 · W -48,50 · S -21,75 · E -47,75 | Vento no instante do vídeo |
| Pyro-SDIS v2.0 | Fumaça florestal de câmeras de torre, com negativos (nuvens, neblina). Apache-2.0. Amostra de 1 025 imagens por rodada. | Treino e validação do YOLO |
| IJmond | Fumaça industrial de três câmeras fixas (`kooks_1`, `kooks_2`, `hoogovens_6_7`); 900 imagens 1920×1080, 1 209 polígonos. CC BY 4.0. | `kooks_2`: treino e validação; as outras duas: teste |

Do vídeo, extraí 47 quadros (2 por segundo). O horário do primeiro quadro é assumido (14:00 locais), e a posição e o azimute têm incerteza que não consegui medir. Por isso trato a comparação com o ERA5 como qualitativa.

## 4. Pré-processamento e controle de qualidade

Preservei o vídeo original e não redimensionei nem normalizei os quadros. Como a câmera estava na mão, estabilizei cada quadro antes de comparar posições, e descartei os quadros em que a estabilização não é confiável.

1. **Extração:** 1 quadro a cada 0,5 s, por busca direta no vídeo, em JPEG com qualidade 95.
2. **Estabilização:** correspondência de pontos ORB entre quadros consecutivos, usando só a metade inferior da imagem (terreno fixo), e ajuste de similaridade com RANSAC. Encadeei as transformações até o quadro 0, que serve de referência.
3. **Controle de qualidade:** rejeito quadros em que o deslocamento vertical da câmera passa de 150 px. Foram reprovados os quadros 21, 22 e 23, em que a câmera inclinou bruscamente; restam **44 de 47 quadros válidos**.
4. **Referências geométricas:** marquei as duas chaminés (pontos de origem) em (586, 706) e (926, 786) e o horizonte em y = 842, no quadro de referência.

![Movimento estimado da câmera e qualidade do alinhamento](results/figures/camera_movimento.png)

*Figura 1 — À esquerda, deslocamento da câmera (dx, dy) em relação ao quadro 0; a faixa vermelha marca os quadros 21 a 23, reprovados no controle de qualidade (|dy| > 150 px). À direita, inliers do ORB/RANSAC por quadro: permanecem em torno de 500 a 600 nos quadros aceitos.*

## 5. Segmentação e atributos da pluma

A segmentação final é a do SAM 2, mas ela partiu de caixas do método clássico, não do YOLO, porque o detector não achou a pluma (seção 8). Isso significa que o fluxo “detecção → segmentação” não funcionou de ponta a ponta neste vídeo.

**Método clássico (linha de base).** Ajusto um modelo de céu por polinômio 2D no espaço Lab, calculo o resíduo de cada pixel, aplico limiar com histerese, refino com GrabCut e mantenho só as regiões conectadas às chaminés. Ele capta o núcleo branco e denso e subestima a fumaça fina e acinzentada.

**SAM 2.** Usei o `sam2.1_hiera_large` com uma caixa por quadro (envoltória da máscara clássica com 4% de folga) e uma máscara por caixa. A confiança do modelo tem média 0,85 (mínimo 0,72, máximo 0,95), e o IoU com a máscara clássica tem mediana 0,57.

**Revisão visual.** Olhei as 44 máscaras uma a uma: **29 aprovadas, 15 parciais, nenhuma rejeitada**. As parciais (quadros 19, 24 a 36 e 40) cobrem o corpo denso, mas omitem o ramo cinza e fino abaixo ou à direita da pluma; nos quadros 30 a 32 a máscara tem fragmentos soltos. Os atributos abaixo usam só as aprovadas.

| Atributo (mediana, em pixels) | Clássico (44 quadros) | SAM 2 (29 aprovados) |
| --- | --- | --- |
| Área | 92 500 px (4,5% da imagem) | 152 933 px (7,4%) |
| Largura × altura | 789 × 341 px | 853 × 369 px |
| Razão largura/altura | 2,4 | 2,4 |
| Inclinação do eixo principal | 4,7° | 4,2° |
| Alongamento | 3,2 | 2,9 |
| Centroide em relação à chaminé principal | 352 px à direita, 123 px acima | 441 px à direita, 142 px acima |

![Segmentação clássica: original, máscara e sobreposição](results/figures/triptico_quadros.png)

*Figura 2 — Segmentação clássica em três instantes (t = 2,5 s, 12,5 s e 21,5 s). Colunas: quadro original, máscara binária e máscara sobreposta, com a área em porcentagem do quadro (4,2%, 4,1% e 6,9%).*

A área depende muito do método: a do SAM 2 é 65% maior que a clássica. Sem máscaras manuais não sei qual está mais próxima da realidade; o que posso afirmar é que a clássica subestima a fumaça fina. As duas colunas também usam conjuntos de quadros diferentes (44 contra 29). Com os 44 quadros, a inclinação mediana do SAM 2 sobe para 10,2°, enquanto a clássica fica em 4,7°. A inclinação é sensível à seleção de quadros e ao método: nos quadros 24 a 36 a pluma aparece mais inclinada e o SAM 2 a segue, mas a causa exata da diferença não foi investigada.

![Máscaras do SAM 2 nos 44 quadros válidos](results/figures/sam2_mascaras_44_quadros.jpg)

*Figura 3 — Máscaras do SAM 2 nos 44 quadros válidos (os quadros 21 a 23 foram descartados na estabilização). Em alguns quadros (por exemplo 19, 24, 30 a 32 e 40) a máscara não cobre toda a fumaça visível; por isso mantenho a revisão visual como etapa separada.*

## 6. Análise temporal: deslocamento aparente

O centroide da pluma se move de 22 a 29 px a cada 0,5 s na imagem estabilizada, e as máscaras do SAM 2 se associam melhor entre quadros do que as clássicas. Defino o deslocamento aparente como Δcₜ = cₜ₊₁ − cₜ, a diferença entre centroides de quadros consecutivos, em pixels, depois de levar as máscaras ao quadro de referência.

Associo duas máscaras consecutivas quando o IoU é pelo menos 0,3 e a distância entre centroides é no máximo 100 px. Quando falta máscara válida em um dos quadros, o par fica como lacuna, com o motivo registrado, e não interpolo.

| Método | Pares válidos | Associados | IoU mediano | \|Δc\| mediano |
| --- | --- | --- | --- | --- |
| Clássico (44 quadros) | 42 | 32 | 0,62 | 29 px por 0,5 s |
| SAM 2 (29 aprovados) | 25 | 23 | 0,80 | 22,4 px por 0,5 s |

![Deslocamentos aparentes na câmera estabilizada](results/figures/deslocamentos.png)

*Figura 4 — Deslocamentos aparentes da pluma na câmera estabilizada: IoU entre quadros consecutivos (esquerda), módulo do deslocamento do centroide em px/s (centro) e dispersão de (dx, dy) por intervalo (direita). São deslocamentos aparentes em pixels, não velocidade do vento.*

Com o SAM 2, 25 dos 46 pares têm máscaras aprovadas nos dois quadros; os outros 21 ficam sem máscara, porque um dos quadros é parcial ou foi reprovado no controle de qualidade. Dos 25, 23 se associam. O deslocamento mediano equivale a cerca de 45 px/s (SAM 2) a 58 px/s (clássico).

Separo três conceitos que o enunciado pede para não misturar:

- **Deslocamento aparente:** o Δc medido na imagem, em pixels. É o que calculo.
- **Vento:** o dado do ERA5, na grade de 25 km e a 10 m de altura.
- **Trajetória física:** exigiria escala em metros, modelo de transporte e validação. Não a calculo.

Por isso Δc não é velocidade do vento: não há calibração de pixel para metro, e o centroide de uma pluma muda também por fusão e separação de baforadas.

## 7. Integração com o ERA5

O vento do ERA5 às 14:00 locais é de 1,25 m/s para ESE, quase ao longo da direção em que a câmera olha; por isso a componente que cruza a imagem é pequena (+0,28 m/s, para a direita) e seu sinal depende do azimute. A pluma aparece à direita da chaminé, o que concorda com esse sinal, mas a concordância é frágil.

| Item | Valor |
| --- | --- |
| Produto | ERA5 hourly data on single levels (DOI 10.24381/cds.adbb2d47) |
| Variáveis e unidades | u10 e v10 (m/s; u > 0 leste, v > 0 norte); t2m (K, convertida para °C) |
| Nível e resolução | superfície (10 m para o vento, 2 m para a temperatura); 0,25° (\~25 km), horária |
| Período e área | 06/11/2026, 12:00–22:00 UTC; N -21,00 · W -48,50 · S -21,75 · E -47,75 (4×4 pontos) |
| Extração | formulário do Climate Data Store, NetCDF; arquivo em `data/meteorologia/` |
| Associação ao vídeo | interpolação bilinear no espaço e linear no tempo, no ponto da câmera; horários em UTC (local = UTC − 3) |

Convenções: a direção “para onde vai” é (90° − atan2(v, u)) mod 360°, e a “de onde vem” é esse valor mais 180°. Com o azimute da câmera az, a componente transversal (positiva para a direita da imagem) é u·cos(az) − v·sen(az), e a componente ao longo da visada é u·sen(az) + v·cos(az).

| Resultado às 17:00 UTC (14:00 locais) | Valor |
| --- | --- |
| u, v | 1,18 m/s, −0,41 m/s |
| Velocidade | 1,25 m/s (4,5 km/h) |
| Direção para onde vai / de onde vem | 109° (ESE) / 289° (WNW) |
| Temperatura a 2 m | 33,5 °C |
| Componente transversal | +0,28 m/s (para a direita da imagem) |
| Componente ao longo da visada | +1,21 m/s (afastando-se da câmera) |

Na imagem, o centroide da pluma fica 352 px (clássico) a 441 px (SAM 2) à direita da chaminé. O sentido concorda com o sinal da componente transversal. Mas o ERA5 prevê transporte quase todo ao longo da visada, e a pluma se estende bem para o lado: a magnitude não bate.

A fragilidade vem do azimute. O vento sopra para 109° e a câmera olha para \~96°, só 13° de diferença; a componente transversal se anula perto de 108°.

| Azimute da câmera | 76° | 86° | 96° | 106° | 116° |
| --- | --- | --- | --- | --- | --- |
| Componente transversal (m/s) | +0,68 | +0,49 | +0,28 | +0,07 | −0,15 |

![Vento ERA5 no local e direção da câmera](results/figures/era5_vento.png)

*Figura 5 — ERA5 em 06/11/2026. Esquerda: campo de u10/v10 às 17:00 UTC (14:00 local) e direção da câmera (96°). Centro: velocidade do vento a 10 m (azul) e temperatura a 2 m (laranja) ao longo do dia, com o instante do vídeo em vermelho. Direita: direção para onde o vento vai, comparada com a direção da câmera e com a direita da imagem.*

Um erro de cerca de 12° no azimute inverte o sinal. Como o azimute foi informado de forma aproximada, não posso afirmar que o sentido concorda; só que é compatível. Hipóteses para a diferença de magnitude, que **não testei**: o vento na altura da pluma difere do vento a 10 m; perspectiva; empuxo térmico do vapor quente. Há um único instante de vento para um vídeo de 23 s, então a comparação é qualitativa e não prova causa.

## 8. Detecção com YOLO

Treinei o YOLO11n duas vezes, com imagens externas, e ele não detectou a pluma do meu vídeo em nenhum dos 44 quadros válidos com confiança ≥ 0,25; o modelo da rodada 2 também não detecta nada com 0,10 na resolução de treino. O mesmo modelo detecta fumaça industrial de câmeras que nunca viu, então o fluxo de treino funciona; o que falha é a generalização para este vídeo.

**Protocolo.** Usei o YOLO11n (Ultralytics 8.4.230, PyTorch 2.14, GPU T4), imagens de 960 px e semente 7; o aumento de dados está em `results/config_yolo.json`. O vídeo é só teste e nunca entra no treino. Agrupei as imagens por câmera (Pyro-SDIS) ou por clipe de data (IJmond `kooks_2`), de modo que nenhum grupo aparece em dois conjuntos; uma função de verificação confirma isso e o manifesto de cada rodada está salvo. No IJmond uni as duas classes originais (fumaça densa e fraca) em uma só, e as imagens sem anotação viram negativos.

|  | Rodada 1: só Pyro-SDIS | Rodada 2: Pyro-SDIS + IJmond |
| --- | --- | --- |
| Épocas e tempo | 40 épocas, 16 min | 50 épocas, 36 min |
| Imagens de treino · validação · teste IJmond | 779 · 246 · — | 1 583 · 205 · 137 |
| mAP50, validação Pyro (câmeras inéditas) | 0,587 (246 imagens, 5 câmeras) | 0,577 (54 imagens, 4 câmeras) |
| mAP50, validação IJmond (`kooks_2`, clipes posteriores) | — | 0,751 (151 imagens) |
| mAP50, teste IJmond (câmeras **inéditas**) | — | **0,586** (precisão 0,61; recall 0,58; 137 imagens) |
| **Quadros do vídeo com detecção (confiança ≥ 0,25)** | **0 de 44** | **0 de 44** |
| Falsos alarmes em negativos de validação | 12 de 32 (37,5%) | 3 de 11 (27,3%) |

![Curvas de treino do YOLO](results/figures/yolo_treino_curvas.png)

*Figura 6 — Treino do YOLO11n em 50 épocas: perda de caixa (treino e validação), mAP50 na validação (Pyro-SDIS e kooks_2 juntos) e precisão/recall, na rodada 2. O modelo aprende nos dados externos, com mAP50 em torno de 0,7 ao final.*

![Quadros do vídeo com anotação aproximada e sem predição do YOLO](results/figures/yolo_video_anotacao_vs_predicao.png)

*Figura 7 — Quadros do meu vídeo: a caixa verde é a anotação aproximada (derivada da máscara clássica) e não há nenhuma predição do YOLO (que apareceria em vermelho) nesses quadros.*

**Teste de escala.** As caixas do IJmond têm lado mediano de 88 px (percentil 99: 366 px) em imagens 1920×1080. A pluma do vídeo mede, pela máscara clássica, lado mediano de 526 px, cerca de 6 vezes mais. Se o problema fosse só tamanho, reduzir a resolução de entrada deveria fazer o modelo enxergar a pluma. Rodei o modelo da rodada 2 em oito resoluções, de 960 a 160 px, com limiar 0,01: em nenhuma houve detecção com confiança ≥ 0,25, a confiança máxima mediana ficou entre 0,01 e 0,03, e só 3 quadros passaram de 0,10, todos em 480 px. Escolhi essas resoluções olhando o próprio vídeo; é um diagnóstico exploratório, não uma avaliação independente.

![Diagnóstico por escala de entrada do YOLO](results/figures/yolo_diagnostico_escala.png)

*Figura 8 — Diagnóstico por escala de entrada (imgsz de 160 a 960). Esquerda: quadros com detecção, de 44; com confiança ≥ 0,25 nenhum quadro é detectado em nenhuma escala, e com ≥ 0,10 só 3 quadros em uma única escala. Direita: mediana da confiança máxima por quadro, sempre abaixo de 0,035.*

**Leitura.**

- A escala *de inferência* não explica a falha. A escala *de treino* não foi descartada: o modelo nunca viu plumas desse tamanho, e não retreinei com elas.
- Causas que não testei: aparência (vapor branco muito denso, céu encoberto, paisagem tropical com árvores), câmera de celular em mãos e poucas imagens de treino.
- A validação do `kooks_2` usa a mesma câmera do treino, em datas posteriores; é menos independente que o teste IJmond e que o Pyro.
- A amostra do Pyro-SDIS, baixada em *streaming* com a mesma semente, não foi igual nas duas rodadas (só 110 dos 1 025 arquivos coincidem). Por isso as duas colunas de validação do Pyro não são comparáveis; vale o manifesto de cada rodada.
- Os falsos alarmes vêm de 11 a 32 imagens negativas, amostra pequena. Os rótulos do vídeo ainda são automáticos (envoltória da máscara clássica), mas com 0 detecções isso não muda a conclusão.

## 9. Super-resolução

Nenhuma ampliação ×3 melhorou a segmentação. A rede EDSR teve o maior PSNR, mas suas máscaras ficaram menos consistentes que as das interpolações bilinear, bicúbica e Lanczos; a interpolação Lanczos teve o maior IoU.

**Método.** Em 15 quadros válidos (1 a cada 3), reduzi a imagem por 3 (INTER_AREA) e a ampliei de volta de cinco formas: pixels repetidos (sem super-resolução), bilinear, bicúbica, Lanczos e EDSR ×3 (OpenCV `dnn_superres`). Rodei a segmentação clássica em cada versão e comparei com a máscara no quadro original. Essa referência não é verdade de campo: o IoU mede consistência, não acurácia.

| Variante | IoU da máscara vs. original | Erro mediano do centroide em x (px) | PSNR (dB) | Nitidez de borda |
| --- | --- | --- | --- | --- |
| Original (referência) | 1,000 | 0,0 | — | 14,28 |
| Pixels repetidos (sem SR) | 0,898 | 6,9 | 42,6 | 49,77 |
| Bilinear | 0,929 | 3,2 | 44,8 | 4,49 |
| Bicúbica | 0,934 | 2,6 | 46,6 | 3,81 |
| Lanczos | **0,948** | 3,3 | 46,8 | 3,62 |
| EDSR ×3 | 0,908 | 8,1 | **47,1** | 4,11 |

![Super-resolução ×3 em um recorte do quadro 24](results/figures/super_resolucao_recortes.png)

*Figura 9 — Super-resolução ×3 em um recorte do quadro 24. Linha de cima: original, versão degradada e reconstruções (bilinear, bicúbica, Lanczos e EDSR). Linha de baixo: erro absoluto em relação ao original; o erro se concentra na borda da fumaça.*

**Leitura.**

- A EDSR tem o maior PSNR (47,1 dB), mas IoU 0,91 e erro de 8,1 px na posição horizontal do centroide, contra 0,95 e 3,3 px da Lanczos. Pode estar deslocando bordas ao inventar detalhe; não verifiquei o mecanismo.
- As diferenças são pequenas perto do tamanho da pluma (centenas de pixels), e a máscara clássica foi calibrada no original, o que favorece a referência.
- A nitidez das versões ampliadas (3,6 a 4,5) fica bem abaixo da do original (14,3): nenhum método recupera o detalhe perdido. O valor de 49,8 dos pixels repetidos vem das bordas de bloco e não indica nitidez real.
- Testei a degradação simulada a partir do próprio quadro, não uma gravação realmente em baixa resolução, e só com a segmentação clássica. O efeito sobre YOLO e SAM 2 fica por testar.

## 10. O que se pode concluir

O trabalho sustenta uma caracterização da pluma deste vídeo e um aviso sobre o uso de detectores prontos; não sustenta uma medida de vento nem uma acurácia de segmentação.

**O que posso afirmar com os dados**

- A pluma forma um corpo contínuo e quase horizontal, de razão largura/altura em torno de 2,4, que ocupa 4,5% (clássico) a 7,4% (SAM 2) da imagem. A área do SAM 2 é 65% maior que a clássica, porque o método clássico perde a fumaça fina.
- O centroide se desloca cerca de 22 a 29 px a cada 0,5 s. As máscaras do SAM 2 são mais estáveis entre quadros (IoU mediano 0,80 contra 0,62) e se associam em 23 de 25 pares.
- O sentido em que a pluma se estende na imagem (para a direita da chaminé) é compatível com a componente transversal do vento ERA5 (+0,28 m/s).
- Um detector de fumaça treinado em outras câmeras não transfere sozinho: acertou fumaça industrial de câmeras inéditas (mAP50 0,59) e errou todos os quadros do meu vídeo. A lição prática é validar no domínio-alvo antes de confiar.
- Ampliar a imagem com super-resolução não ajudou a segmentação clássica neste teste.

**O que não posso afirmar**

- A velocidade do vento a partir da imagem: não há calibração de pixel para metro, e Δc mistura transporte com mudança de forma.
- Que o ERA5 explica o movimento: há um único instante, grade de 25 km, vento a 10 m, e a compatibilidade de sinal desaparece com \~12° de erro no azimute.
- A acurácia das máscaras: não tenho máscaras manuais; a revisão visual mede plausibilidade, não acerto.
- Por que o YOLO falhou: descartei a escala de inferência, mas as outras causas continuam hipóteses.
- Qualquer generalização: são um vídeo, uma câmera e um instante meteorológico.

## 11. Limitações e próximos passos

As limitações vêm de ter um único vídeo, sem verdade de campo e sem calibração geométrica; os próximos passos atacam essas três lacunas.

**Limitações**

- Um vídeo de 23 s, uma câmera e um instante de vento. Posição, azimute e horário da câmera são aproximados, e não consegui medir a incerteza da posição em metros.
- Atributos em pixels, sem escala em metros e sem correção de perspectiva.
- O detector não encontrou a pluma; o SAM 2 foi guiado por caixas do método clássico, que herdam a subestimação da fumaça fina. Em 15 dos 44 quadros a máscara é parcial.
- Não há máscaras nem caixas manuais; os rótulos do vídeo para o YOLO são automáticos.
- A amostra do Pyro-SDIS variou entre as rodadas, e as validações têm poucas câmeras e poucos negativos.
- A super-resolução foi avaliada só com a segmentação clássica e com degradação simulada.

**Próximos passos**

1. Anotar à mão 15 a 20 quadros válidos e calcular IoU real das máscaras e das caixas.
2. Medir o azimute com referências do terreno (por exemplo, a direção da chaminé em mapa) e propagar a incerteza para a componente transversal do vento.
3. Estimar uma escala em pixels por metro usando a altura conhecida de uma chaminé ou a distância à usina, para converter Δc em velocidade aparente.
4. Retreinar o detector com plumas industriais grandes e de aparência parecida, mantendo o vídeo só como teste.
5. Repetir a análise com mais vídeos e mais horas de ERA5, para sair da comparação de um único instante.

## 12. Reprodutibilidade

Todo o código, os dados do vídeo e os resultados estão no [repositório do projeto](https://github.com/PhilipeJevoux121/Modelagem-Computacional---Philipe-163971), e os três notebooks rodam no Google Colab com GPU T4.

| Etapa | Onde | O que faz |
| --- | --- | --- |
| Análise sem GPU | `scripts/01` a `03` | extrai quadros, estabiliza, segmenta pelo método clássico, calcula atributos, Δc, ERA5 e super-resolução |
| Treino do YOLO | `notebooks/02_treino_yolo_colab` | baixa Pyro-SDIS, lê o IJmond do Drive, treina, avalia e grava `models/best.pt` |
| Diagnóstico de escala | `notebooks/03_diagnostico_escala_yolo_colab` | roda o `best.pt` no vídeo em oito resoluções |
| SAM 2, atributos e ERA5 | `notebooks/01_sam2_atributos_era5_colab` | segmenta com SAM 2, gera a folha de revisão, calcula atributos, Δc e vento |

A ordem de execução e as decisões do projeto estão em `documentacao/REPRODUCAO.md` e `documentacao/ALTERACOES.md`, e a matriz de requisitos em `documentacao/MATRIZ_REQUISITOS.md`. O `SHA256SUMS.txt` guarda as somas do vídeo, do ERA5, dos notebooks, do código e dos pesos.

Usei semente 7 em todo o projeto. Os números do SAM 2 vêm das saídas do notebook 01 executado e salvo no repositório. Versões no Colab: Python 3.13.16, PyTorch 2.14.1 (CUDA 13), Ultralytics 8.4.230, NumPy 2.4.6, pandas 2.2.3, OpenCV 5.1.0, GPU Tesla T4. O treino do YOLO usa modo determinístico, mas pode variar um pouco entre GPUs, e a amostra do Pyro-SDIS em *streaming* variou entre rodadas (seção 8).

## Referências

- HERSBACH, H. et al. ERA5 hourly data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store, 2023. DOI 10.24381/cds.adbb2d47.
- RAVI, N. et al. SAM 2: Segment Anything in Images and Videos. Meta AI, 2024.
- JOCHER, G.; QIU, J. Ultralytics YOLO11. Ultralytics, 2024. Disponível em: https://docs.ultralytics.com/.
- HSU, Y.-C.; TOUSKA, J. IJmond Industrial Smoke Segmentation Dataset. arXiv:2603.23754, 2026. DOI 10.21942/uva.31847188. Licença CC BY 4.0.
- PYRONEAR. Pyro-SDIS: dataset de detecção de fumaça. Hugging Face. Licença Apache-2.0. Disponível em: https://huggingface.co/datasets/pyronear/pyro-sdis.
- BRADSKI, G. The OpenCV Library. Dr. Dobb's Journal of Software Tools, 2000.

Dados ERA5 modificados: *Contains modified Copernicus Climate Change Service information 2026.*
