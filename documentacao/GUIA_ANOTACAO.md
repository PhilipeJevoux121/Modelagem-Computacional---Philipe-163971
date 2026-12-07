# Guia: anotar o vídeo próprio (caixas YOLO)
Objetivo: ter **verdade de campo manual** para medir o detector (precisão, recall, mAP) e as máscaras. Sem isso, as métricas no vídeo medem só a concordância com o método automático.

## 1. Quais quadros
Anote **15 a 20 quadros** espaçados (ex.: 0, 3, 6, …, 45), **somente os válidos** (`qc_ok = True`; evite 21–23). Quadros vizinhos são quase idênticos, então mais quadros não ajudam tanto.

## 2. Definição de "pluma" (use a mesma em todos os quadros)
- **Incluir:** toda a fumaça/vapor visível que sai das **duas chaminés** e se mistura no mesmo corpo, do topo da chaminé até onde a fumaça ainda é distinguível do céu.
- **Excluir:** fumaça de outras fontes ao fundo (prédios à direita), nuvens, neblina do horizonte.
- Baforadas **destacadas** da pluma principal: incluir só se ainda estiverem ligadas visualmente à pluma.
- Uma única caixa por quadro (classe `pluma`) envolvendo a região definida.

## 3. Roboflow (mais fácil)
1. Crie conta gratuita em roboflow.com → **Create New Project** → tipo *Object Detection*, classe `pluma`.
2. Faça upload dos quadros escolhidos (pasta `data/frames/`).
3. (Opcional) Importe `anotacoes/sugestao_automatica/` como pré-anotação (formato YOLO) e **corrija as caixas** uma a uma.
4. Anote/corrija e, em *Versions → Export*, escolha **YOLOv8/YOLO11 (txt)**; baixe o zip.
5. Copie os `.txt` para `anotacoes/yolo/` **com o nome do quadro** (`frame_010.txt`; se o Roboflow renomear, renomeie de volta).

## 4. CVAT ou LabelImg (alternativas)
Exporte em formato YOLO 1.1; mantenha classe 0 = pluma e nomes `frame_XXX.txt`.

## 5. Conferência
Cada `.txt` tem linhas `0 xc yc w h` (valores entre 0 e 1). Suba `anotacoes/yolo/` ao GitHub: o notebook `02_treino_yolo_colab` passa a usar `rotulos = MANUAL` automaticamente.

## 6. Máscaras de referência (opcional, melhor ainda)
Para 5 quadros, desenhe o **polígono** da pluma (Roboflow → *Polygon*) e exporte como máscara PNG. Permite calcular IoU/Dice do SAM 2 e do método clássico contra uma referência humana.
