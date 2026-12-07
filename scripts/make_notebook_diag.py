import json, ast
C = []
def md(s): C.append(("markdown", s.strip("\n")))
def code(s): C.append(("code", s.strip("\n")))
md("""
# Diagnóstico de escala do YOLO no vídeo da usina (exploratório)
**Philipe Costa Jevoux — RA 163971 — Modelagem Computacional**

**Pergunta:** o detector (treinado em Pyro-SDIS + IJmond) não achou a pluma do vídeo. As caixas do IJmond têm lado mediano de ~88 px; a pluma do vídeo mede ~526 px (≈ 6×). **Se o problema for a escala**, reduzir a resolução de inferência (`imgsz`) deve fazer a pluma "caber" no tamanho que o modelo conhece e as detecções aparecerem.

Não retreina nada. Só roda `models/best.pt` nos quadros válidos com vários `imgsz` e um limiar baixo.

> ⚠ **Exploratório.** O `imgsz` é escolhido olhando o próprio vídeo; isso **não é** uma avaliação independente. Também **não** medimos aqui se `imgsz` pequeno aumenta os falsos alarmes (os negativos de validação não estão no repositório). Registre no relatório como diagnóstico, com essas ressalvas.
""")
md("## 0. Ambiente")
code("""
REPO_URL = "https://github.com/PhilipeJevoux121/Modelagem-Computacional---Philipe-163971.git"
import os, sys
!{sys.executable} -m pip -q install ultralytics
if not os.path.exists("src/pluma"):
    !git clone -q {REPO_URL} projeto
    os.chdir("projeto")
sys.path.insert(0, "src"); os.makedirs("results/metrics", exist_ok=True); os.makedirs("results/figures", exist_ok=True)
""")
code("""
import json, glob, shutil, time
import numpy as np, pandas as pd, cv2, torch
import matplotlib.pyplot as plt
from ultralytics import YOLO
assert os.path.exists("models/best.pt"), "models/best.pt não está no GitHub (suba o resultado do notebook 02)"
info = json.load(open("models/pesos_info.json")); print("pesos:", info.get("sha256_best", "?")[:12], "| usou IJmond:", info.get("usou_ijmond"), "| GPU:", torch.cuda.is_available())
model = YOLO("models/best.pt")
df = pd.read_csv("results/metrics/atributos_por_quadro.csv").set_index("frame"); IDS = [int(i) for i in df.index[df.qc_ok]]
print(len(IDS), "quadros válidos")
""")
md("""
## 1. Inferência em várias resoluções
`imgsz=960` é o do treino (o quadro 1920×1080 vira 960×540 na entrada da rede). Valores menores encolhem a pluma na entrada: com 160 ela chega a ~1/6 do tamanho de 960. Limiar de confiança muito baixo (0,01) para ver até candidatos fracos; abaixo se filtra por 0,10 e 0,25.
""")
code("""
IMGSZ = [960, 640, 480, 384, 320, 256, 192, 160]; CONF_RAW = 0.01
def box_classica(i, folga=.04):
    m = cv2.imread(f"results/masks/mascara_frame_{i:03d}.png", 0) > 0; ys, xs = np.nonzero(m); h, w = m.shape
    fx, fy = folga * (xs.max() - xs.min()), folga * (ys.max() - ys.min())
    return np.array([max(xs.min() - fx, 0), max(ys.min() - fy, 0), min(xs.max() + fx, w - 1), min(ys.max() + fy, h - 1)])
def iou_box(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)
BC = {i: box_classica(i) for i in IDS}; rows = []; t0 = time.time()
for sz in IMGSZ:
    for i in IDS:
        r = model.predict(f"data/frames/frame_{i:03d}.jpg", imgsz=sz, conf=CONF_RAW, iou=0.7, verbose=False)[0]
        bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy(); k = int(np.argmax(cf)) if len(cf) else None   # coordenadas já na imagem original
        rows.append(dict(imgsz=sz, frame=i, n_conf10=int((cf >= .10).sum()), n_conf25=int((cf >= .25).sum()), conf=float(cf[k]) if k is not None else np.nan,
                         x1=bx[k][0] if k is not None else np.nan, y1=bx[k][1] if k is not None else np.nan, x2=bx[k][2] if k is not None else np.nan, y2=bx[k][3] if k is not None else np.nan,
                         iou_classico=iou_box(bx[k], BC[i]) if k is not None else np.nan))
    print("imgsz", sz, "ok", int(time.time() - t0), "s")
R = pd.DataFrame(rows)
S = R.groupby("imgsz").agg(quadros_conf10=("n_conf10", lambda x: int((x > 0).sum())), quadros_conf25=("n_conf25", lambda x: int((x > 0).sum())), conf_max_mediana=("conf", "median"),
                           iou_com_caixa_classica_mediana=("iou_classico", "median")).reindex(IMGSZ).round(3)
S["de_total"] = len(IDS); S.to_csv("results/metrics/yolo_diagnostico_escala.csv"); S
""")
md("""
## 2. Leitura
- Se **nenhum** `imgsz` produz detecção com confiança ≥ 0,25, a hipótese de escala **não** explica a falha (ou não basta): resultado negativo, vale o relato.
- Se algum produz, **olhe as caixas** (figura abaixo) antes de confiar: confiança alta com caixa errada (árvores, horizonte) é detecção falsa. `iou_com_caixa_classica` é só concordância com a caixa automática (que subestima a fumaça fina), não acurácia.
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(S.index, S.quadros_conf25, "o-", label="conf ≥ 0,25"); ax[0].plot(S.index, S.quadros_conf10, "s--", label="conf ≥ 0,10")
ax[0].axhline(len(IDS), color="gray", lw=.5); ax[0].set_xscale("log", base=2); ax[0].set_xlabel("imgsz (entrada da rede)"); ax[0].set_ylabel(f"quadros com detecção (de {len(IDS)})"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(S.index, S.conf_max_mediana, "o-"); ax[1].set_xscale("log", base=2); ax[1].set_xlabel("imgsz"); ax[1].set_ylabel("confiança máx. (mediana)"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/figures/yolo_diagnostico_escala.png", dpi=140); plt.show()
""")
code("""
MELHOR = int(S.quadros_conf25.idxmax()) if S.quadros_conf25.max() > 0 else None
print("imgsz com mais quadros detectados (conf ≥ 0,25):", MELHOR)
if MELHOR is not None:
    q = R[R.imgsz == MELHOR].set_index("frame"); esc = [i for i in IDS if q.n_conf25[i] > 0]; esc = esc[::max(1, len(esc) // 6)][:6]
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.2))
    for a, i in zip(axs.ravel(), esc):
        im = cv2.cvtColor(cv2.imread(f"data/frames/frame_{i:03d}.jpg"), cv2.COLOR_BGR2RGB)
        b = BC[i]; cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 6)
        cv2.rectangle(im, (int(q.x1[i]), int(q.y1[i])), (int(q.x2[i]), int(q.y2[i])), (255, 0, 0), 6); cv2.putText(im, f"{q.conf[i]:.2f}", (int(q.x1[i]), max(int(q.y1[i]) - 10, 40)), 0, 1.8, (255, 0, 0), 5)
        a.imshow(im); a.set_title(f"quadro {i}", fontsize=9); a.axis("off")
    plt.suptitle(f"imgsz={MELHOR}: caixa clássica (verde) × YOLO (vermelho, com confiança)"); plt.tight_layout(); plt.savefig("results/figures/yolo_diagnostico_escala_caixas.png", dpi=130); plt.show()
""")
md("""
## 3. Salvar as detecções do melhor `imgsz` (para o SAM 2)
Grava `deteccoes_video_yolo_multiescala.csv` no mesmo formato do arquivo padrão, com coordenadas na imagem original. O notebook 01 o usa **somente se o arquivo padrão não tiver detecções**, e rotula a origem como "YOLO (multiescala, exploratório)". Se `MELHOR` é `None`, nada é gravado.
""")
code("""
if MELHOR is not None:
    q = R[R.imgsz == MELHOR].set_index("frame"); out = pd.DataFrame(dict(frame=sorted(df.index)))
    out["qc_ok"] = out.frame.map(lambda i: bool(df.qc_ok[i]))
    for c in ("n_conf10", "n_conf25", "conf", "x1", "y1", "x2", "y2"): out[c] = out.frame.map(q[c])
    out = out.rename(columns={"n_conf10": "n_caixas_conf10", "n_conf25": "n_caixas_conf25"}); out["imgsz"] = MELHOR
    out.to_csv("results/metrics/deteccoes_video_yolo_multiescala.csv", index=False); print("gravado:", int((out.n_caixas_conf25 > 0).sum()), "quadros com detecção")
else: print("Nenhum imgsz detectou a pluma: hipótese de escala NÃO confirmada. Nada gravado.")
from google.colab import files
os.makedirs("saida_diag", exist_ok=True)
for p in glob.glob("results/metrics/yolo_diagnostico_escala.csv") + glob.glob("results/metrics/deteccoes_video_yolo_multiescala.csv") + glob.glob("results/figures/yolo_diagnostico_escala*.png"): shutil.copy(p, "saida_diag/")
shutil.make_archive("/content/saida_diag", "zip", "saida_diag"); files.download("/content/saida_diag.zip")
""")
cells = []
for t, s in C:
    L = s.split("\n"); src = [l + "\n" for l in L[:-1]] + [L[-1]]
    c = {"cell_type": t, "metadata": {}, "source": src}
    if t == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpu_type": "T4"}}, "nbformat": 4, "nbformat_minor": 5},
          open("notebooks/03_diagnostico_escala_yolo_colab.ipynb", "w"), indent=1, ensure_ascii=False)
for t, s in C:
    if t == "code": ast.parse("\n".join(l for l in s.split("\n") if not l.strip().startswith("!")))
print("ok", len(cells))
