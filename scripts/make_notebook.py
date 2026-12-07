import json
C = []
def md(s): C.append(("markdown", s.strip("\n")))
def code(s): C.append(("code", s.strip("\n")))
md("""
# Projeto Final — Pluma de fumaça de usina de cana (São Martinho, Pradópolis-SP)
**Philipe Costa Jevoux — RA 163971 — Modelagem Computacional**

Vídeo **real**: gravado em 06/11/2026, ~14:00 (UTC-3), Samsung Galaxy S22, câmera em (-21,3172; -48,1297), azimute ≈ 96° (Leste).
Este notebook (Colab, GPU) executa: **SAM 2** com *prompts* de caixa/ponto → atributos → comparação com o método clássico → **YOLO** (opcional) → **ERA5**.
Baseado no notebook `image_predictor_SAM2_Pluma` (atividade anterior).

> As células de SAM 2 e YOLO **não foram executadas pelo assistente que montou o notebook** (ambiente sem GPU); rode-as e confira os resultados antes de citá-los.
""")
md("## 0. Ambiente")
code("""
using_colab = True
REPO_URL = "https://github.com/PhilipeJevoux121/COLOQUE-O-NOME-DO-REPOSITORIO.git"   # <- ajuste
import os, sys
if using_colab:
    import torch, torchvision
    print("PyTorch", torch.__version__, "| CUDA:", torch.cuda.is_available())
    !{sys.executable} -m pip -q install opencv-python matplotlib pandas scipy xarray netCDF4 pyyaml ultralytics
    !{sys.executable} -m pip -q install 'git+https://github.com/facebookresearch/sam2.git'
    !mkdir -p ../checkpoints && wget -q -nc -P ../checkpoints/ https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
    if not os.path.exists("src/pluma"):
        !git clone -q {REPO_URL} projeto && echo clonado
        os.chdir("projeto")
sys.path.insert(0, "src"); os.makedirs("results/masks_sam2", exist_ok=True); os.makedirs("results/figures", exist_ok=True)
""")
code("""
import json, platform, time, importlib
import numpy as np, pandas as pd, cv2, torch
import matplotlib.pyplot as plt
SEED = 7; np.random.seed(SEED); torch.manual_seed(SEED)
vers = {m: getattr(importlib.import_module(m), "__version__", "?") for m in ("numpy", "pandas", "cv2", "torch", "ultralytics")}
vers.update(python=platform.python_version(), seed=SEED); print(vers); json.dump(vers, open("results/versoes.json", "w"), indent=1)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", device)
if device.type == "cuda":
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
""")
md("## 1. Dados reais: quadros, metadados e controle de qualidade\nOs 47 quadros (2 por segundo) já estão em `data/frames/`; `results/metrics/atributos_por_quadro.csv` traz o resultado do método clássico, o movimento da câmera e o controle de qualidade (`qc_ok`).")
code("""
META = json.load(open("data/metadados.json")); print(json.dumps(META, indent=1, ensure_ascii=False))
df = pd.read_csv("results/metrics/atributos_por_quadro.csv").set_index("frame")
print(len(df), "quadros |", int(df.qc_ok.sum()), "válidos | reprovados:", df.index[~df.qc_ok].tolist())
im = cv2.cvtColor(cv2.imread("data/frames/frame_010.jpg"), cv2.COLOR_BGR2RGB)
plt.figure(figsize=(10, 6)); plt.imshow(im); plt.title("Quadro 10"); plt.show()
""")
md("## 2. SAM 2 (mesmo código da atividade anterior)")
code("""
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
sam2_checkpoint = "../checkpoints/sam2.1_hiera_large.pt"; model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
predictor = SAM2ImagePredictor(build_sam2(model_cfg, sam2_checkpoint, device=device))

def show_mask(mask, ax, color=(30/255, 144/255, 255/255, 0.6)):
    h, w = mask.shape[-2:]; m = mask.astype(np.uint8)
    img = m.reshape(h, w, 1) * np.array(color).reshape(1, 1, -1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); img = cv2.drawContours(img, cnts, -1, (1, 1, 1, .5), 2); ax.imshow(img)
def show_box(box, ax): ax.add_patch(plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1], edgecolor="lime", facecolor=(0, 0, 0, 0), lw=2))
""")
md("""
### 2.1 Prompts por quadro
Caixa = envelope da máscara clássica (com folga de 4%) + 1 ponto positivo no centroide. **Atenção:** esses prompts vêm do método clássico; a concordância SAM 2 × clássico mede *consistência*, não acurácia. Para acurácia, desenhe a máscara à mão em ~5 quadros (CVAT/Roboflow) e use como referência.
""")
code("""
from pluma.atributos import atributos_mascara
def box_de(mask, folga=.04):
    ys, xs = np.nonzero(mask); h, w = mask.shape; fx, fy = folga * (xs.max()-xs.min()), folga * (ys.max()-ys.min())
    return np.array([max(xs.min()-fx, 0), max(ys.min()-fy, 0), min(xs.max()+fx, w-1), min(ys.max()+fy, h-1)])
linhas, sam_masks = [], {}
for i in df.index[df.qc_ok]:
    im = cv2.cvtColor(cv2.imread(f"data/frames/frame_{i:03d}.jpg"), cv2.COLOR_BGR2RGB)
    cl = cv2.imread(f"results/masks/mascara_frame_{i:03d}.png", 0) > 0
    if cl.sum() < 100: continue
    predictor.set_image(im); box = box_de(cl); ponto = np.array([[df.cx[i], df.cy[i]]])
    masks, scores, _ = predictor.predict(point_coords=ponto, point_labels=np.array([1]), box=box[None, :], multimask_output=True)
    k = int(np.argmax(scores)); m = masks[k].astype(bool); sam_masks[i] = m
    cv2.imwrite(f"results/masks_sam2/mascara_sam2_{i:03d}.png", m.astype(np.uint8) * 255)
    iou = (m & cl).sum() / max((m | cl).sum(), 1)
    linhas.append(dict(frame=i, score_sam2=float(scores[k]), iou_sam2_vs_classico=float(iou), **atributos_mascara(m, (df.src1_x[i], df.src1_y[i]))))
S = pd.DataFrame(linhas); S.to_csv("results/metrics/sam2_por_quadro.csv", index=False)
print(S[["score_sam2", "iou_sam2_vs_classico", "frac_area", "dx_fonte_px", "incl_eixo_deg"]].describe().round(3))
""")
code("""
from pluma.viz import triptico
ids = list(S.frame.iloc[[len(S)//8, len(S)//2, -4]])
fig, axs = plt.subplots(3, 3, figsize=(13, 8.3))
for i, ax in zip(ids, axs):
    triptico(cv2.imread(f"data/frames/frame_{i:03d}.jpg"), sam_masks[i], f"quadro {i}", axs=ax, fs=8)
plt.tight_layout(); plt.savefig("results/figures/triptico_sam2.png", dpi=140); plt.show()
""")
md("""
## 3. YOLO (opcional)
Com **um único vídeo**, qualquer divisão treino/val/teste é temporal (blocos de quadros) e os quadros vizinhos são muito parecidos; as métricas **superestimam** o desempenho em outras cenas. Os rótulos aqui são caixas geradas das máscaras clássicas (não anotação manual). Use para demonstrar o fluxo; para resultados válidos, anote à mão e inclua outras filmagens.
""")
code("""
from ultralytics import YOLO
import shutil
split = lambda i: "train" if i < 28 else ("val" if i < 37 else "test")       # blocos temporais: 0-27 / 28-36 / 37-46
for sp in ("train", "val", "test"):
    os.makedirs(f"data/yolo/images/{sp}", exist_ok=True); os.makedirs(f"data/yolo/labels/{sp}", exist_ok=True)
for i in df.index[df.qc_ok]:
    cl = cv2.imread(f"results/masks/mascara_frame_{i:03d}.png", 0) > 0
    if cl.sum() < 100: continue
    ys, xs = np.nonzero(cl); H_, W_ = cl.shape; sp = split(i)
    shutil.copy(f"data/frames/frame_{i:03d}.jpg", f"data/yolo/images/{sp}/frame_{i:03d}.jpg")
    open(f"data/yolo/labels/{sp}/frame_{i:03d}.txt", "w").write(f"0 {(xs.min()+xs.max())/2/W_:.6f} {(ys.min()+ys.max())/2/H_:.6f} {(xs.max()-xs.min())/W_:.6f} {(ys.max()-ys.min())/H_:.6f}\\n")
open("data/yolo/data.yaml", "w").write(f"path: {os.path.abspath('data/yolo')}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\nnames:\\n  0: pluma\\n")
model = YOLO("yolo11n.pt"); model.train(data="data/yolo/data.yaml", epochs=50, imgsz=960, seed=SEED, patience=15, project="results", name="yolo_treino", exist_ok=True)
met = model.val(data="data/yolo/data.yaml", split="test", imgsz=960)
pd.DataFrame([dict(precisao=met.box.mp, recall=met.box.mr, mAP50=met.box.map50, mAP50_95=met.box.map)]).round(3).to_csv("results/metrics/yolo_teste.csv", index=False)
shutil.copy("results/yolo_treino/weights/best.pt", "models/best.pt"); print(pd.read_csv("results/metrics/yolo_teste.csv"))
""")
md("## 4. ERA5 e comparação com o deslocamento aparente\nO ERA5 é horário e o vídeo dura 23 s: há **um único instante** de vento (14:00 local = 17:00 UTC). A comparação é qualitativa (direção/sinal), não estatística.")
code("""
from pluma.era5_nc import Era5, cam_comp, vel, dir_para, dir_de
e = Era5("data/meteorologia/era5_pradopolis_2026-11-06.nc")
u, v, T = [float(x[0]) for x in e.at(META["cam_lat"], META["cam_lon"], META["inicio_epoch_utc"])]
c, a = cam_comp(u, v, META["cam_az"])
print(f"u={u:.2f} v={v:.2f} | {vel(u,v):.2f} m/s | para {dir_para(u,v):.0f}° / de {dir_de(u,v):.0f}° | t2m {T:.1f} °C | transversal {c:+.2f} m/s | ao longo {a:+.2f} m/s")
V = S
print("deslocamento horizontal mediano (SAM 2), fração da largura:", round(float((V.dx_fonte_px/1920).median()), 3), "| sinal ERA5 transversal:", np.sign(c))
print(pd.read_csv("results/metrics/sensibilidade_azimute.csv"))
""")
md("## 5. Registro")
code("""
json.dump(dict(versoes=vers, device=str(device), data_video=META["data_local"], n_quadros=int(len(df)), n_validos=int(df.qc_ok.sum()),
               ts=time.strftime("%Y-%m-%d %H:%M:%S")), open("results/log_execucao.json", "w"), indent=1)
""")
cells = []
for t, s in C:
    L = s.split("\n"); src = [l + "\n" for l in L[:-1]] + [L[-1]]
    c = {"cell_type": t, "metadata": {}, "source": src}
    if t == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpu_type": "T4"}}, "nbformat": 4, "nbformat_minor": 5},
          open("notebooks/projeto_pluma_real.ipynb", "w"), indent=1, ensure_ascii=False)
import ast
for t, s in C:
    if t == "code": ast.parse("\n".join(l for l in s.split("\n") if not l.strip().startswith("!")).replace("        !", "        #!"))
print("ok", len(cells))
