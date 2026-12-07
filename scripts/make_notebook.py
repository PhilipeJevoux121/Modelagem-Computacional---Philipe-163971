import json
C = []
def md(s): C.append(("markdown", s.strip("\n")))
def code(s): C.append(("code", s.strip("\n")))
md("""
# Projeto Final — Pluma de fumaça de usina de cana (São Martinho, Pradópolis-SP)
**Philipe Costa Jevoux — RA 163971 — Modelagem Computacional**

Vídeo **real**: gravado em 06/11/2026, ~14:00 (UTC-3), Samsung Galaxy S22, câmera em (-21,3172; -48,1297), azimute ≈ 96° (Leste).
Fluxo (como pede o enunciado): **YOLO** (treinado em dados externos no notebook `02_treino_yolo_colab`) → **caixas** → **SAM 2** (prompt de caixa) → **revisão visual das máscaras** → atributos → deslocamento aparente Δc → **ERA5**.
Baseado no notebook `image_predictor_SAM2_Pluma` (atividade anterior). Rode **primeiro** o `02_treino_yolo_colab` e suba `models/best.pt` e `results/metrics/deteccoes_video_yolo.csv` ao GitHub.

> As células de SAM 2 e YOLO **não foram executadas pelo assistente que montou o notebook** (ambiente sem GPU); rode-as e confira os resultados antes de citá-los.
""")
md("## 0. Ambiente")
code("""
using_colab = True
REPO_URL = "https://github.com/PhilipeJevoux121/Modelagem-Computacional---Philipe-163971.git"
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
## 3. Caixas do YOLO como *prompts* do SAM 2
O YOLO (treinado em outras imagens, notebook 02) detecta a pluma no vídeo; a caixa de maior confiança vira *prompt*. Quadros **sem detecção são registrados** (não se interpola trajetória). Se o YOLO ainda não foi treinado, a opção `USAR_CAIXA_CLASSICA=True` usa o envelope da máscara clássica, **apenas para teste do fluxo**.
""")
code("""
USAR_CAIXA_CLASSICA = False        # True = força caixas do método clássico (envelope da máscara) no lugar do YOLO
CONF_MIN = 0.25
CAIXAS, SEM_DET, YOLO_DET = {}, [], {}
f_det = "results/metrics/deteccoes_video_yolo.csv"
def box_de(mask, folga=.04):
    ys, xs = np.nonzero(mask); h, w = mask.shape; fx, fy = folga * (xs.max()-xs.min()), folga * (ys.max()-ys.min())
    return np.array([max(xs.min()-fx, 0), max(ys.min()-fy, 0), min(xs.max()+fx, w-1), min(ys.max()+fy, h-1)])
FONTE_CAIXA = "YOLO"
f_det2 = "results/metrics/deteccoes_video_yolo_multiescala.csv"        # opcional: notebook 03 (diagnóstico de escala, exploratório)
if not USAR_CAIXA_CLASSICA:
    for nome, fp in (("YOLO", f_det), ("YOLO (multiescala, exploratório)", f_det2)):
        if not os.path.exists(fp): continue
        D = pd.read_csv(fp).set_index("frame"); cx, sd, yd = {}, [], {}
        for i in df.index[df.qc_ok]:
            yd[i] = bool(D.conf.get(i, np.nan) >= CONF_MIN)
            if yd[i]: cx[i] = np.array([D.x1[i], D.y1[i], D.x2[i], D.y2[i]])
            else: sd.append(i)
        if not YOLO_DET: YOLO_DET = yd
        if cx: CAIXAS, SEM_DET, YOLO_DET, FONTE_CAIXA = cx, sd, yd, nome; break
        print(f"AVISO: {nome} ({fp}) NÃO detectou a pluma em nenhum dos {len(sd)} quadros válidos (conf >= {CONF_MIN}).")
    if not CAIXAS:
        print("Isto é um resultado (P1): o detector não generalizou para a chaminé industrial do vídeo (ver README §7).")
        print("Para o SAM 2 poder rodar, as caixas-prompt vêm do método clássico; registre isso no relatório.")
        FONTE_CAIXA = "CLASSICO (YOLO sem detecções)"; SEM_DET = []
else: FONTE_CAIXA = "CLASSICO (forçado)"
if FONTE_CAIXA.startswith("CLASSICO"):
    for i in df.index[df.qc_ok]: CAIXAS[i] = box_de(cv2.imread(f"results/masks/mascara_frame_{i:03d}.png", 0) > 0)
print("fonte das caixas:", FONTE_CAIXA, "|", len(CAIXAS), "quadros com caixa | sem detecção:", SEM_DET)
pd.DataFrame(dict(frame=sorted(CAIXAS) + SEM_DET, tem_caixa=[1] * len(CAIXAS) + [0] * len(SEM_DET), fonte_caixa=FONTE_CAIXA)).assign(yolo_detectou=lambda d: d.frame.map(YOLO_DET).fillna(False)).sort_values("frame").to_csv("results/metrics/cobertura_caixas.csv", index=False)
""")
md("## 4. SAM 2 por quadro (prompt de caixa)\nA máscara automática é uma **proposta a revisar**, não uma referência perfeita. A concordância com o método clássico mede consistência, não acurácia.")
code("""
from pluma.atributos import atributos_mascara
linhas, sam_masks = [], {}
for i, box in CAIXAS.items():
    im = cv2.cvtColor(cv2.imread(f"data/frames/frame_{i:03d}.jpg"), cv2.COLOR_BGR2RGB)
    predictor.set_image(im)
    masks, scores, _ = predictor.predict(point_coords=None, point_labels=None, box=box[None, :], multimask_output=False)
    m = masks[0].astype(bool); sam_masks[i] = m
    cv2.imwrite(f"results/masks_sam2/mascara_sam2_{i:03d}.png", m.astype(np.uint8) * 255)
    cl = cv2.imread(f"results/masks/mascara_frame_{i:03d}.png", 0) > 0
    linhas.append(dict(frame=i, score_sam2=float(scores[0]), iou_sam2_vs_classico=float((m & cl).sum() / max((m | cl).sum(), 1)), **atributos_mascara(m, (df.src1_x[i], df.src1_y[i]))))
S = pd.DataFrame(linhas).set_index("frame"); S.to_csv("results/metrics/sam2_por_quadro.csv")
print(S[["score_sam2", "iou_sam2_vs_classico", "frac_area", "dx_fonte_px", "incl_eixo_deg"]].describe().round(3))
""")
md("""
## 5. Revisão visual das máscaras (obrigatória)
A célula abaixo gera a folha de revisão. **Olhe cada máscara**; na célula seguinte liste os números dos quadros **rejeitados** e **parciais** (os demais ficam *aprovados*) e mude `REVISADO = True`. O notebook grava `results/metrics/revisao_visual.csv` com a sua decisão. Atributos e Δc usam só máscaras **aprovadas**. Critérios sugeridos: aprovada = contorno acompanha o núcleo visível da pluma; parcial = falta fumaça fina ou inclui céu/neblina; rejeitada = vaza para fundo/árvores ou perde a pluma.
""")
code("""
cols = 4; ks = sorted(sam_masks); rows_ = (len(ks) + cols - 1) // cols
fig, axs = plt.subplots(rows_, cols, figsize=(4.4 * cols, 2.7 * rows_))
for a in axs.ravel(): a.axis("off")
for a, i in zip(axs.ravel(), ks):
    im = cv2.cvtColor(cv2.imread(f"data/frames/frame_{i:03d}.jpg"), cv2.COLOR_BGR2RGB); o = im.copy(); m = sam_masks[i]
    o[m] = (0.5 * o[m] + 0.5 * np.array([30, 144, 255])).astype(np.uint8); cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cnt, -1, (255, 255, 255), 4)
    a.imshow(cv2.resize(o, None, fx=.3, fy=.3)); a.set_title(f"quadro {i}", fontsize=10)
plt.tight_layout(); plt.savefig("results/figures/revisao_mascaras_sam2.png", dpi=130); plt.show()
print("Olhe a figura acima quadro a quadro e preencha a célula seguinte (números dos quadros).")
""")
code("""
# ---- REVISÃO MANUAL: preencha DEPOIS de olhar a figura da célula anterior ----
REVISADO = False            # mude para True somente depois de revisar TODAS as máscaras
REJEITADAS = []             # ex.: [12, 15]  -> máscara errada (vazou para árvore/céu, ou não pegou a pluma)
PARCIAIS = []               # ex.: [18]      -> pega o núcleo, mas falta fumaça fina ou inclui céu/neblina
OBS = {}                    # opcional, ex.: {12: "pegou a árvore"}
f_rev = "results/metrics/revisao_visual.csv"
dec = {i: ("rejeitada" if i in REJEITADAS else "parcial" if i in PARCIAIS else "aprovada" if REVISADO else "") for i in ks}
pd.DataFrame(dict(frame=ks, decisao=[dec[i] for i in ks], observacao=[OBS.get(i, "") for i in ks], revisor="PhilipeJevoux", revisado=REVISADO)).to_csv(f_rev, index=False)
print(pd.Series(dec).value_counts().to_dict())
APROV = [i for i in ks if dec[i] == "aprovada"]
if not REVISADO: print("ATENÇÃO: REVISADO=False -> usando TODAS as máscaras (PROVISÓRIO, não use nos resultados finais)."); APROV = ks
print(len(APROV), "máscaras usadas nos atributos")
""")
md("## 6. Atributos e deslocamento aparente Δc\nΔc_t = c_{t+1} − c_t (pixels, câmera estabilizada). **Não** é velocidade do vento nem trajetória prevista. Pares sem máscara aprovada ficam como lacuna.")
code("""
from pluma.temporal import deslocamentos
A = S.loc[APROV]; cols_a = ["area_px", "frac_area", "w_px", "h_px", "razao_wh", "cx", "cy", "incl_eixo_deg", "alongamento", "dx_fonte_px", "dy_fonte_px"]
A[cols_a].describe().round(3).to_csv("results/metrics/caracterizacao_pluma_sam2.csv"); print(A[cols_a].median().round(3))
Mcam = np.load("results/metrics/camera_M.npy")
DT = deslocamentos({i: sam_masks[i] for i in APROV}, Mcam, set(APROV), META["intervalo_s"]); DT.to_csv("results/metrics/deslocamentos_sam2.csv", index=False)
print(DT.motivo.value_counts().to_dict()); v = DT[DT.motivo.isin(["ok", "criterio_iou_ou_distancia"])]
print("pares:", len(v), "| associados:", int(v.associado.sum()), "| IoU mediano:", round(v.iou.median(), 3), "| desloc. mediano (px):", round(v.desloc_px.median(), 1))
""")
md("## 7. ERA5 e comparação com o deslocamento aparente\nO ERA5 é horário e o vídeo dura 23 s: há **um único instante** de vento (14:00 local = 17:00 UTC). A comparação é qualitativa (direção/sinal), não estatística.")
code("""
from pluma.era5_nc import Era5, cam_comp, vel, dir_para, dir_de
e = Era5("data/meteorologia/era5_pradopolis_2026-11-06.nc")
u, v, T = [float(x[0]) for x in e.at(META["cam_lat"], META["cam_lon"], META["inicio_epoch_utc"])]
c, a = cam_comp(u, v, META["cam_az"])
print(f"u={u:.2f} v={v:.2f} | {vel(u,v):.2f} m/s | para {dir_para(u,v):.0f}° / de {dir_de(u,v):.0f}° | t2m {T:.1f} °C | transversal {c:+.2f} m/s | ao longo {a:+.2f} m/s")
print("deslocamento horizontal mediano (SAM 2), fração da largura:", round(float((A.dx_fonte_px/1920).median()), 3), "| sinal ERA5 transversal:", np.sign(c))
print(pd.read_csv("results/metrics/sensibilidade_azimute.csv"))
""")
md("## 8. Registro")
code("""
json.dump(dict(versoes=vers, device=str(device), data_video=META["data_local"], n_quadros=int(len(df)), n_validos=int(df.qc_ok.sum()), fonte_caixas=FONTE_CAIXA, n_mascaras_aprovadas=int(len(APROV)),
               revisado=bool(REVISADO), ts=time.strftime("%Y-%m-%d %H:%M:%S")), open("results/log_execucao.json", "w"), indent=1)
""")
md("## 9. Baixar os resultados (e subir ao GitHub)")
code("""
import shutil, glob
from google.colab import files
os.makedirs("saida_sam2/results/metrics", exist_ok=True); os.makedirs("saida_sam2/results/figures", exist_ok=True)
for pat, dst in (("results/metrics/sam2_*.csv", "metrics"), ("results/metrics/caracterizacao_pluma_sam2.csv", "metrics"), ("results/metrics/deslocamentos_sam2.csv", "metrics"), ("results/metrics/cobertura_caixas.csv", "metrics"),
                 ("results/metrics/revisao_visual.csv", "metrics"), ("results/figures/revisao_mascaras_sam2.png", "figures")):
    for f in glob.glob(pat): shutil.copy(f, f"saida_sam2/results/{dst}/")
shutil.copytree("results/masks_sam2", "saida_sam2/results/masks_sam2", dirs_exist_ok=True)
for f in ("results/log_execucao.json",) + tuple(glob.glob("results/versoes*.json")):
    if os.path.exists(f): shutil.copy(f, "saida_sam2/results/")
shutil.make_archive("/content/saida_sam2", "zip", "saida_sam2"); files.download("/content/saida_sam2.zip")
""")
cells = []
for t, s in C:
    L = s.split("\n"); src = [l + "\n" for l in L[:-1]] + [L[-1]]
    c = {"cell_type": t, "metadata": {}, "source": src}
    if t == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpu_type": "T4"}}, "nbformat": 4, "nbformat_minor": 5},
          open("notebooks/01_sam2_atributos_era5_colab.ipynb", "w"), indent=1, ensure_ascii=False)
import ast
for t, s in C:
    if t == "code": ast.parse("\n".join(l for l in s.split("\n") if not l.strip().startswith("!")).replace("        !", "        #!"))
print("ok", len(cells))
