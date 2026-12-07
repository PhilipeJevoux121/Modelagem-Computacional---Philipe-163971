import json, ast
C = []
def md(s): C.append(("markdown", s.strip("\n")))
def code(s): C.append(("code", s.strip("\n")))
md("""
# Treino do YOLO para pluma (dados EXTERNOS) e teste no vídeo próprio
**Philipe Costa Jevoux — RA 163971 — Modelagem Computacional**

Pedido da professora: *treinar um detector YOLO, não separar quadros parecidos entre treino e teste e validar no vídeo capturado pelo aluno.*
Por isso: **treino e validação = imagens de outras fontes** (Pyro-SDIS e IJmond), divididas **por câmera/grupo**; **teste independente = o vídeo da usina**.

| Conjunto | Fonte | Divisão |
|---|---|---|
| train / val | Pyro-SDIS v2.0 (fumaça florestal, Apache-2.0) + IJmond (fumaça industrial, CC BY 4.0) | por câmera/parceiro (sem vazamento) |
| test_ijmond | câmeras do IJmond **não vistas** no treino (`hoogovens_6_7`, `kooks_1`) | por câmera |
| test_video | seu vídeo (quadros válidos) | vídeo inteiro só no teste |

> Executar com **GPU T4**. Ao final, baixe `models/best.pt` e `results/` e suba ao GitHub, para o notebook principal usar o detector.
""")
md("## 0. Ambiente")
code("""
REPO_URL = "https://github.com/PhilipeJevoux121/Modelagem-Computacional---Philipe-163971.git"
import os, sys
!{sys.executable} -m pip -q install ultralytics datasets huggingface_hub pyyaml
if not os.path.exists("src/pluma"):
    !git clone -q {REPO_URL} projeto
    os.chdir("projeto")
sys.path.insert(0, "src")
for d in ("data/yolo", "results/metrics", "results/figures", "models"): os.makedirs(d, exist_ok=True)
""")
code("""
import json, platform, time, random, shutil, hashlib, glob
import numpy as np, pandas as pd, cv2, torch
import matplotlib.pyplot as plt
SEED = 7
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
import ultralytics
VERS = dict(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__, numpy=np.__version__, pandas=pd.__version__, opencv=cv2.__version__, seed=SEED,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print(VERS); json.dump(VERS, open("results/versoes_yolo.json", "w"), indent=1)
assert torch.cuda.is_available(), "Ative a GPU: Ambiente de execução > Alterar tipo > T4"

# ---- parâmetros do experimento (registrados em results/config_yolo.json) ----
CFG = dict(modelo="yolo11n.pt", imgsz=960, epochs=50, batch=16, patience=15, seed=SEED,
           n_pyro_pos=1800, n_pyro_neg=250,                    # amostra do Pyro-SDIS (positivos / negativos)
           aumento=dict(mosaic=0.5, fliplr=0.5, flipud=0.0, mixup=0.0, degrees=0.0, translate=0.1, scale=0.6, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3),
           conf_infer=0.25, iou_nms=0.7)
json.dump(CFG, open("results/config_yolo.json", "w"), indent=1); print(CFG)
""")
md("""
## 1. Dados externos
### 1.1 Pyro-SDIS v2.0 (automático)
Fumaça de câmeras florestais (parceiros do Pyronear), rótulos YOLO classe 0 = fumaça, **com negativos** (falsos alarmes: nuvens, neblina etc.). Licença Apache-2.0. Usamos uma amostra aleatória (semente 7) e dividimos por **parceiro/câmera**.
""")
code("""
from datasets import load_dataset
from pluma.dados_yolo import lista_labels_yolo, _escreve_label
OUT = "data/yolo"; rows = []
def amostra_pyro(n_pos, n_neg):
    got_pos, got_neg, itens = 0, 0, []
    for sp in ("train", "val"):                         # juntamos os dois e refazemos a divisão POR CÂMERA
        ds = load_dataset("pyronear/pyro-sdis", split=sp, streaming=True).shuffle(seed=SEED, buffer_size=3000)
        for ex in ds:
            caixas = lista_labels_yolo(ex["annotations"]); pos = len(caixas) > 0
            if pos and got_pos < n_pos // 2 + (n_pos % 2): itens.append((ex, caixas)); got_pos += 1
            elif (not pos) and got_neg < n_neg // 2: itens.append((ex, caixas)); got_neg += 1
            if got_pos >= n_pos // 2 and got_neg >= n_neg // 2: break
    return itens
t0 = time.time(); itens = amostra_pyro(CFG["n_pyro_pos"], CFG["n_pyro_neg"]); print(len(itens), "imagens Pyro em", int(time.time() - t0), "s")
grupos = sorted({f"{ex['partner']}/{ex['camera']}" for ex, _ in itens}); print(len(grupos), "grupos (parceiro/câmera)")
assert len(grupos) >= 5, "poucos grupos: aumente a amostra"
val_g = {g for g in grupos if int(hashlib.md5(g.encode()).hexdigest(), 16) % 5 == 0}        # ~20% dos GRUPOS vão para validação
for ex, caixas in itens:
    g = f"{ex['partner']}/{ex['camera']}"; sp = "val" if g in val_g else "train"
    nome = "pyro_" + os.path.splitext(os.path.basename(str(ex["image_name"])))[0]
    os.makedirs(f"{OUT}/images/{sp}", exist_ok=True); ex["image"].convert("RGB").save(f"{OUT}/images/{sp}/{nome}.jpg", quality=95)
    _escreve_label(f"{OUT}/labels/{sp}/{nome}.txt", caixas)
    rows.append(dict(fonte="pyro", arquivo=nome, split=sp, grupo=g, data=str(ex["date"]), n_caixas=len(caixas), negativo=int(len(caixas) == 0), W=ex["image"].width, H=ex["image"].height))
M_pyro = pd.DataFrame(rows); print(M_pyro.groupby("split").agg(imagens=("arquivo", "size"), grupos=("grupo", "nunique"), negativos=("negativo", "sum")))
""")
md("""
### 1.2 IJmond — fumaça **industrial** (download manual, CC BY 4.0)
É o conjunto mais parecido com a sua usina (chaminés/vapor industrial; 900 imagens 1920×1080 de 3 câmeras fixas). **Divisão (sem vazamento):** `hoogovens_6_7` e `kooks_1` → **teste** (câmeras que o treino nunca vê); `kooks_2` → treino/validação, dividido **por clipe** (as primeiras ~80% das imagens, em ordem de data, vão para treino e o restante para validação; um mesmo clipe nunca cai nos dois). As duas classes originais (`high-opacity-smoke`, `low-opacity-smoke`) viram uma só (`pluma`); imagens sem anotação viram negativos.
**Onde colocar:** no Google Drive, em `MyDrive/pluma/ijmond/`, ou o `.zip` baixado do figshare **ou** a pasta já descompactada (a que contém `test/_annotations.coco.json` e `test/images/`). A célula acha sozinha. Se a estrutura for outra, ela imprime o que encontrou: copie e me envie.
""")
code("""
from pluma.dados_yolo import coco_para_yolo
import zipfile
IJ_DRIVE = "/content/drive/MyDrive/pluma/ijmond"; IJ_LOCAL = "data/externo/ijmond"
USAR_IJMOND = True           # False = só Pyro-SDIS
M_ij = pd.DataFrame()
try:
    assert USAR_IJMOND, "IJmond desativado (USAR_IJMOND=False)"
    try:
        from google.colab import drive; drive.mount("/content/drive")
    except ImportError: pass
    ach = lambda raiz: [os.path.join(dp, f) for dp, _, fs in os.walk(raiz) for f in fs if f.lower().endswith("coco.json")]
    cocos = ach(IJ_DRIVE); IJ_SRC = IJ_DRIVE                              # (a) pasta já descompactada no Drive
    if not cocos:                                                          # (b) .zip(s): extrai só o JSON e as imagens (sem cropped/ e masks/)
        zips = glob.glob(f"{IJ_DRIVE}/**/*.zip", recursive=True); print("zips:", zips)
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    nl = n.lower()
                    if "cropped/" in nl or "/masks/" in nl or nl.startswith("masks/") or nl.endswith("/"): continue
                    if nl.endswith("coco.json") or nl.endswith((".jpg", ".jpeg", ".png")): zf.extract(n, IJ_LOCAL)
        cocos = ach(IJ_LOCAL); IJ_SRC = IJ_LOCAL
    print(len(cocos), "arquivo(s) COCO:", cocos[:4])
    assert cocos, f"nenhum *coco.json encontrado em {IJ_DRIVE}. Conteúdo: {os.listdir(IJ_DRIVE) if os.path.isdir(IJ_DRIVE) else 'pasta inexistente'}"
    def split_ij(fn):
        f = os.path.basename(fn).lower()
        if f.startswith("hoogovens"): return "test_ijmond", "hoogovens_6_7"
        if f.startswith("kooks_1"): return "test_ijmond", "kooks_1"
        return "kooks2", "kooks_2"
    tmp = coco_para_yolo(IJ_SRC, "data/yolo_tmp_ij", split_ij)
    assert len(tmp), "0 imagens convertidas: nomes do JSON não batem com os arquivos de imagem"
    tmp["orig"] = tmp.split; tmp["clipe"] = tmp.arquivo.str.split("_frame_").str[0]
    k2 = tmp[tmp.split == "kooks2"]; n2 = len(k2); acum = 0; clipes_tr = set()
    for c in sorted(k2.clipe.unique()):                                    # ordem de nome = ordem de data; 80% das imagens (por clipe) -> treino
        if acum < 0.8 * n2: clipes_tr.add(c); acum += int((k2.clipe == c).sum())
    tmp.loc[k2.index, "split"] = ["train" if c in clipes_tr else "val" for c in k2.clipe]
    tmp.loc[k2.index, "grupo"] = k2.clipe                                  # grupo = clipe: nenhum clipe aparece em treino E validação
    for r in tmp.itertuples():
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            os.makedirs(f"{OUT}/{kind}/{r.split}", exist_ok=True); shutil.copy(f"data/yolo_tmp_ij/{kind}/{r.orig}/{r.arquivo}{ext}", f"{OUT}/{kind}/{r.split}/{r.arquivo}{ext}")
    M_ij = tmp.drop(columns=["orig", "clipe"]); print(M_ij.groupby("split").agg(imagens=("arquivo", "size"), grupos=("grupo", "nunique"), caixas=("n_caixas", "sum"), negativos=("negativo", "sum")))
except Exception as e:
    print("IJmond NÃO usado (", type(e).__name__, e, ") -> treino/validação só com Pyro-SDIS; o único teste de fumaça industrial é o vídeo próprio.")
""")
md("""
### 1.3 Vídeo próprio — conjunto de TESTE
Usa `anotacoes/yolo/frame_XXX.txt` se existirem (**anotação manual**, recomendada: Roboflow/CVAT, classe única `pluma`). Caso contrário, usa caixas **automáticas** (envelope das máscaras clássicas) — **aproximadas, não são verdade de campo**.
""")
code("""
from pluma.dados_yolo import mascaras_para_yolo, checar_vazamento
dfv = pd.read_csv("results/metrics/atributos_por_quadro.csv").set_index("frame"); ids_ok = list(dfv.index[dfv.qc_ok])
manuais = sorted(glob.glob("anotacoes/yolo/frame_*.txt"))
if manuais:
    ROT_VIDEO = "MANUAL"; rows = []
    for p in manuais:
        nome = os.path.splitext(os.path.basename(p))[0]; os.makedirs(f"{OUT}/images/test_video", exist_ok=True); os.makedirs(f"{OUT}/labels/test_video", exist_ok=True)
        shutil.copy(f"data/frames/{nome}.jpg", f"{OUT}/images/test_video/{nome}.jpg"); shutil.copy(p, f"{OUT}/labels/test_video/{nome}.txt")
        rows.append(dict(fonte="video_proprio", arquivo=nome, split="test_video", grupo="sao_martinho_20261106", n_caixas=len(open(p).read().split("\\n")) - 1, negativo=0, W=1920, H=1080))
    M_vid = pd.DataFrame(rows)
else:
    ROT_VIDEO = "AUTOMATICA (aproximada)"; M_vid = mascaras_para_yolo("data/frames", "results/masks", OUT, ids_ok, split="test_video")
print("rótulos do vídeo:", ROT_VIDEO, "|", len(M_vid), "quadros")
MAN = pd.concat([M_pyro, M_ij, M_vid], ignore_index=True); checar_vazamento(MAN)
MAN.to_csv("results/metrics/manifesto_yolo.csv", index=False)
print(MAN.groupby(["split", "fonte"]).agg(imagens=("arquivo", "size"), grupos=("grupo", "nunique"), negativos=("negativo", "sum")))
print("OK: nenhum grupo (câmera/sequência) aparece em dois conjuntos.")
""")
md("## 2. Treinamento do YOLO\nRegistrados: versão do modelo/código, resolução (imgsz), épocas, sementes e **parâmetros de aumento de dados** (`results/config_yolo.json`; o Ultralytics também grava `args.yaml`).")
code("""
from ultralytics import YOLO
from pluma.dados_yolo import escreve_yaml
escreve_yaml("data/yolo/treino.yaml", OUT, "images/train", "images/val")
PROJ = os.path.abspath("results/yolo_treino")
model = YOLO(CFG["modelo"]); t0 = time.time()
model.train(data="data/yolo/treino.yaml", epochs=CFG["epochs"], imgsz=CFG["imgsz"], batch=CFG["batch"], seed=SEED, deterministic=True, patience=CFG["patience"],
            project=PROJ, name="yolo_pluma", exist_ok=True, workers=2, plots=True, **CFG["aumento"])
print("treino:", int(time.time() - t0), "s")
BEST = f"{PROJ}/yolo_pluma/weights/best.pt"; print(BEST, os.path.exists(BEST))
""")
code("""
r = pd.read_csv(f"{PROJ}/yolo_pluma/results.csv"); r.columns = [c.strip() for c in r.columns]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
ax[0].plot(r["epoch"], r["train/box_loss"], label="treino"); ax[0].plot(r["epoch"], r["val/box_loss"], label="validação"); ax[0].set_title("perda de caixa"); ax[0].legend()
ax[1].plot(r["epoch"], r["metrics/mAP50(B)"]); ax[1].set_title("mAP50 (validação externa)")
ax[2].plot(r["epoch"], r["metrics/precision(B)"], label="precisão"); ax[2].plot(r["epoch"], r["metrics/recall(B)"], label="recall"); ax[2].legend(); ax[2].set_title("P e R")
for a in ax: a.grid(alpha=.3); a.set_xlabel("época")
plt.tight_layout(); plt.savefig("results/figures/yolo_treino_curvas.png", dpi=140); plt.show()
print("épocas efetivas:", len(r), "| melhor mAP50 val:", round(r["metrics/mAP50(B)"].max(), 3))
""")
md("""
## 3. Avaliação
Conjuntos independentes do treino: **validação Pyro** (câmeras nunca vistas), **validação IJmond** (clipes posteriores da kooks_2: mesma câmera, outra data), **teste IJmond** (câmeras nunca vistas) e **o seu vídeo**. As métricas de precisão/recall do Ultralytics são calculadas no limiar de confiança que maximiza o F1.
⚠ No vídeo, com rótulos automáticos, as métricas medem concordância com a máscara clássica, não acurácia real.
""")
code("""
best = YOLO(BEST); linhas = []
def lista_val(nome_arq, imgs):
    p = os.path.abspath(f"data/yolo/{nome_arq}.txt"); open(p, "w").write("\\n".join(imgs)); return p
def avalia(nome, imgs, yaml_nome):
    if not imgs: print("sem imagens em", nome); return
    escreve_yaml(f"data/yolo/{yaml_nome}.yaml", OUT, "images/train", lista_val(yaml_nome, imgs))
    m = best.val(data=f"data/yolo/{yaml_nome}.yaml", split="val", imgsz=CFG["imgsz"], plots=False, verbose=False)
    linhas.append(dict(conjunto=nome, n_imagens=len(imgs), precisao=m.box.mp, recall=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map))
img = lambda sp, fonte=None: [os.path.abspath(f"{OUT}/images/{r.split}/{r.arquivo}.jpg") for r in MAN.itertuples() if r.split == sp and (fonte is None or r.fonte == fonte)]
avalia("validacao_pyro (câmeras inéditas)", img("val", "pyro"), "val_pyro")
avalia("validacao_ijmond (kooks_2, clipes posteriores)", img("val", "ijmond"), "val_ijmond")
avalia("teste_ijmond (câmeras inéditas: kooks_1 + hoogovens)", img("test_ijmond"), "test_ijmond")
avalia(f"video_proprio ({ROT_VIDEO})", img("test_video"), "test_video")
MET = pd.DataFrame(linhas).round(3); MET.to_csv("results/metrics/yolo_metricas.csv", index=False); MET
""")

code("""
# confusão com estruturas parecidas: taxa de falso alarme nos NEGATIVOS (Pyro: nuvens/neblina etc.)
neg = [f"{OUT}/images/val/{a}.jpg" for a in MAN[(MAN.split == "val") & (MAN.negativo == 1)].arquivo]
if neg:
    fa = sum(1 for r in best.predict(neg, imgsz=CFG["imgsz"], conf=CFG["conf_infer"], verbose=False, stream=True) if len(r.boxes) > 0)
    print(f"falsos alarmes em negativos de validação: {fa}/{len(neg)} = {100 * fa / len(neg):.1f}% (conf >= {CFG['conf_infer']})")
    pd.DataFrame([dict(n_negativos=len(neg), falsos_alarmes=fa, taxa=fa / len(neg))]).to_csv("results/metrics/yolo_falsos_alarmes_negativos.csv", index=False)
""")
md("## 4. Imagens com anotação × predição (vídeo próprio)\nVerde = anotação; vermelho = predição do YOLO (com confiança).")
code("""
def desenha(img, gt, pr):
    for (xc, yc, w, h) in gt:
        H, W = img.shape[:2]; cv2.rectangle(img, (int((xc - w / 2) * W), int((yc - h / 2) * H)), (int((xc + w / 2) * W), int((yc + h / 2) * H)), (0, 200, 0), 6)
    for (x1, y1, x2, y2, c) in pr:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 6); cv2.putText(img, f"{c:.2f}", (int(x1), max(int(y1) - 10, 30)), 0, 1.6, (0, 0, 255), 4)
    return img
from pluma.dados_yolo import lista_labels_yolo
fs = sorted(glob.glob(f"{OUT}/images/test_video/*.jpg")); esc = fs[::max(1, len(fs) // 6)][:6]
fig, axs = plt.subplots(2, 3, figsize=(15, 6.2))
for ax, p in zip(axs.ravel(), esc):
    im = cv2.imread(p); r0 = best.predict(p, imgsz=CFG["imgsz"], conf=CFG["conf_infer"], verbose=False)[0]
    pr = [(*b, c) for b, c in zip(r0.boxes.xyxy.cpu().numpy(), r0.boxes.conf.cpu().numpy())]
    gt = lista_labels_yolo(open(p.replace("images", "labels").replace(".jpg", ".txt")).read())
    ax.imshow(cv2.cvtColor(desenha(im, gt, pr), cv2.COLOR_BGR2RGB)); ax.set_title(os.path.basename(p), fontsize=8); ax.axis("off")
plt.suptitle(f"Anotação ({ROT_VIDEO}, verde) × predição YOLO (vermelho)"); plt.tight_layout(); plt.savefig("results/figures/yolo_video_anotacao_vs_predicao.png", dpi=130); plt.show()
""")
md("## 5. Inferência em TODOS os quadros do vídeo\nGera `results/metrics/deteccoes_video_yolo.csv` (usado como *prompt* de caixa pelo SAM 2 no notebook principal) e a taxa de quadros com detecção.")
code("""
linhas = []
for i in sorted(dfv.index):
    p = f"data/frames/frame_{i:03d}.jpg"; r0 = best.predict(p, imgsz=CFG["imgsz"], conf=0.10, iou=CFG["iou_nms"], verbose=False)[0]
    bx = r0.boxes.xyxy.cpu().numpy(); cf = r0.boxes.conf.cpu().numpy(); k = int(np.argmax(cf)) if len(cf) else None
    linhas.append(dict(frame=i, qc_ok=bool(dfv.qc_ok[i]), n_caixas_conf10=len(cf), n_caixas_conf25=int((cf >= CFG["conf_infer"]).sum()),
                       conf=float(cf[k]) if k is not None else np.nan, x1=bx[k][0] if k is not None else np.nan, y1=bx[k][1] if k is not None else np.nan,
                       x2=bx[k][2] if k is not None else np.nan, y2=bx[k][3] if k is not None else np.nan))
DET = pd.DataFrame(linhas); DET.to_csv("results/metrics/deteccoes_video_yolo.csv", index=False)
v = DET[DET.qc_ok]; print(f"quadros válidos com detecção (conf>=0,25): {(v.n_caixas_conf25 > 0).sum()}/{len(v)} = {100 * (v.n_caixas_conf25 > 0).mean():.1f}%")
""")
md("## 6. Salvar pesos e registro (baixe e suba ao GitHub)")
code("""
shutil.copy(BEST, "models/best.pt")
info = dict(versoes=VERS, config=CFG, sha256_best=hashlib.sha256(open("models/best.pt", "rb").read()).hexdigest(), tamanho_mb=round(os.path.getsize("models/best.pt") / 1e6, 2),
            rotulos_video=ROT_VIDEO, usou_ijmond=bool(len(M_ij)), n_imagens=MAN.groupby("split").size().to_dict(), ts=time.strftime("%Y-%m-%d %H:%M:%S"))
json.dump(info, open("models/pesos_info.json", "w"), indent=1); print(info)
shutil.copy(f"{PROJ}/yolo_pluma/args.yaml", "results/yolo_args.yaml"); shutil.copy(f"{PROJ}/yolo_pluma/results.csv", "results/metrics/yolo_treino_results.csv")
from google.colab import files
os.makedirs("saida_yolo", exist_ok=True)
for p in ("models/best.pt", "models/pesos_info.json", "results/config_yolo.json", "results/versoes_yolo.json", "results/yolo_args.yaml"): shutil.copy(p, "saida_yolo/")
for p in glob.glob("results/metrics/yolo_*.csv") + ["results/metrics/manifesto_yolo.csv", "results/metrics/deteccoes_video_yolo.csv"] + glob.glob("results/figures/yolo_*.png"): shutil.copy(p, "saida_yolo/")
shutil.make_archive("/content/saida_yolo", "zip", "saida_yolo"); files.download("/content/saida_yolo.zip")
""")
cells = []
for t, s in C:
    L = s.split("\n"); src = [l + "\n" for l in L[:-1]] + [L[-1]]
    c = {"cell_type": t, "metadata": {}, "source": src}
    if t == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpu_type": "T4"}}, "nbformat": 4, "nbformat_minor": 5},
          open("notebooks/02_treino_yolo_colab.ipynb", "w"), indent=1, ensure_ascii=False)
for t, s in C:
    if t == "code": ast.parse("\n".join(l for l in s.split("\n") if not l.strip().startswith("!")))
print("ok", len(cells))
