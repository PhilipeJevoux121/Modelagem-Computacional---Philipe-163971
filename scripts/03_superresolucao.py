"""Etapa 3: super-resolução nos quadros REAIS (degrada x3 -> amplia -> compara com e sem SR nas MESMAS imagens).
Referência = máscara clássica no quadro original (não é verdade de campo). Mede também fidelidade (PSNR/SSIM) e nitidez de borda."""
import sys, json, time, os
sys.path.insert(0, "src")
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pluma.segmentacao_real import segmentar_pluma
from pluma.atributos import atributos_mascara
from pluma.superres import degradar, ampliar, fidelidade, energia_alta_freq
cv2.setNumThreads(2)
EDSR = sys.argv[1] if len(sys.argv) > 1 else "EDSR_x3.pb"; FATOR = 3
META = json.load(open("data/metadados.json")); df = pd.read_csv("results/metrics/atributos_por_quadro.csv").set_index("frame"); M = np.load("results/metrics/camera_M.npy")
H, W = 1080, 1920; HOR0 = META["horizonte_ref_y"]
ids = [i for i in df.index[df.qc_ok]][::3]; print(len(ids), "quadros:", ids, flush=True)
VAR = ["original", "baixa_res", "bilinear", "bicubica", "lanczos", "edsr"]
os.makedirs("results/sr", exist_ok=True); linhas = []; t0 = time.time(); amostras = {}
def seg(im, i):
    Mi = np.linalg.inv(M[i]); src = [tuple((Mi @ np.array(s + [1.0]))[:2]) for s in META["fontes_ref_xy"]]; hy = (Mi @ np.array([W / 2, HOR0, 1.0]))[1]
    return segmentar_pluma(im, hy, src, x_min=src[0][0] - 60), src
for i in ids:
    im = cv2.imread(f"data/frames/frame_{i:03d}.jpg"); lr = degradar(im, FATOR)
    ims = {"original": im, "baixa_res": cv2.resize(lr, (W, H), interpolation=cv2.INTER_NEAREST)}     # 'baixa_res': só repete pixels (sem SR)
    for m in ("bilinear", "bicubica", "lanczos", "edsr"): ims[m] = ampliar(lr, (W, H), m, FATOR, EDSR)
    ref, src = seg(im, i)
    corte = max(src[0][1], src[1][1]) + 25
    ref[int(corte):] = False
    a_ref = atributos_mascara(ref, src[0])
    for v in VAR:
        m = ref if v == "original" else seg(ims[v], i)[0]
        m = m.copy(); m[int(corte):] = False
        iou = (m & ref).sum() / max((m | ref).sum(), 1); a = atributos_mascara(m, src[0]); f = fidelidade(im, ims[v]) if v != "original" else dict(psnr=np.nan, ssim=1.0)
        linhas.append(dict(frame=i, metodo=v, iou_vs_original=float(iou), area_rel=a["area_px"] / max(a_ref["area_px"], 1), erro_dx_px=a["dx_fonte_px"] - a_ref["dx_fonte_px"],
                           erro_incl_deg=a["incl_eixo_deg"] - a_ref["incl_eixo_deg"], psnr=f["psnr"], ssim=f["ssim"], nitidez_borda=energia_alta_freq(ims[v], ref)))
    if i == ids[len(ids) // 2]: amostras = {v: ims[v] for v in VAR}; amostras["_mask"] = ref; amostras["_i"] = i
    print(f"quadro {i} ok  {time.time() - t0:.0f}s", flush=True)
R = pd.DataFrame(linhas); R.to_csv("results/metrics/superres_por_quadro.csv", index=False)
S = R.groupby("metodo").agg(iou_med=("iou_vs_original", "mean"), area_rel_med=("area_rel", "median"), erro_dx_abs_med_px=("erro_dx_px", lambda x: x.abs().median()),
                            erro_incl_abs_med_deg=("erro_incl_deg", lambda x: x.abs().median()), psnr=("psnr", "mean"), ssim=("ssim", "mean"), nitidez_borda=("nitidez_borda", "mean")).reindex(VAR)
S.round(3).to_csv("results/metrics/superres_resumo.csv"); print(S.round(3).to_string())
# figura: recorte na borda da pluma + mapa de erro
im0 = amostras["original"]; m0 = amostras["_mask"]; ys, xs = np.nonzero(m0); cy, cx = int(np.median(ys)), int(np.percentile(xs, 30)); s = 110
y0, x0 = max(cy - s, 0), max(cx - s, 0)
fig, ax = plt.subplots(2, 6, figsize=(15, 5.3))
for k, v in enumerate(VAR):
    a = amostras[v]; ax[0, k].imshow(cv2.cvtColor(a[y0:y0 + 2 * s, x0:x0 + 2 * s], cv2.COLOR_BGR2RGB)); ax[0, k].set_title(v, fontsize=9)
    ax[1, k].imshow(np.abs(a.astype(float) - im0.astype(float)).mean(2)[y0:y0 + 2 * s, x0:x0 + 2 * s], cmap="magma", vmin=0, vmax=20); ax[1, k].set_title("|erro| vs original", fontsize=8)
    for r in (0, 1): ax[r, k].axis("off")
fig.suptitle(f"Super-resolução ×{FATOR} em quadro real (quadro {amostras['_i']}): recorte e erro", fontsize=10); fig.tight_layout(); fig.savefig("results/figures/super_resolucao_recortes.png", dpi=140); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
for a, col, t in zip(ax, ["iou_med", "psnr", "erro_dx_abs_med_px"], ["IoU da máscara vs máscara no original", "PSNR (dB)", "erro mediano |dx| (px)"]):
    d = S[col]; a.bar(d.index, d.values, color=["#999"] + ["#1f77b4"] * 5); a.set_title(t, fontsize=9); a.tick_params(axis="x", rotation=30, labelsize=7); a.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig("results/figures/super_resolucao_metricas.png", dpi=140); print("fim", int(time.time() - t0), "s")
