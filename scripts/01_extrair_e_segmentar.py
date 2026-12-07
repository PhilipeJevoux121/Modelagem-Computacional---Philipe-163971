"""Etapa 1: extrai quadros do vídeo REAL (2 por segundo), estima o movimento da câmera, segmenta a pluma (clássico) e mede atributos."""
import sys, os, json
sys.path.insert(0, "src")
import cv2, numpy as np, pandas as pd
from pluma.segmentacao_real import estimar_camera, segmentar_pluma
from pluma.atributos import atributos_mascara

VIDEO = "data/video/usina_sao_martinho_20261106.mp4"; META = json.load(open("data/metadados.json"))
os.makedirs("data/frames", exist_ok=True); os.makedirs("results/masks", exist_ok=True)
cap = cv2.VideoCapture(VIDEO); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); dur = n / fps
rows, imgs, k = [], [], 0
while k * META["intervalo_s"] <= dur - 0.2:
    cap.set(cv2.CAP_PROP_POS_MSEC, k * META["intervalo_s"] * 1000); ok, im = cap.read()
    if not ok: break
    p = f"data/frames/frame_{k:03d}.jpg"; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 95]); imgs.append(im); rows.append(dict(frame=k, t_video_s=k * META["intervalo_s"], arquivo=p)); k += 1
print(len(imgs), "quadros", imgs[0].shape)
M, inl = estimar_camera([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in imgs])
print("inliers ORB: min", inl[1:].min(), "mediana", int(np.median(inl[1:])), "| escala", round(min(np.hypot(m[0, 0], m[1, 0]) for m in M), 3), round(max(np.hypot(m[0, 0], m[1, 0]) for m in M), 3))
H, W = imgs[0].shape[:2]; S0 = [np.array(s + [1.0]) for s in META["fontes_ref_xy"]]; HOR0 = META["horizonte_ref_y"]
for i, (r, im) in enumerate(zip(rows, imgs)):
    Mi = np.linalg.inv(M[i])
    src = [tuple((Mi @ s)[:2]) for s in S0]; hy = (Mi @ np.array([W / 2, HOR0, 1.0]))[1]
    m = segmentar_pluma(im, hy, src, x_min=src[0][0] - 60)
    cv2.imwrite(f"results/masks/mascara_frame_{i:03d}.png", m.astype(np.uint8) * 255)
    at = atributos_mascara(m, src[0])
    r.update(at); r.update(src1_x=src[0][0], src1_y=src[0][1], src2_x=src[1][0], src2_y=src[1][1], cam_dx_ref=M[i][0, 2], cam_dy_ref=M[i][1, 2], inliers_orb=int(inl[i]),
             epoch=META["inicio_epoch_utc"] + r["t_video_s"])
    if i % 10 == 0: print("quadro", i, "área %", round(at["frac_area"] * 100, 1))
df = pd.DataFrame(rows); df.to_csv("results/metrics/atributos_por_quadro.csv", index=False)
np.save("results/metrics/camera_M.npy", M); print(df[["area_px", "frac_area", "dx_fonte_px", "incl_eixo_deg"]].describe().round(2))
