"""Etapa 2: controle de qualidade, atributos finais, deslocamentos entre quadros (câmera estabilizada), ERA5 e figuras."""
import sys, json, calendar, datetime as dt
sys.path.insert(0, "src")
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pluma.atributos import atributos_mascara
from pluma.era5_nc import Era5, vel, dir_para, dir_de, cam_comp

META = json.load(open("data/metadados.json")); df = pd.read_csv("results/metrics/atributos_por_quadro.csv"); M = np.load("results/metrics/camera_M.npy")
H, W = 1080, 1920
# ---------- 1) recorte geométrico (tira o corpo da chaminé) e atributos finais ----------
masks, rows = {}, []
for r in df.itertuples():
    m = cv2.imread(f"results/masks/mascara_frame_{r.frame:03d}.png", 0) > 0
    corte = max(r.src1_y, r.src2_y) + 25
    m[int(corte):] = False
    x0 = int(r.src1_x) - 50; m[int(r.src1_y) + 20:, max(x0, 0):int(r.src1_x) + 50] = False
    n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); keep = np.zeros_like(m)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= 6000: keep[lb == k] = True
    masks[r.frame] = keep; cv2.imwrite(f"results/masks/mascara_frame_{r.frame:03d}.png", keep.astype(np.uint8) * 255)
    a = atributos_mascara(keep, (r.src1_x, r.src1_y)); a["frame"] = r.frame; rows.append(a)
A = pd.DataFrame(rows).set_index("frame"); df = df.set_index("frame"); df[A.columns] = A
# ---------- 2) controle de qualidade ----------
med = df.area_px.median()
df["qc_camera"] = df.cam_dy_ref.abs() <= 150            # câmera inclinou demais: modelo de céu/horizonte deixa de valer
df["qc_area"] = (df.area_px > 2.5 * med) | (df.area_px < 0.35 * med)
df["qc_ok"] = df.qc_camera & df.qc_area.eq(False)
print("quadros:", len(df), "| válidos:", int(df.qc_ok.sum()), "| reprovados:", df.index[~df.qc_ok].tolist())
df.reset_index().to_csv("results/metrics/atributos_por_quadro.csv", index=False)
V = df[df.qc_ok]
# ---------- 3) deslocamentos entre quadros consecutivos (máscaras levadas ao quadro de referência) ----------
def para_ref(m, i): return cv2.warpAffine(m.astype(np.uint8), M[i][:2], (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
des = []
for i in range(1, len(df)):
    if not (df.qc_ok[i] and df.qc_ok[i - 1]): continue
    a, b = para_ref(masks[i - 1], i - 1), para_ref(masks[i], i)
    ca, cb = np.array(np.nonzero(a))[::-1].mean(1), np.array(np.nonzero(b))[::-1].mean(1)
    iou = (a & b).sum() / max((a | b).sum(), 1); d = float(np.hypot(*(cb - ca)))
    des.append(dict(frame=i, iou=iou, desloc_centroide_px=d, vel_aparente_px_s=d / META["intervalo_s"], dx_px=cb[0] - ca[0], dy_px=cb[1] - ca[1], associado=bool(iou >= 0.3 and d <= 100)))
D = pd.DataFrame(des); D.to_csv("results/metrics/deslocamentos_temporais.csv", index=False)
res_des = dict(pares=len(D), associados=int(D.associado.sum()), iou_mediano=float(D.iou.median()), desloc_mediano_px=float(D.desloc_centroide_px.median()),
               vel_aparente_mediana_px_s=float(D.vel_aparente_px_s.median()), vel_aparente_p90_px_s=float(D.vel_aparente_px_s.quantile(.9)))
# ---------- 4) ERA5 ----------
e = Era5("data/meteorologia/era5_pradopolis_2026-11-06.nc")
la, lo, az = META["cam_lat"], META["cam_lon"], META["cam_az"]
ts = e.t; u, v, T = e.at(la, lo, ts)
era = pd.DataFrame(dict(utc=[dt.datetime.fromtimestamp(int(x), dt.timezone.utc).strftime("%Y-%m-%d %H:%M") for x in ts], local=[dt.datetime.fromtimestamp(int(x) - 10800, dt.timezone.utc).strftime("%H:%M") for x in ts],
                        u10=u, v10=v, vel_ms=vel(u, v), vel_kmh=vel(u, v) * 3.6, dir_para=dir_para(u, v), dir_de=dir_de(u, v), t2m_C=T))
era["cruzado_ms"], era["ao_longo_ms"] = cam_comp(u, v, az); era.round(3).to_csv("results/metrics/dados_era5.csv", index=False)
ep = META["inicio_epoch_utc"]; u0, v0, T0 = [float(x[0]) for x in e.at(la, lo, ep)]; c0, a0 = cam_comp(u0, v0, az)
cel = [(i, j) for i in range(4) for j in range(4)]
# comparação com a imagem: direção fonte->centroide e deslocamento horizontal normalizado
dx_n = (V.dx_fonte_px / W); dirimg = V.dir_fonte_deg
sens = [dict(az_camera=a_, cruzado_ms=float(cam_comp(u0, v0, a_)[0]), ao_longo_ms=float(cam_comp(u0, v0, a_)[1])) for a_ in (76, 86, 96, 106, 116)]
pd.DataFrame(sens).round(3).to_csv("results/metrics/sensibilidade_azimute.csv", index=False)
resumo = dict(instante_utc="2026-11-06 17:00 (14:00 local)", u=u0, v=v0, vel_ms=float(vel(u0, v0)), vel_kmh=float(vel(u0, v0) * 3.6), dir_para=float(dir_para(u0, v0)), dir_de=float(dir_de(u0, v0)), t2m_C=T0,
              cam_az=az, cruzado_ms=float(c0), ao_longo_ms=float(a0), dx_fonte_norm_mediano=float(dx_n.median()), dx_fonte_norm_iqr=[float(dx_n.quantile(.25)), float(dx_n.quantile(.75))],
              dir_imagem_mediana_deg=float(dirimg.median()), incl_eixo_mediana_deg=float(V.incl_eixo_deg.median()), n_quadros_validos=int(len(V)),
              sinal_concorda=bool(np.sign(c0) == np.sign(dx_n.median())), **{f"des_{k}": v for k, v in res_des.items()})
pd.DataFrame([resumo]).round(3).T.to_csv("results/metrics/resumo_era5.csv", header=["valor"]); json.dump(resumo, open("results/metrics/resumo_era5.json", "w"), indent=1, default=float)
print(json.dumps(resumo, indent=1, default=float))
# resumo dos atributos
cols = ["area_px", "frac_area", "w_px", "h_px", "razao_wh", "cx", "cy", "incl_eixo_deg", "alongamento", "dx_fonte_px", "dy_fonte_px", "dir_fonte_deg"]
V[cols].describe().round(3).to_csv("results/metrics/caracterizacao_pluma.csv")
# ---------- 5) figuras ----------
plt.rcParams.update({"font.size": 9})
from pluma.viz import sobrepor
ids = [int(V.index[len(V) // 8]), int(V.index[len(V) // 2]), int(V.index[-4])]
fig, axs = plt.subplots(3, 3, figsize=(13, 8.3))
for i, ax in zip(ids, axs):
    im = cv2.cvtColor(cv2.imread(f"data/frames/frame_{i:03d}.jpg"), cv2.COLOR_BGR2RGB); m = masks[i]
    ax[0].imshow(im); ax[0].set_title(f"Imagem original — quadro {i} (t = {i * META['intervalo_s']:.1f} s)", fontsize=8)
    ax[1].imshow(m * 255, cmap="gray"); ax[1].set_title("Máscara binária (método clássico)", fontsize=8); ax[2].imshow(sobrepor(im, m)); ax[2].set_title(f"Máscara sobreposta — área {df.frac_area[i] * 100:.1f}%", fontsize=8)
    for a in ax: a.axis("off")
fig.tight_layout(); fig.savefig("results/figures/triptico_quadros.png", dpi=140); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); t = df.t_video_s
ax[0].plot(t, df.cam_dx_ref, label="dx"); ax[0].plot(t, df.cam_dy_ref, label="dy"); ax[0].axhline(150, ls=":", c="r"); ax[0].axhline(-150, ls=":", c="r")
for i in df.index[~df.qc_ok]: ax[0].axvspan(t[i] - .25, t[i] + .25, color="red", alpha=.25)
ax[0].set_xlabel("tempo (s)"); ax[0].set_ylabel("deslocamento da câmera (px)"); ax[0].legend(); ax[0].set_title("Movimento da câmera (mão livre) — vermelho = quadro reprovado", fontsize=8)
ax[1].plot(t, df.inliers_orb); ax[1].set_xlabel("tempo (s)"); ax[1].set_ylabel("inliers ORB/RANSAC"); ax[1].set_title("Qualidade do alinhamento", fontsize=8)
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/figures/camera_movimento.png", dpi=140); plt.close()
fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
ax[0].plot(V.t_video_s, V.frac_area * 100, "o-", ms=3); ax[0].set_ylabel("área da máscara (% da imagem)")
ax[1].plot(V.t_video_s, V.dx_fonte_px / W, "o-", ms=3, c="tab:red"); ax[1].axhline(0, c="k", lw=.5); ax[1].set_ylabel("dx da fonte / largura")
ax[2].plot(V.t_video_s, V.incl_eixo_deg, "o-", ms=3, c="tab:purple"); ax[2].set_ylabel("inclinação do eixo (°)"); ax[2].set_xlabel("tempo (s)")
for a in ax: a.grid(alpha=.3)
ax[0].set_title("Atributos aparentes por quadro (quadros válidos)", fontsize=9); fig.tight_layout(); fig.savefig("results/figures/atributos_tempo.png", dpi=140); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
ax[0].plot(D.frame * META["intervalo_s"], D.iou, "o-", ms=3); ax[0].set_ylabel("IoU entre quadros consecutivos"); ax[0].axhline(.3, ls=":", c="r")
ax[1].plot(D.frame * META["intervalo_s"], D.vel_aparente_px_s, "o-", ms=3, c="tab:green"); ax[1].set_ylabel("deslocamento do centroide (px/s)")
ax[2].scatter(D.dx_px, D.dy_px, s=12); ax[2].axhline(0, c="k", lw=.5); ax[2].axvline(0, c="k", lw=.5); ax[2].set_xlabel("dx (px)"); ax[2].set_ylabel("dy (px; + = para baixo)"); ax[2].invert_yaxis()
for a in ax[:2]: a.set_xlabel("tempo (s)")
for a in ax: a.grid(alpha=.3)
fig.suptitle("Deslocamentos aparentes (câmera estabilizada) — NÃO são velocidade do vento", fontsize=9); fig.tight_layout(); fig.savefig("results/figures/deslocamentos.png", dpi=140); plt.close()
# ERA5: vetores na grade + série + bússola
fig = plt.figure(figsize=(13, 4.2)); a1 = fig.add_subplot(1, 3, 1); LON, LAT = np.meshgrid(e.lon, e.lat); k = int(np.argmin(abs(e.t - ep)))
a1.quiver(LON, LAT, e.u[k], e.v[k], color="tab:blue", angles="xy", scale_units="xy", scale=2, width=.01); a1.plot(lo, la, "r*", ms=14, label="câmera/usina")
a1.quiver(lo, la, np.sin(np.radians(az)) * .35, np.cos(np.radians(az)) * .35, color="r", angles="xy", scale_units="xy", scale=1, width=.01, label=f"direção da câmera ({az:.0f}°)")
a1.set_title("ERA5 u10/v10 às 17:00 UTC (grade 0,25°)", fontsize=8); a1.legend(fontsize=7); a1.set_xlabel("longitude"); a1.set_ylabel("latitude"); a1.set_aspect("equal"); a1.grid(alpha=.3)
a2 = fig.add_subplot(1, 3, 2); a2.plot(era.local, era.vel_ms, "o-", label="velocidade (m/s)"); a2.axvline("14:00", c="r", ls="--"); a2.set_ylabel("m/s"); a2.tick_params(axis="x", rotation=60)
a2b = a2.twinx(); a2b.plot(era.local, era.t2m_C, "s-", c="tab:orange", ms=3); a2b.set_ylabel("t2m (°C)", color="tab:orange"); a2.set_title("Vento 10 m e temperatura (hora local)", fontsize=8); a2.grid(alpha=.3)
a3 = fig.add_subplot(1, 3, 3, projection="polar"); a3.set_theta_zero_location("N"); a3.set_theta_direction(-1)
a3.annotate("", xy=(np.radians(resumo["dir_para"]), resumo["vel_ms"]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2)); a3.plot([np.radians(az)] * 2, [0, 1.6], "r-", lw=2, label="câmera")
a3.plot([np.radians(az + 90)] * 2, [0, 1.6], "r:", label="direita da imagem"); a3.set_rmax(1.6); a3.set_title("Vento (para onde vai) × câmera", fontsize=8); a3.legend(fontsize=6, loc="upper left", bbox_to_anchor=(-0.35, 1.05))
fig.tight_layout(); fig.savefig("results/figures/era5_vento.png", dpi=140); plt.close()
print("ok")
