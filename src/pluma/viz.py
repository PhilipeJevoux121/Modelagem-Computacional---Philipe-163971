"""Figuras: tríptico (original | máscara binária | sobreposição), montagens e utilitários."""
import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COR = np.array([30, 144, 255]) / 255.0


def sobrepor(img_rgb, mask, alpha=0.55, borda=True):
    out = img_rgb.astype(np.float32) / 255.0
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * COR
    if borda:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        o8 = (out * 255).astype(np.uint8)
        cv2.drawContours(o8, cnts, -1, (255, 255, 255), 2)
        out = o8.astype(np.float32) / 255.0
    return out


def triptico(img_bgr, mask, titulo="", box=None, axs=None, fs=9):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if axs is None:
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    axs[0].imshow(rgb)
    axs[0].set_title("Imagem original" + (f" — {titulo}" if titulo else ""), fontsize=fs)
    axs[1].imshow(mask.astype(np.uint8) * 255, cmap="gray", vmin=0, vmax=255)
    axs[1].set_title("Máscara binária", fontsize=fs)
    axs[2].imshow(sobrepor(rgb, mask))
    axs[2].set_title("Máscara sobreposta", fontsize=fs)
    if box is not None:
        x1, y1, x2, y2 = box
        axs[2].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, ec="lime", fc="none", lw=1.5))
    for a in axs:
        a.axis("off")
    return axs
