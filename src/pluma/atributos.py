"""Atributos visuais APARENTES de uma máscara (em pixels / proporções; sem calibração de câmera).

Convenções (imagem com y para baixo):
  area_px, frac_area          : área e fração da imagem ocupada
  w_px, h_px, razao_wh        : largura, altura e razão largura/altura da caixa da máscara
  cx, cy                      : centroide
  incl_eixo_deg               : inclinação do eixo principal (PCA) em relação à HORIZONTAL, 0..90
  alongamento                 : razão entre autovalores (>=1; 1 = redondo)
  dx_fonte_px, dy_fonte_px    : centroide menos a posição da fonte (dx>0 = à direita; dy>0 = acima da fonte)
  dir_fonte_deg               : direção fonte->centroide no plano da imagem (0 = direita, 90 = cima, 180 = esquerda)
A posição da fonte (src_x, src_y) precisa ser marcada à mão em cada câmera.
"""
import cv2
import numpy as np


def atributos_mascara(mask, src=None):
    m = (mask > 0).astype(np.uint8)
    H, W = m.shape
    ys, xs = np.nonzero(m)
    if len(xs) < 5:
        return dict(area_px=0, frac_area=0.0, w_px=np.nan, h_px=np.nan, razao_wh=np.nan, cx=np.nan, cy=np.nan,
                    incl_eixo_deg=np.nan, alongamento=np.nan, dx_fonte_px=np.nan, dy_fonte_px=np.nan, dir_fonte_deg=np.nan)
    cx, cy = float(xs.mean()), float(ys.mean())
    w_, h_ = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    cov = np.cov(np.stack([xs - cx, -(ys - cy)]))              # y para cima
    val, vec = np.linalg.eigh(cov)
    v = vec[:, 1]
    incl = float(np.degrees(np.arctan2(abs(v[1]), abs(v[0]))))
    out = dict(area_px=int(len(xs)), frac_area=len(xs) / (W * H), w_px=w_, h_px=h_, razao_wh=w_ / h_, cx=cx, cy=cy,
               incl_eixo_deg=incl, alongamento=float(np.sqrt(val[1] / max(val[0], 1e-9))))
    if src is not None:
        dx, dy = cx - src[0], src[1] - cy
        out.update(dx_fonte_px=float(dx), dy_fonte_px=float(dy), dir_fonte_deg=float(np.degrees(np.arctan2(dy, dx)) % 360))
    else:
        out.update(dx_fonte_px=np.nan, dy_fonte_px=np.nan, dir_fonte_deg=np.nan)
    return out
