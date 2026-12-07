"""Deslocamento aparente entre quadros consecutivos (câmera estabilizada).

Δc_t = c_{t+1} − c_t  (pixels, no quadro de referência). Não é velocidade do vento nem trajetória física.
Períodos sem máscara válida ficam EXPLÍCITOS (linha com associado=False e motivo), sem interpolar trajetória.
"""
import cv2
import numpy as np
import pandas as pd


def _para_ref(m, Mi, shape):
    H, W = shape
    return cv2.warpAffine(m.astype(np.uint8), Mi[:2], (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0


def deslocamentos(masks, M, validos, dt, shape=(1080, 1920), iou_min=0.3, dist_max=100):
    """masks: dict frame->máscara bool; M: [n,3,3] (quadro i -> referência); validos: conjunto de quadros válidos."""
    linhas = []
    ks = sorted(masks)
    for i in range(1, max(ks) + 1):
        if i - 1 not in masks or i not in masks:
            linhas.append(dict(frame=i, associado=False, motivo="sem_mascara", iou=np.nan, desloc_px=np.nan, dx_px=np.nan, dy_px=np.nan, vel_aparente_px_s=np.nan)); continue
        if not (i in validos and (i - 1) in validos):
            linhas.append(dict(frame=i, associado=False, motivo="quadro_reprovado_qc", iou=np.nan, desloc_px=np.nan, dx_px=np.nan, dy_px=np.nan, vel_aparente_px_s=np.nan)); continue
        a, b = _para_ref(masks[i - 1], M[i - 1], shape), _para_ref(masks[i], M[i], shape)
        if a.sum() < 50 or b.sum() < 50:
            linhas.append(dict(frame=i, associado=False, motivo="mascara_vazia", iou=np.nan, desloc_px=np.nan, dx_px=np.nan, dy_px=np.nan, vel_aparente_px_s=np.nan)); continue
        ca, cb = np.array(np.nonzero(a))[::-1].mean(1), np.array(np.nonzero(b))[::-1].mean(1)
        iou = (a & b).sum() / max((a | b).sum(), 1); d = float(np.hypot(*(cb - ca)))
        ok = bool(iou >= iou_min and d <= dist_max)
        linhas.append(dict(frame=i, associado=ok, motivo="ok" if ok else "criterio_iou_ou_distancia", iou=float(iou), desloc_px=d, dx_px=float(cb[0] - ca[0]), dy_px=float(cb[1] - ca[1]), vel_aparente_px_s=d / dt))
    return pd.DataFrame(linhas)
