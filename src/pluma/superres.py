"""Experimento de super-resolução: degradar -> ampliar -> comparar com o original.

Métodos: vizinho, bilinear, bicúbica, Lanczos e EDSR (rede neural treinada em DIV2K, via OpenCV dnn_superres;
pesos .pb do repositório público Saafke/EDSR_Tensorflow). O Real-ESRGAN pode ser usado no Colab (veja o notebook).
Aviso do enunciado: SR não recupera detalhes reais e pode criar artefatos -> mantenha pares original/ampliada.
"""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim

_INTERP = {"vizinho": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubica": cv2.INTER_CUBIC,
           "lanczos": cv2.INTER_LANCZOS4}
_EDSR = {}


def degradar(img, fator):
    h, w = img.shape[:2]
    return cv2.resize(img, (w // fator, h // fator), interpolation=cv2.INTER_AREA)


def ampliar(lr, tamanho_wh, metodo, fator=3, pesos_edsr=None):
    W, H = tamanho_wh
    if metodo in _INTERP:
        return cv2.resize(lr, (W, H), interpolation=_INTERP[metodo])
    if metodo == "edsr":
        key = (pesos_edsr, fator)
        if key not in _EDSR:
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(pesos_edsr)
            sr.setModel("edsr", fator)
            _EDSR[key] = sr
        out = _EDSR[key].upsample(lr)
        return out if out.shape[1::-1] == (W, H) else cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC)
    raise ValueError(metodo)


def fidelidade(a_bgr, b_bgr):
    ga = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY)
    return dict(psnr=float(_psnr(ga, gb, data_range=255)), ssim=float(_ssim(ga, gb, data_range=255)))


def energia_alta_freq(img_bgr, mask=None):
    """Variância do Laplaciano (nitidez). Se mask for dada, mede só na borda da pluma (dilatada)."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    if mask is not None and mask.any():
        borda = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) - cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8))
        if borda.any():
            return float(lap[borda > 0].var())
    return float(lap.var())
