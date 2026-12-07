"""Segmentação CLÁSSICA de fumaça (usada quando SAM 2 não está disponível) e alinhamento de câmera em mão.

Método (sem aprendizado): (1) modelo robusto do céu = polinômio 2D por canal Lab, ajustado só nos pixels "de céu";
(2) fumaça = resíduo de cor alto em relação a esse modelo (histerese: forte > hi, fraca > lo se tocar uma forte);
(3) GrabCut refina; (4) mantém só os componentes ligados às chaminés (sementes) e à direita da chaminé principal.
Limitação conhecida: captura bem o núcleo branco e denso; subestima fumaça fina e acinzentada (baixo contraste).
"""
import cv2
import numpy as np


def sky_resid(img, iters=4):
    H, W = img.shape[:2]
    small = cv2.resize(img, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]; x, y = xx / w, yy / h
    X = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
    cand = (y < .58).reshape(-1) & (lab[..., 0].reshape(-1) > 60); w_ = cand.copy()
    for _ in range(iters):
        P = np.stack([X @ np.linalg.lstsq(X[w_], lab[..., c].reshape(-1)[w_], rcond=None)[0] for c in range(3)], -1)
        d = np.linalg.norm(lab.reshape(-1, 3) - P, axis=1); w_ = cand & (d < max(np.percentile(d[cand], 70), 4))
    return cv2.resize(d.reshape(h, w), (W, H)), cv2.resize(lab[..., 0], (W, H))


def estimar_camera(frames_gray, orb_n=3000):
    """Similaridade (translação+rotação+escala) de cada quadro para o quadro 0, por ORB+RANSAC em cadeia.
    Usa só a metade inferior (árvores/construções: pontos fixos no mundo). Retorna (M[n,3,3], inliers[n])."""
    H = frames_gray[0].shape[0]; orb = cv2.ORB_create(orb_n, fastThreshold=10); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    F = []
    for g in frames_gray:
        m = np.zeros_like(g); m[int(H * .5):] = 255; F.append(orb.detectAndCompute(g, m))
    M, inl = [np.eye(3)], [0]
    for i in range(1, len(F)):
        (k0, d0), (k1, d1) = F[i - 1], F[i]
        ms = sorted(bf.match(d1, d0), key=lambda m: m.distance)[:600]
        a = np.float32([k1[m.queryIdx].pt for m in ms]); b = np.float32([k0[m.trainIdx].pt for m in ms])
        A, ok = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
        M.append(M[-1] @ np.vstack([A, [0, 0, 1]])); inl.append(int(ok.sum()))
    return np.array(M), np.array(inl)


def segmentar_pluma(img, horizonte_y, sementes, x_min=0, hi=22., lo=11., min_area=6000, dist_semente=60):
    H, W = img.shape[:2]
    D, L = sky_resid(img)
    arvore = cv2.morphologyEx((L < 95).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    bg = arvore.copy(); bg[int(horizonte_y):] = True; bg[:, :max(int(x_min), 0)] = True
    fg, pfg = (D > hi) & ~bg, (D > lo) & ~bg
    n, lb = cv2.connectedComponents(pfg.astype(np.uint8)); forte = np.unique(lb[fg]); m = np.isin(lb, forte[forte > 0])
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    if m.sum():
        s = .5; sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); rs = lambda a: cv2.resize(a.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
        mk = np.full(sm.shape[:2], cv2.GC_PR_BGD, np.uint8)
        mk[rs(m)] = cv2.GC_PR_FGD; mk[rs(fg)] = cv2.GC_FGD; mk[rs(bg)] = cv2.GC_BGD; mk[rs(D < 4)] = cv2.GC_BGD
        try:
            cv2.grabCut(sm, mk, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
            m = cv2.resize(((mk == 1) | (mk == 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        except cv2.error:
            pass
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m); keep = np.zeros_like(m)
    seed = np.zeros_like(m)
    for (sx, sy) in sementes: cv2.circle(seed, (int(sx), int(sy)), dist_semente, 1, -1)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= min_area and (seed[lb == k].any()): keep[lb == k] = 1
    c, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = np.zeros_like(keep); cv2.drawContours(out, c, -1, 1, -1)
    return out.astype(bool)
