"""Métricas de detecção (AP/mAP estilo PASCAL/COCO) e de segmentação (IoU, Dice, precisão, revocação)."""
import numpy as np


def iou_box(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def average_precision(dets, gts, iou_thr=0.5):
    """dets: lista de (frame_id, [x1,y1,x2,y2], conf). gts: dict frame_id -> lista de caixas.
    AP por interpolação de todos os pontos (PASCAL VOC 2010+). Retorna (AP, precisão[], revocação[])."""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return float("nan"), np.array([]), np.array([])
    dets = sorted(dets, key=lambda d: -d[2])
    usado = {k: [False] * len(v) for k, v in gts.items()}
    tp = np.zeros(len(dets))
    fp = np.zeros(len(dets))
    for i, (fid, box, _) in enumerate(dets):
        melhor, j_melhor = 0.0, -1
        for j, g in enumerate(gts.get(fid, [])):
            v = iou_box(box, g)
            if v > melhor:
                melhor, j_melhor = v, j
        if melhor >= iou_thr and not usado[fid][j_melhor]:
            tp[i] = 1
            usado[fid][j_melhor] = True
        else:
            fp[i] = 1
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, prec, rec


def map_50_95(dets, gts):
    aps = [average_precision(dets, gts, t)[0] for t in np.arange(0.5, 0.96, 0.05)]
    return float(np.nanmean(aps))


def prf_at(dets, gts, conf_thr=0.5, iou_thr=0.5):
    """Precisão, revocação e F1 com limiar de confiança fixo."""
    d = [x for x in dets if x[2] >= conf_thr]
    n_gt = sum(len(v) for v in gts.values())
    usado = {k: [False] * len(v) for k, v in gts.items()}
    tp = 0
    for fid, box, _ in sorted(d, key=lambda x: -x[2]):
        melhor, jb = 0.0, -1
        for j, g in enumerate(gts.get(fid, [])):
            v = iou_box(box, g)
            if v > melhor:
                melhor, jb = v, j
        if melhor >= iou_thr and not usado[fid][jb]:
            usado[fid][jb] = True
            tp += 1
    fp = len(d) - tp
    p = tp / max(tp + fp, 1)
    r = tp / max(n_gt, 1)
    return dict(precisao=p, revocacao=r, f1=2 * p * r / max(p + r, 1e-9), tp=tp, fp=fp, fn=n_gt - tp)


# ---- segmentação -------------------------------------------------------------
def mask_metrics(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum()
    uni = (pred | gt).sum()
    return dict(iou=inter / uni if uni else float("nan"),
                dice=2 * inter / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) else float("nan"),
                precisao=inter / pred.sum() if pred.sum() else float("nan"),
                revocacao=inter / gt.sum() if gt.sum() else float("nan"))


def bootstrap_ci(x, f=np.mean, n=2000, seed=0, alpha=0.05):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    b = [f(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))
