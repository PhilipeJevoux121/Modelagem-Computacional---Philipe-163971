"""Utilitários para montar o conjunto de treino do YOLO SEM vazamento entre treino/validação/teste.

Regra do enunciado: quadros muito parecidos de uma mesma sequência não podem ser separados entre treino e teste.
Por isso a divisão é feita por GRUPO (câmera / parceiro / sequência), nunca por imagem.
"""
import hashlib, json, os, re, shutil
import numpy as np
import pandas as pd


def sha256(path, bloco=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bloco), b""):
            h.update(b)
    return h.hexdigest()


def _escreve_label(path, caixas_norm):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for (xc, yc, w, h) in caixas_norm:
            f.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def lista_labels_yolo(txt):
    """'0 xc yc w h' por linha -> [(xc,yc,w,h)] (só 5 primeiras colunas; classe forçada a 0 = pluma)."""
    out = []
    for ln in (txt or "").strip().splitlines():
        p = ln.split()
        if len(p) >= 5:
            out.append(tuple(float(x) for x in p[1:5]))
    return out


def coco_para_yolo(raiz, saida, split_por_arquivo, prefixo="ijmond"):
    """Converte todos os *coco.json encontrados em `raiz` para pares imagem/label YOLO (classe 0 = pluma).

    split_por_arquivo(nome_arquivo) -> (split, grupo)   [ex.: ('train','kooks_2')]
    Imagens SEM anotação viram NEGATIVOS (label vazio). Retorna DataFrame-manifesto."""
    import cv2
    linhas = []
    for dp, _, fs in os.walk(raiz):
        for fn in fs:
            if not fn.lower().endswith("coco.json"):
                continue
            js = json.load(open(os.path.join(dp, fn)))
            # índice nome->caminho das imagens sob `dp` (o JSON do IJmond/Roboflow guarda só o nome; as imagens ficam em dp/images/).
            # Ignora cropped/ e masks/ (recortes e máscaras têm nomes parecidos).
            idx = {}
            for d2, subs, fs2 in os.walk(dp):
                subs[:] = [d for d in subs if d.lower() not in ("cropped", "masks")]
                for f2 in fs2:
                    if f2.lower().endswith((".jpg", ".jpeg", ".png")):
                        idx.setdefault(f2, os.path.join(d2, f2))
            imgs = {im["id"]: im for im in js.get("images", [])}
            por_img = {}
            for a in js.get("annotations", []):
                por_img.setdefault(a["image_id"], []).append(a)
            for iid, im in imgs.items():
                src = idx.get(os.path.basename(im["file_name"]), os.path.join(dp, im["file_name"]))
                if not os.path.exists(src):
                    continue
                W, H = im.get("width"), im.get("height")
                if not W or not H:
                    g = cv2.imread(src); H, W = g.shape[:2]
                cx = []
                for a in por_img.get(iid, []):
                    x, y, w, h = a["bbox"]
                    if w < 2 or h < 2:
                        continue
                    cx.append(((x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
                sp, grupo = split_por_arquivo(im["file_name"])
                nome = f"{prefixo}_{os.path.splitext(os.path.basename(im['file_name']))[0]}"
                dst = os.path.join(saida, "images", sp, nome + ".jpg")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if src.lower().endswith(".jpg") or src.lower().endswith(".jpeg"):
                    shutil.copy(src, dst)
                else:
                    cv2.imwrite(dst, cv2.imread(src), [cv2.IMWRITE_JPEG_QUALITY, 95])
                _escreve_label(os.path.join(saida, "labels", sp, nome + ".txt"), cx)
                linhas.append(dict(fonte="ijmond", arquivo=nome, split=sp, grupo=grupo, n_caixas=len(cx), negativo=int(len(cx) == 0), W=W, H=H))
    return pd.DataFrame(linhas)


def mascaras_para_yolo(frames_dir, masks_dir, saida, ids, split="test_video", margem=0.0):
    """Caixas AUTOMÁTICAS (envelope das máscaras clássicas) para o vídeo próprio. NÃO são anotação manual."""
    import cv2
    linhas = []
    for i in ids:
        m = cv2.imread(os.path.join(masks_dir, f"mascara_frame_{i:03d}.png"), 0) > 0
        if m.sum() < 100:
            continue
        ys, xs = np.nonzero(m); H, W = m.shape
        cx = [((xs.min() + xs.max()) / 2 / W, (ys.min() + ys.max()) / 2 / H, (xs.max() - xs.min()) / W, (ys.max() - ys.min()) / H)]
        nome = f"frame_{i:03d}"
        os.makedirs(os.path.join(saida, "images", split), exist_ok=True)
        shutil.copy(os.path.join(frames_dir, nome + ".jpg"), os.path.join(saida, "images", split, nome + ".jpg"))
        _escreve_label(os.path.join(saida, "labels", split, nome + ".txt"), cx)
        linhas.append(dict(fonte="video_proprio", arquivo=nome, split=split, grupo="sao_martinho_20261106", n_caixas=1, negativo=0, W=W, H=H))
    return pd.DataFrame(linhas)


def checar_vazamento(manifesto):
    """Garante que nenhum GRUPO aparece em dois splits. Levanta AssertionError se houver."""
    g = manifesto.groupby(["fonte", "grupo"]).split.nunique()
    ruins = g[g > 1]
    assert ruins.empty, f"VAZAMENTO: grupos em mais de um split:\n{ruins}"
    return True


def escreve_yaml(path, raiz, treino, val, test=None):
    txt = f"path: {os.path.abspath(raiz)}\ntrain: {treino}\nval: {val}\n" + (f"test: {test}\n" if test else "") + "names:\n  0: pluma\n"
    open(path, "w").write(txt)
