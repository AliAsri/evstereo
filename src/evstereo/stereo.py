"""Stéréo de la chaîne : surfaces temporelles et block matching d'OpenCV sur les bandes des objets.

Événements rectifiés : un point 3D apparaît sur la même ligne y dans les deux caméras, en x_droite = x_gauche − d
(d ≥ 0, convention DSEC). ``time_surface`` donne, pour chaque pixel, exp(−(t_ref − t_dernier)/τ) ;
``match_bm_strips`` apparie les surfaces des deux vues (StereoBM, somme des différences absolues, code vectorisé)
sur la seule boîte de chaque groupe de pixels mobiles.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit, prange

from .detection import D_MAX, DILATE_PX
from .io_dsec import HEIGHT, WIDTH, Events


@njit(cache=True)
def _last_time(x, y, t, height, width):
    """Instant du dernier événement de chaque pixel (−1 : aucun). Boucle compilée : ``np.maximum.at`` coûtait
    ≈ 10 ms pour 80 000 événements."""
    last = np.full((height, width), -1.0)
    for k in range(x.shape[0]):
        xi = min(max(int(np.rint(x[k])), 0), width - 1)
        yi = min(max(int(np.rint(y[k])), 0), height - 1)
        if t[k] > last[yi, xi]:
            last[yi, xi] = t[k]
    return last


@njit(parallel=True, cache=True)
def _decay(last, t_ref, tau):
    h, w = last.shape
    ts = np.zeros((h, w), np.float32)
    for i in prange(h):
        for j in range(w):
            if last[i, j] >= 0:
                ts[i, j] = np.float32(np.exp(-(t_ref - last[i, j]) / tau))
    return ts


@njit(parallel=True, cache=True)
def _ts_u8_region(x, y, t, region, t_ref, tau):
    """Surface temporelle en octets (même valeur que ``(time_surface(...) * 255).astype(np.uint8)``), calculée
    seulement sur les pixels de ``region`` (0 ailleurs) : placement des événements et exponentielle limités aux
    bandes lues par StereoBM."""
    h, w = region.shape
    last = np.full((h, w), -1.0)
    for k in range(x.shape[0]):
        xi = min(max(int(np.rint(x[k])), 0), w - 1)
        yi = min(max(int(np.rint(y[k])), 0), h - 1)
        if region[yi, xi] and t[k] > last[yi, xi]:
            last[yi, xi] = t[k]
    out = np.zeros((h, w), np.uint8)
    for i in prange(h):
        for j in range(w):
            if last[i, j] >= 0:
                out[i, j] = np.uint8(np.float32(np.exp(-(t_ref - last[i, j]) / tau)) * np.float32(255))
    return out


def time_surface(ev: Events, t_ref_us: int, tau_us: float = 30_000.0, height: int = HEIGHT,
                 width: int = WIDTH) -> np.ndarray:
    """Surface temporelle (H, W) : exp(-(t_ref - t_dernier)/tau), dans [0, 1] (0 : pixel sans événement)."""
    if not len(ev):
        return np.zeros((height, width), np.float32)
    last = _last_time(ev.x, ev.y, ev.t.astype(np.float64), height, width)
    return _decay(last, float(t_ref_us), float(tau_us))


def match_bm_strips(evl: Events, evr: Events, t_ref_us: int, moving: np.ndarray, tau_us: float = 30000.0,
                    block: int = 19, d_max: int = D_MAX, dilate_px: int = DILATE_PX) -> np.ndarray:
    """Disparité (H, W), 0 = inconnue, sur les pixels de ``moving`` : StereoBM (OpenCV) sur les surfaces temporelles
    (uint8) des deux vues, calculé sur la boîte de chaque groupe de pixels (même regroupement que
    ``detect_objects``), élargie de ``d_max`` à gauche (recherche le long de la ligne) et d'un demi-bloc autour.
    Sans test d'unicité ni de texture : la disparité de l'objet est le mode de ses pixels (``detect_objects``).
    Sur les pixels du masque, disparités valides (> 0) identiques au calcul sur l'image entière (validation, 351 instants :
    ``scripts/bench_stereo.py``) ; seules diffèrent les valeurs ≤ 0, inconnues, là où StereoBM ne mesure rien."""
    out = np.zeros(moving.shape, np.float32)
    if not moving.any():
        return out
    bm = cv2.StereoBM_create(numDisparities=d_max, blockSize=block)
    bm.setUniquenessRatio(0); bm.setTextureThreshold(0); bm.setSpeckleWindowSize(0)
    k = np.ones((dilate_px, dilate_px), np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(moving.astype(np.uint8), k), connectivity=8)
    h, w = moving.shape
    pad = block // 2 + 5
    boxes, region = [], np.zeros((h, w), np.bool_)
    for i in range(1, n):
        x, y, bw, bh = st[i, :4]
        y0, y1, x0, x1 = max(0, y - pad), min(h, y + bh + pad), max(0, x - d_max - pad), min(w, x + bw + pad)
        y1, x1 = max(y1, min(h, y0 + block + 1)), max(x1, min(w, x0 + d_max + block))   # objet au bord de l'image :
        y0, x0 = min(y0, y1 - block - 1), min(x0, x1 - d_max - block)                 # StereoBM (OpenCV 5.1) rend
        # des valeurs arbitraires (mémoire non écrite) si la bande a entre d_max et d_max + block − 2 colonnes
        boxes.append((x, y, bw, bh, y0, y1, x0, x1))
        region[y0:y1, x0:x1] = True
    # surfaces temporelles seulement sur les bandes lues (mêmes valeurs qu'en image entière)
    tl = _ts_u8_region(evl.x, evl.y, evl.t, region, float(t_ref_us), float(tau_us))
    tr = _ts_u8_region(evr.x, evr.y, evr.t, region, float(t_ref_us), float(tau_us))
    for x, y, bw, bh, y0, y1, x0, x1 in boxes:
        d = bm.compute(tl[y0:y1, x0:x1], tr[y0:y1, x0:x1]).astype(np.float32) / 16
        sl = (slice(y, y + bh), slice(x, x + bw))
        out[sl] = np.maximum(out[sl], d[y - y0:y - y0 + bh, x - x0:x - x0 + bw])
    out[~moving] = 0
    return out
