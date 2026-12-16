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
    L'image est complétée de colonnes vides à gauche : sans elles, StereoBM ne mesure rien dans les
    ``d_max`` + ``block`` // 2 premières colonnes. Une disparité supérieure à l'abscisse du pixel est effacée : le
    point correspondant serait hors de l'image droite.
    Sans test d'unicité ni de texture : la disparité de l'objet est le mode de ses pixels (``detect_objects``).
    Mêmes objets 3D que le calcul sur l'image entière (``scripts/bench_stereo.py``)."""
    out = np.zeros(moving.shape, np.float32)
    if not moving.any():
        return out
    bm = cv2.StereoBM_create(numDisparities=d_max, blockSize=block)
    bm.setUniquenessRatio(0); bm.setTextureThreshold(0); bm.setSpeckleWindowSize(0)
    k = np.ones((dilate_px, dilate_px), np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(moving.astype(np.uint8), k), connectivity=8)
    pad = block // 2 + 5
    left = d_max + pad                                     # marge vide à gauche ; ``pad`` sur les autres côtés
    boxes, region = [tuple(b) for b in st[1:n, :4]], np.zeros(moving.shape, np.bool_)
    for x, y, bw, bh in boxes:
        region[max(0, y - pad):y + bh + pad, max(0, x - left):x + bw + pad] = True
    # surfaces temporelles seulement sur les bandes lues (mêmes valeurs qu'en image entière)
    tl, tr = (cv2.copyMakeBorder(_ts_u8_region(e.x, e.y, e.t, region, float(t_ref_us), float(tau_us)),
                                 pad, pad, left, pad, cv2.BORDER_CONSTANT, value=0) for e in (evl, evr))
    for x, y, bw, bh in boxes:
        strip = (slice(y, y + bh + 2 * pad), slice(x, x + left + bw + pad))      # repère de l'image complétée
        d = bm.compute(tl[strip], tr[strip])[pad:pad + bh, left:left + bw].astype(np.float32) / 16
        d[d > np.arange(x, x + bw)] = 0
        sl = (slice(y, y + bh), slice(x, x + bw))
        out[sl] = np.maximum(out[sl], d)
    out[~moving] = 0
    return out
