"""Objets mobiles 3D : regroupement des pixels signalés mobiles et position 3D par la disparité.

Méthode volontairement simple : pixels signalés → dilatation (``DILATE_PX``) → composantes connexes (OpenCV) ;
chaque composante assez grande est un objet, dont la profondeur vient des disparités connues sur ses pixels signalés
(disparité la plus fréquente, ``mode_disparity``), et la position 3D le point du centre de l'objet à cette
profondeur.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .io_dsec import Camera

DILATE_PX = 7   # côté (px) du carré de dilatation qui regroupe les pixels signalés en objets
D_MAX = 160     # disparités cherchées par la stéréo : 0 à D_MAX − 1 (px), soit des objets à 2,2 m ou plus


def mode_disparity(d: np.ndarray) -> float:
    """Disparité la plus fréquente : histogramme à pas de 1 px, chaque case cumulée avec ses deux voisines, puis
    médiane des valeurs à ±1,5 px du pic. Les appariements faux (nombreux de nuit) s'étalent sur toute la plage et
    tirent la médiane ; ils déplacent peu le pic."""
    h = np.convolve(np.bincount(np.rint(d).astype(np.int64)), np.ones(3), "same")
    b = int(np.argmax(h))
    return float(np.median(d[np.abs(d - b) <= 1.5]))


@dataclass
class Object3D:
    box: tuple[int, int, int, int]   # x, y, largeur, hauteur (px)
    mask: np.ndarray                 # pixels signalés de l'objet (H, W)
    disp: float                      # disparité de l'objet (px)
    xyz: np.ndarray                  # position 3D du centre (m, repère caméra gauche rectifiée)
    at_limit: bool = False           # disparité dans les 5 derniers px de la plage : l'objet est à cette distance ou plus près


def group_masks(moving: np.ndarray, min_px: int, dilate_px: int = DILATE_PX) -> list[np.ndarray]:
    """Pixels signalés regroupés comme dans ``detect_objects`` (dilatation, composantes connexes), sans 3D : un masque
    par groupe d'au moins ``min_px`` pixels (choix du seuil du détecteur pendant l'apprentissage)."""
    n, lab = cv2.connectedComponents(cv2.dilate(moving.astype(np.uint8), np.ones((dilate_px, dilate_px), np.uint8)),
                                     connectivity=8)
    out = [(lab == i) & moving for i in range(1, n)]
    return [m for m in out if m.sum() >= min_px]


def detect_objects(moving: np.ndarray, disp: np.ndarray, cam: Camera, baseline_m: float,
                   dilate_px: int = DILATE_PX, min_px: int = 20, min_disp: int | None = None,
                   max_height_m: float | None = None, min_obj_disp: float = 0.0,
                   d_max: int = D_MAX) -> list[Object3D]:
    """``moving`` : pixels signalés mobiles ; ``disp`` : carte de disparité (0 = inconnue) ;
    ``min_disp`` : disparités connues requises par objet (défaut : la moitié de ``min_px``) ;
    ``max_height_m`` : objet écarté si son centre est à plus de cette hauteur au-dessus de la caméra (axe y vers le
    bas) : les objets mobiles d'une scène routière restent près du sol ; un « objet » placé haut est une façade, un
    arbre, ou une disparité presque nulle (profondeur absurde) ; None ou 0 : pas de filtre ;
    ``min_obj_disp`` : la position 3D est recalculée avec les seules disparités ≥ ce seuil (px) s'il en reste
    ``min_disp`` (une disparité de 1–3 px est souvent un faux appariement, qui place l'objet très loin) ; le test de
    hauteur utilise la disparité de toutes les valeurs, ce qui écarte aussi ces objets à profondeur absurde ;
    ``d_max`` : plage de la stéréo, pour signaler les objets à sa limite (``at_limit``). Un objet nettement plus proche
    que la limite n'est pas toujours signalé : ses faux appariements peuvent tomber n'importe où dans la plage."""
    k = np.ones((dilate_px, dilate_px), np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(moving.astype(np.uint8), k), connectivity=8)
    need = min_px // 2 if min_disp is None else min_disp
    out = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i, :4])
        win = (slice(y, y + h), slice(x, x + w))         # boîte de la composante : on ne parcourt pas toute l'image
        mc = (lab[win] == i) & moving[win]
        if mc.sum() < min_px:
            continue
        d = disp[win][mc]
        d = d[d > 0]
        if d.size < need:
            continue
        m = np.zeros(moving.shape, bool)
        m[win] = mc
        if d.size == 0:                                   # min_disp = 0 (étude d'ablation) : objet gardé sans 3D
            out.append(Object3D((x, y, w, h), m, float("nan"), np.full(3, np.nan)))
            continue
        dm = mode_disparity(d)
        ys, xs = np.nonzero(mc)
        u, v = xs.mean() + x, ys.mean() + y
        xyz = _point(cam, baseline_m, u, v, dm)
        if max_height_m and xyz[1] < -max_height_m:
            continue
        if min_obj_disp > 0:
            d2 = d[d >= min_obj_disp]
            if d2.size >= max(need, 1) and d2.size < d.size:   # max(…, 1) : cas min_disp = 0 (ablation)
                dm = mode_disparity(d2)
                xyz = _point(cam, baseline_m, u, v, dm)
        out.append(Object3D((x, y, w, h), m, dm, xyz, dm >= d_max - 5))
    return out


def _point(cam: Camera, baseline_m: float, u: float, v: float, d: float) -> np.ndarray:
    """Point 3D (m, repère caméra gauche rectifiée) du pixel (u, v) à la disparité d."""
    z = cam.fx * baseline_m / d
    return np.array([(u - cam.cx) * z / cam.fx, (v - cam.cy) * z / cam.fy, z])
