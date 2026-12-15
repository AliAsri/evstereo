"""Lecture des données DSEC (événements, rectification, disparité, calibration).

Format officiel : https://dsec.ifi.uzh.ch/data-format/
- events.h5 : /events/{x,y,t,p}, /ms_to_idx, /t_offset  (t en microsecondes)
- rectify_map.h5 : /rectify_map  de forme (H, W, 2) -> coordonnées rectifiées
- disparité : PNG 16 bits, disp = valeur / 256, 0 = invalide
- cam_to_cam.yaml : intrinsèques camRect0 / camRect3, matrice Q 'cams_03'
``Camera`` : intrinsèques de la caméra gauche rectifiée.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401  (enregistre le filtre Blosc/ZSTD utilisé par DSEC)
import numpy as np
import yaml
from numba import get_num_threads, njit, prange

HEIGHT, WIDTH = 480, 640


@dataclass
class Events:
    """Paquet d'événements (tableaux de même longueur)."""

    x: np.ndarray  # colonne (float32 après rectification, uint16 sinon)
    y: np.ndarray  # ligne
    t: np.ndarray  # temps en microsecondes (int64)
    p: np.ndarray  # polarité 0/1 (uint8)

    def __len__(self) -> int:
        return int(self.t.shape[0])


class EventSlicer:
    """Extrait rapidement les événements d'un intervalle [t_start, t_end) en µs.

    Les temps passés et renvoyés sont dans l'horloge du fichier (t_offset inclus).
    """

    def __init__(self, h5_path: str | Path):
        self.h5 = h5py.File(str(h5_path), "r")
        self.events = self.h5["events"]
        self.ms_to_idx = np.asarray(self.h5["ms_to_idx"], dtype=np.int64)
        self.t_offset = int(self.h5["t_offset"][()]) if "t_offset" in self.h5 else 0
        t = self.events["t"]
        self.t_first = int(t[0]) + self.t_offset
        self.t_last = int(t[-1]) + self.t_offset

    def close(self) -> None:
        self.h5.close()

    def __enter__(self) -> "EventSlicer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ms_window(self, t_start_us: int, t_end_us: int) -> tuple[int, int]:
        """Indices [i0, i1) couvrant largement l'intervalle grâce à ms_to_idx."""
        ms0 = max((t_start_us - self.t_offset) // 1000, 0)
        ms1 = max((t_end_us - self.t_offset) // 1000 + 1, 0)
        n_ms = len(self.ms_to_idx)
        i0 = int(self.ms_to_idx[min(ms0, n_ms - 1)])
        i1 = int(self.ms_to_idx[ms1]) if ms1 < n_ms else int(self.events["t"].shape[0])
        return i0, i1

    def get(self, t_start_us: int, t_end_us: int) -> Events:
        if t_end_us <= t_start_us:
            raise ValueError("t_end_us doit être > t_start_us")
        i0, i1 = self._ms_window(t_start_us, t_end_us)
        t = np.asarray(self.events["t"][i0:i1], dtype=np.int64) + self.t_offset
        # Découpage exact au µs près (ms_to_idx ne donne qu'une précision à la ms)
        a = int(np.searchsorted(t, t_start_us, side="left"))
        b = int(np.searchsorted(t, t_end_us, side="left"))
        sl = slice(i0 + a, i0 + b)
        return Events(
            x=np.asarray(self.events["x"][sl]),
            y=np.asarray(self.events["y"][sl]),
            t=t[a:b],
            p=np.asarray(self.events["p"][sl], dtype=np.uint8),
        )


def load_rectify_map(path: str | Path) -> np.ndarray:
    """Carte (H, W, 2) donnant les coordonnées rectifiées de chaque pixel capteur."""
    with h5py.File(str(path), "r") as f:
        key = "rectify_map" if "rectify_map" in f else list(f.keys())[0]
        return np.asarray(f[key], dtype=np.float32)


def rectify(ev: Events, rectify_map: np.ndarray, height: int = HEIGHT, width: int = WIDTH) -> Events:
    """Applique la rectification ; supprime les événements qui sortent de l'image (ordre conservé)."""
    n_chunks = 4 * get_num_threads()
    x, y, t, p = _rectify_kernel(ev.x, ev.y, ev.t, ev.p, rectify_map, float(height - 1), float(width - 1), n_chunks)
    return Events(x=x, y=y, t=t, p=p)


@njit(parallel=True, cache=True)
def _rectify_kernel(x, y, t, p, rmap, ymax, xmax, n_chunks):
    """Deux passes parallèles par tranches d'événements : compter ceux qui restent dans l'image, puis les recopier
    à leur place ; même résultat, dans le même ordre, que le calcul vectorisé de NumPy."""
    n = x.shape[0]
    count = np.zeros(n_chunks + 1, np.int64)
    for c in prange(n_chunks):
        k = 0
        for i in range(c * n // n_chunks, (c + 1) * n // n_chunks):
            xr, yr = rmap[y[i], x[i], 0], rmap[y[i], x[i], 1]
            if xr >= 0 and xr <= xmax and yr >= 0 and yr <= ymax:
                k += 1
        count[c + 1] = k
    start = np.cumsum(count)
    m = start[-1]
    ox, oy = np.empty(m, np.float32), np.empty(m, np.float32)
    ot, op = np.empty(m, t.dtype), np.empty(m, p.dtype)
    for c in prange(n_chunks):
        j = start[c]
        for i in range(c * n // n_chunks, (c + 1) * n // n_chunks):
            xr, yr = rmap[y[i], x[i], 0], rmap[y[i], x[i], 1]
            if xr >= 0 and xr <= xmax and yr >= 0 and yr <= ymax:
                ox[j], oy[j], ot[j], op[j] = xr, yr, t[i], p[i]
                j += 1
    return ox, oy, ot, op


def load_disparity(png_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie (disparité float32 en pixels, masque de validité)."""
    raw = cv2.imread(str(png_path), cv2.IMREAD_ANYDEPTH)
    if raw is None:
        raise FileNotFoundError(png_path)
    valid = raw > 0
    return raw.astype(np.float32) / 256.0, valid


@dataclass
class Camera:
    """Intrinsèques (px) de la caméra gauche rectifiée : focales et centre optique."""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class StereoCalib:
    fx: float
    fy: float
    cx: float
    cy: float
    baseline_m: float
    Q: np.ndarray

    def disparity_to_depth(self, disp: np.ndarray) -> np.ndarray:
        """Profondeur Z = f·B / d (en mètres) ; inf là où d <= 0."""
        with np.errstate(divide="ignore"):
            z = np.where(disp > 0, self.fx * self.baseline_m / disp, np.inf)
        return z.astype(np.float32)


def load_calibration(yaml_path: str | Path) -> StereoCalib:
    """Lit cam_to_cam.yaml de DSEC (caméra événementielle gauche rectifiée + Q)."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        c = yaml.safe_load(f)
    fx, fy, cx, cy = c["intrinsics"]["camRect0"]["camera_matrix"]
    Q = np.asarray(c["disparity_to_depth"]["cams_03"], dtype=np.float64)
    # Convention OpenCV : Q[3,2] = -1/Tx  ->  base = 1/|Q[3,2]|
    baseline = 1.0 / abs(Q[3, 2])
    return StereoCalib(fx=fx, fy=fy, cx=cx, cy=cy, baseline_m=baseline, Q=Q)
