"""Outils communs aux scripts : chemins absolus, séquence DSEC ouverte, fenêtres d'une étape, vérités DSEC-MOS et LiDAR.
À importer EN PREMIER (avant numpy et torch) : fixe deux variables OpenMP et ajoute ``src`` au chemin des modules."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_BLOCKTIME", "0")        # fils OpenMP de PyTorch endormis aussitôt après chaque appel :
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # sinon ils restent actifs et ralentissent numba et OpenVINO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUTPUTS = ROOT / "outputs"                           # résultats (JSON)
DATA = Path(os.environ.get("EVSTEREO_DATA", Path.home() / "data" / "evstereo"))  # séquences DSEC, un dossier par séquence
MASKS = DATA / "dsec_mos" / "DSEC-MOS" / "gt_mask"   # vérité DSEC-MOS : MASKS / <séquence> / <i>.png
MODELS = DATA / "models"
SPLITS = dict(val=(("zurich_city_04_e", 0.0, 1.0), ("zurich_city_09_b", 0.75, 1.0)),    # séquence, début, fin (parts)
              test=(("zurich_city_13_a", 0.0, 1.0), ("zurich_city_09_e", 0.0, 1.0)),
              nouveau=(("zurich_city_13_b", 0.0, 1.0),))    # gardée de côté : outputs/protocole_test_13_b.md

import json  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from evstereo.io_dsec import (HEIGHT, WIDTH, Camera, Events, EventSlicer, load_calibration,  # noqa: E402
                              load_rectify_map, rectify)
from evstereo.learned import ROWS  # noqa: E402


@dataclass
class Seq:
    """Séquence ouverte : horodatages des images (µs ; le masque DSEC-MOS n° i correspond à ``ts[i + 1]``), caméra
    gauche rectifiée, base (m), lecteurs d'événements et cartes de rectification (« left », « right »)."""
    name: str
    path: Path
    ts: np.ndarray
    cam: Camera
    B: float
    slicers: dict
    maps: dict

    def events(self, side: str, t0: int, t1: int):
        return rectify(self.slicers[side].get(t0, t1), self.maps[side])

    def step_inputs(self, t1: int, cfg) -> tuple:
        """Entrées d'une étape finissant à ``t1`` : gauche 50 ms (réseau), gauche 10 ms (pixels actifs), (gauche,
        droite) sur ``cfg.stereo_us`` (stéréo), gauche 50 ms finissant 100 ms plus tôt (grille passée)."""
        ev50 = self.events("left", t1 - 50000, t1)
        return (ev50, self.events("left", t1 - 10000, t1),
                (since(ev50, t1 - cfg.stereo_us), self.events("right", t1 - cfg.stereo_us, t1)),
                self.events("left", t1 - 150000, t1 - 100000))

    def timed_inputs(self, t1: int, cfg) -> tuple:
        """Comme ``step_inputs``, et le temps (ms) de rectification des deux fenêtres de l'étape, chronométré comme
        dans ``evaluate.py`` (lecture exclue ; grille passée non comptée : déjà rectifiée 100 ms plus tôt)."""
        import time
        raw50, rawr = self.slicers["left"].get(t1 - 50000, t1), self.slicers["right"].get(t1 - cfg.stereo_us, t1)
        tic = time.perf_counter()
        ev50, evr = rectify(raw50, self.maps["left"]), rectify(rawr, self.maps["right"])
        ms = 1000 * (time.perf_counter() - tic)
        return (ev50, since(ev50, t1 - 10000), (since(ev50, t1 - cfg.stereo_us), evr),
                self.events("left", t1 - 150000, t1 - 100000)), ms

    def close(self) -> None:
        for s in self.slicers.values():
            s.close()


def open_seq(seq: str) -> Seq:
    sp = DATA / seq
    c = load_calibration(sp / "calibration" / "cam_to_cam.yaml")
    return Seq(seq, sp, np.loadtxt(sp / "images" / "timestamps.txt", dtype=np.int64),
               Camera(c.fx, c.fy, c.cx, c.cy), c.baseline_m,
               {s: EventSlicer(sp / "events" / s / "events.h5") for s in ("left", "right")},
               {s: load_rectify_map(sp / "events" / s / "rectify_map.h5") for s in ("left", "right")})


def mos_gt(png) -> np.ndarray:
    """Masque vrai DSEC-MOS en pleine taille (seules les ROWS premières lignes sont annotées)."""
    gt = np.zeros((HEIGHT, WIDTH), bool)
    gt[:ROWS] = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE) > 0
    return gt


def since(ev, t0: int):
    """Événements de ``ev`` (triés par temps) postérieurs à ``t0`` (fin d'une fenêtre plus longue, sans relecture)."""
    i = int(np.searchsorted(ev.t, t0))
    return Events(ev.x[i:], ev.y[i:], ev.t[i:], ev.p[i:])


def active(evl) -> np.ndarray:
    """Pixels ayant au moins un événement de ``evl`` ; lignes non annotées (≥ ROWS) exclues."""
    act = np.zeros((HEIGHT, WIDTH), bool)
    act[np.clip(np.rint(evl.y), 0, HEIGHT - 1).astype(int), np.clip(np.rint(evl.x), 0, WIDTH - 1).astype(int)] = True
    act[ROWS:] = False
    return act


def lidar_index(seq: str) -> dict:
    """Disparités vraies de DSEC (LiDAR, 10 Hz) : horodatage (µs) → fichier PNG."""
    sp = DATA / seq
    td = np.loadtxt(sp / "disparity" / "timestamps.txt", dtype=np.int64)
    pngs = sorted((sp / "disparity" / "event").glob("*.png"), key=lambda p: int(p.stem))
    return {int(t): p for t, p in zip(td, pngs)}


def gt_disp(mask, gtd, valid, dilate: int = 7):
    """Disparité vraie d'un objet : médiane des disparités LiDAR valides sur ses pixels élargis de ``dilate`` ×
    ``dilate`` ; None s'il y en a moins de 5. Avec 7 × 7 (comme le regroupement, définition d'origine), la plupart des
    points LiDAR tombent dans l'anneau autour des pixels de l'objet, souvent sur le fond ; avec 3 × 3, ils restent
    sur l'objet (moins d'objets ont une vérité)."""
    g = gtd[cv2.dilate(mask.astype(np.uint8), np.ones((dilate, dilate), np.uint8)).astype(bool) & valid]
    return float(np.median(g)) if g.size >= 5 else None


def gt_depth(mask, gtd, valid, f_b, dilate: int = 7):
    """Profondeur vraie (m) d'un objet = f·B / disparité vraie ; None sans vérité."""
    d = gt_disp(mask, gtd, valid, dilate)
    return f_b / d if d is not None else None


def save_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
