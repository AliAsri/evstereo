"""Chaîne de détection : U-Net sur les événements → masque des pixels mobiles → stéréo sur les bandes des objets → objets 3D.

Le détecteur est un petit U-Net entraîné sur DSEC-MOS : il lit les grilles de voxels des événements gauches et droits
(50 ms) et la grille gauche d'il y a 100 ms, et donne la probabilité « mobile » par pixel de l'image gauche ; il ne lit
que les lignes basses de l'image (``row0``). Les pixels actifs au-dessus du seuil forment le masque ; les groupes dont
la probabilité maximale reste sous ``min_peak`` en sont retirés. La stéréo (StereoBM d'OpenCV sur des surfaces
temporelles de 30 ms) n'est calculée que sur les bandes des objets ; chaque objet reçoit la disparité la plus fréquente
(mode) de ses pixels.
"""

from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import get_num_threads, njit, prange
from scipy.special import expit

from .detection import D_MAX, DILATE_PX, Object3D, detect_objects
from .io_dsec import HEIGHT, WIDTH, Camera, Events
from .stereo import match_bm_strips

ROWS, H2, W2, HP = 440, 220, 320, 224   # lignes annotées de DSEC-MOS ; demi-résolution ; hauteur complétée


_PART = {}                                # mémoire de travail de ``voxel``, gardée entre les appels (toujours remise à zéro)


@njit(parallel=True, cache=True)
def _voxel_kernel(x, y, t, p, t1, win_us, rows, row0, part):
    """``part`` (fils, lignes, colonnes, tranches) : chaque fil ajoute sa part des événements à son propre volume, puis
    les volumes sont sommés et remis à zéro. Votes entiers, en 1/``win_us`` : la somme ne dépend pas de l'ordre."""
    n, h, w, bins = part.shape
    m, half, zero, one = x.shape[0], np.float32(0.5), np.int32(0), np.int32(1)
    last_col, last_bin, win, inv = np.int32(w - 1), np.int32(bins - 1), np.int32(win_us), np.float32(1 / win_us)
    for k in prange(n):
        vol = part[k]
        for e in range(k * m // n, (k + 1) * m // n):
            i = max(np.int32(y[e] * half), zero) - np.int32(row0)
            if y[e] >= rows or i < 0:
                continue
            j = min(max(np.int32(x[e] * half), zero), last_col)
            q = max(np.int32(t[e] - t1 + win_us), zero) * last_bin          # position entre les tranches × win_us
            b = min(np.int32(q * inv), last_bin - one)
            r = q - b * win                                                 # part de la tranche b + 1
            if p[e] > 0:
                vol[i, j, b] += win - r
                vol[i, j, b + 1] += r
            else:
                vol[i, j, b] -= win - r
                vol[i, j, b + 1] -= r
    out = np.empty((bins, h, w), np.float32)
    for i in prange(h):
        for j in range(w):
            for b in range(bins):
                v = 0
                for k in range(n):
                    v += part[k, i, j, b]
                    part[k, i, j, b] = 0
                out[b, i, j] = 0.0 if v == 0 else np.log1p(v / win_us) if v > 0 else -np.log1p(-v / win_us)
    return out


def voxel(ev: Events, t1: int, bins: int = 5, win_us: int = 50000, row0: int = 0) -> np.ndarray:
    """Grille de voxels à demi-résolution (bins, 220 − row0, 320), polarité signée, vote linéaire entre tranches, log
    (sign(v)·log(1 + |v|)) ; float32 (entrée du réseau). ``row0`` : première ligne calculée. Un volume par cœur physique."""
    n = min(get_num_threads(), max(1, (os.cpu_count() or 2) // 2))
    key = (n, H2 - row0, W2, bins)
    if key not in _PART:
        _PART[key] = np.zeros(key, np.int32)
    return _voxel_kernel(ev.x, ev.y, ev.t.astype(np.int64, copy=False), ev.p, np.int64(t1), win_us, ROWS, row0, _PART[key])


def keep_confident(moving: np.ndarray, prob: np.ndarray, min_peak: float, dilate_px: int = DILATE_PX) -> np.ndarray:
    """Retire les groupes de pixels (même regroupement que ``detect_objects``) dont la probabilité maximale est
    inférieure à ``min_peak`` : une tache isolée peu sûre d'elle est le plus souvent une structure statique."""
    if min_peak <= 0 or not moving.any():
        return moving
    k = np.ones((dilate_px, dilate_px), np.uint8)
    n, lab = cv2.connectedComponents(cv2.dilate(moving.astype(np.uint8), k), connectivity=8)
    return _keep_peaks(lab, moving, prob, n, float(min_peak))


@njit(cache=True)
def _keep_peaks(lab, moving, prob, n, min_peak):
    peak = np.zeros(n)
    h, w = lab.shape
    for i in range(h):
        for j in range(w):
            if moving[i, j] and prob[i, j] > peak[lab[i, j]]:
                peak[lab[i, j]] = prob[i, j]
    out = np.zeros((h, w), np.bool_)
    for i in range(h):
        for j in range(w):
            out[i, j] = moving[i, j] and peak[lab[i, j]] >= min_peak
    return out


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net à 4 niveaux (16, 32, 64, 128 canaux), sortie : logit « mobile » par pixel."""

    def __init__(self, cin: int, c: int = 16):
        super().__init__()
        ch = [c, 2 * c, 4 * c, 8 * c]
        self.down = nn.ModuleList([_block(cin, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(3)])
        self.up = nn.ModuleList([_block(ch[i + 1] + ch[i], ch[i]) for i in range(3)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    @staticmethod
    def options(sd: dict) -> dict:
        """Options d'un réseau sauvegardé, lues dans son state_dict."""
        return dict(cin=sd["down.0.0.weight"].shape[1], c=sd["down.0.0.weight"].shape[0])

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in (2, 1, 0):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.up[i](torch.cat([x, skips[i]], 1))
        return self.head(x)


@dataclass
class LearnedConfig:
    """Réglages de la chaîne, tous choisis sur la validation."""
    threshold: float = 0.3          # probabilité minimale d'un pixel « mobile »
    min_px: int = 20                # taille minimale d'un objet (pixels signalés)
    min_peak: float = 0.99          # probabilité maximale requise dans un groupe de pixels
    min_disp: int = 5               # disparités mesurées requises pour placer un objet en 3D
    max_height_m: float = 4.0       # objet écarté si son centre est à plus de 4 m au-dessus de la caméra
    min_obj_disp: float = 4.0       # position 3D recalculée sur les disparités ≥ 4 px s'il en reste assez
    row0: int = 60                  # réseau limité aux lignes ≥ 2·row0 de l'image (au-dessus : probabilité 0)
    stereo_us: int = 30000          # fenêtre d'événements (et τ) des surfaces temporelles de la stéréo
    bm_block: int = 19              # côté du bloc de StereoBM (px)
    d_max: int = D_MAX              # disparités cherchées : 0 à d_max − 1 (multiple de 16)
    dilate_px: int = DILATE_PX      # dilatation du regroupement des pixels (masque, stéréo et objets)


@dataclass
class LearnedResult:
    moving: np.ndarray              # (H, W) pixels actifs signalés mobiles
    disp: np.ndarray                # (H, W) disparité mesurée sur ces pixels (0 = inconnue)
    objects: list[Object3D]
    n_active: int                   # pixels actifs (au moins un événement gauche dans la fenêtre de 10 ms, ``evl``)
    n_matched: int                  # pixels avec une disparité valide (finie et > 0)
    times_ms: dict                  # « detecteur », « stereo », « objets »
    n_query: int = 0                # pixels du masque (où la disparité est cherchée)
    prob: np.ndarray | None = None  # (H, W) probabilité « mobile » de l'étape (sans copie)


class LearnedStereoPipeline:
    """Mode continu : chaque étape repart dès la fin de la précédente. Le réseau reçoit aussi la grille d'il y a
    ``history_us`` = 100 ms : celle de l'étape passée la plus proche de cet âge (à 25 ms près), sinon recalculée à partir de
    ``ev50_old`` (fenêtre de 50 ms finissant 100 ms plus tôt) ; sans l'un ni l'autre, la grille courante.
    ``engine="openvino"`` : réseau exécuté par OpenVINO (moteur d'inférence CPU d'Intel, converti au chargement),
    configuration mesurée ; ``"torch"`` : PyTorch (tests)."""

    def __init__(self, model_path, cam: Camera, baseline_m: float, cfg: LearnedConfig | None = None,
                 history_us: int = 100000, engine: str = "torch", ov_threads: int | None = None,
                 ov_model: str | None = None):
        self.cam, self.B, self.cfg, self.history_us = cam, baseline_m, cfg or LearnedConfig(), history_us
        sd = torch.load(model_path, map_location="cpu")
        o = UNet.options(sd)
        self.cin = o["cin"]                                      # canaux : 5 ; 10 : + grille d'il y a 100 ms ; 15 : + droite
        self.net = UNet(**o)
        self.net.load_state_dict(sd)
        self.net.eval()
        r0 = self.cfg.row0                                       # lignes lues par le réseau : r0 .. H2 (multiple de 8)
        self._nr = H2 - r0
        self._rows = -(-self._nr // 8) * 8
        assert r0 + self._rows <= HP
        self._ov = None
        if engine == "openvino":
            import openvino as ov
            if ov_model:                                         # modèle OpenVINO déjà écrit (INT8)
                ovm = ov.Core().read_model(ov_model)
            else:
                with warnings.catch_warnings():                  # avertissement interne de PyTorch (trace)
                    warnings.simplefilter("ignore", FutureWarning)
                    ovm = ov.convert_model(self.net, example_input=torch.zeros(1, o["cin"], self._rows, W2))
            # un fil par cœur physique (l'hyperthreading ralentit) et dénormaux mis à zéro : sortie identique,
            # 1–1,5 ms de moins et p95 plus bas sur ce PC
            compiled = ov.Core().compile_model(ovm, "CPU", {"PERFORMANCE_HINT": "LATENCY",
                                                            "INFERENCE_NUM_THREADS": ov_threads or max(1, (os.cpu_count() or 2) // 2),
                                                            "CPU_DENORMALS_OPTIMIZATION": True})
            self._ov, self._ov_out = compiled.create_infer_request(), compiled.output(0)
        elif engine != "torch":
            raise ValueError(f"moteur inconnu : {engine}")
        self.net.to(memory_format=torch.channels_last)           # même calcul, ~30 % plus rapide sur CPU
        self._past = []                                          # (instant, grille) des dernières étapes
        self._x = np.zeros((1, o["cin"], self._rows, W2), np.float32)   # entrée ; lignes au-delà de H2 nulles

    @torch.inference_mode()
    def probability(self, ev50: Events, t_ref: int, ev50_old: Events | None = None,
                    ev50_right: Events | None = None) -> np.ndarray:
        """Probabilité « mobile » (H, W), float32, nulle sous les ``ROWS`` lignes annotées ; garde la grille de
        l'étape pour les suivantes. Grille passée : celle d'une étape d'il y a ``history_us`` (± 10 ms ; ± 25 ms si
        ``ev50_old`` est donné, les étapes tombant alors à des instants quelconques) ; sinon recalculée à partir de
        ``ev50_old`` ; sinon la grille courante. ``ev50_right`` : droite 50 ms, lue par un réseau à deux caméras."""
        x, r0, nr = self._x, self.cfg.row0, self._nr
        v = voxel(ev50, t_ref, row0=r0)
        x[0, :5, :nr] = v
        if self.cin == 15:
            x[0, 10:, :nr] = voxel(ev50_right, t_ref, row0=r0)
        if self.cin >= 10:
            tol = 25000 if ev50_old is not None else 10000
            age, old = min(((abs(t_ref - t - self.history_us), g) for t, g in self._past),
                           key=lambda a: a[0], default=(tol, None))            # grille la plus proche de 100 ms
            if age < tol:
                x[0, 5:10, :nr] = old
            elif ev50_old is not None:
                x[0, 5:10, :nr] = voxel(ev50_old, t_ref - self.history_us, row0=r0)
            else:
                x[0, 5:10, :nr] = v
            self._past = self._past[-5:] + [(t_ref, v)]
        if self._ov is not None:        # sigmoïde hors PyTorch : un appel PyTorch réveille ses 12 fils, qui restent
            p = expit(self._ov.infer({0: x})[self._ov_out][0, 0, :nr])   # actifs et ralentissent OpenVINO (×2,5)
        else:
            logit = self.net(torch.from_numpy(x).contiguous(memory_format=torch.channels_last))
            p = torch.sigmoid(logit)[0, 0, :nr].numpy()
        full = np.zeros((HEIGHT, WIDTH), np.float32)
        full[2 * r0:ROWS] = cv2.resize(p, (WIDTH, ROWS - 2 * r0), interpolation=cv2.INTER_LINEAR)
        return full

    def moving_query(self, prob: np.ndarray, evl: Events):
        """Pixels actifs signalés mobiles et événements correspondants : renvoie (xi, yi, query, moving), pixels
        entiers de chaque événement gauche, booléen par événement (requête de la stéréo), carte (H, W) du masque."""
        xi = np.clip(np.rint(evl.x), 0, WIDTH - 1).astype(np.int64)
        yi = np.clip(np.rint(evl.y), 0, HEIGHT - 1).astype(np.int64)
        query = prob[yi, xi] > self.cfg.threshold
        moving = np.zeros((HEIGHT, WIDTH), bool)
        moving[yi[query], xi[query]] = True
        if self.cfg.min_peak > 0:
            moving = keep_confident(moving, prob, self.cfg.min_peak, self.cfg.dilate_px)
            query &= moving[yi, xi]
        return xi, yi, query, moving

    def step(self, ev50: Events, evl: Events, ev_stereo: tuple, t_ref: int,
             ev50_old: Events | None = None, ev50_right: Events | None = None) -> LearnedResult:
        """``ev50`` : gauche 50 ms (réseau) ; ``evl`` : gauche 10 ms (pixels actifs, masque) ; ``ev_stereo`` :
        (gauche, droite) sur ``stereo_us`` ; ``ev50_old`` : gauche 50 ms finissant 100 ms plus tôt ;
        ``ev50_right`` : droite 50 ms (réseau à deux caméras)."""
        c, T = self.cfg, {}
        tic = time.perf_counter()
        prob = self.probability(ev50, t_ref, ev50_old, ev50_right)
        T["detecteur"] = 1000 * (time.perf_counter() - tic)
        tic = time.perf_counter()
        xi, yi, query, moving = self.moving_query(prob, evl)
        disp = np.zeros((HEIGHT, WIDTH), np.float32)
        n_query = n_matched = 0
        if query.any():
            disp = match_bm_strips(*ev_stereo, t_ref, moving, tau_us=c.stereo_us, block=c.bm_block,
                                   d_max=c.d_max, dilate_px=c.dilate_px)
            n_query, n_matched = int(moving.sum()), int((disp > 0).sum())
        T["stereo"] = 1000 * (time.perf_counter() - tic)
        tic = time.perf_counter()
        objects = detect_objects(moving, disp, self.cam, self.B, dilate_px=c.dilate_px, min_px=c.min_px,
                                 min_disp=c.min_disp, max_height_m=c.max_height_m, min_obj_disp=c.min_obj_disp,
                                 d_max=c.d_max)
        T["objets"] = 1000 * (time.perf_counter() - tic)
        act = np.zeros(HEIGHT * WIDTH, bool)                     # pixels actifs (diagnostic, hors chronomètre)
        act[yi * WIDTH + xi] = True
        return LearnedResult(moving, disp, objects, int(act.sum()), n_matched, T, n_query, prob)
