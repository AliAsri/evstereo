"""Stéréo sur l'image entière ou sur les bandes des objets : temps et disparités, sur la validation seulement.

À chaque instant annoté, la chaîne (INT8) donne le masque des pixels mobiles ; trois variantes de la stéréo sont
alors chronométrées sur ce même masque, dans un ordre qui tourne d'un instant à l'autre :

- ``image`` : surfaces temporelles et StereoBM sur l'image entière ;
- ``bandes_surfaces_image`` : StereoBM sur les bandes des objets, surfaces sur l'image entière ;
- ``bandes`` : StereoBM et surfaces sur les seules bandes (``match_bm_strips``, chaîne finale).

Disparités comparées sur les pixels du masque, une valeur ≤ 0 valant « inconnue » comme dans la chaîne (StereoBM
rend des valeurs négatives différentes selon la largeur de l'image traitée là où il ne mesure rien) : part des pixels identiques à ``image``, cartes entièrement identiques et objets 3D
identiques (même nombre, mêmes positions). Le poste « stéréo » de ``evaluate.py`` comprend
en plus la construction du masque (``masque``, chronométré à part).

    python scripts/bench_stereo.py --out outputs/stereo_bandes.json
"""

from __future__ import annotations

from common import MASKS, MODEL, open_seq, save_json, since  # en premier : variables OpenMP

import argparse
import time

import cv2
import numpy as np

from evstereo import stereo
from evstereo.detection import D_MAX, detect_objects
from evstereo.io_dsec import HEIGHT, WIDTH
from evstereo.learned import LearnedConfig, LearnedStereoPipeline

VAL = (("zurich_city_04_e", 0.0, 1.0), ("zurich_city_09_b", 0.75, 1.0))
ALL = np.ones((HEIGHT, WIDTH), np.bool_)
_ts_region = stereo._ts_u8_region


def full_surfaces(x, y, t, region, t_ref, tau):
    """Surface temporelle sur toute l'image, quelle que soit la région (variante « surfaces sur l'image »)."""
    return _ts_region(x, y, t, ALL, t_ref, tau)


def stereo_image(evl, evr, t_ref, moving, tau, block, d_max=D_MAX):
    bm = cv2.StereoBM_create(numDisparities=d_max, blockSize=block)
    bm.setUniquenessRatio(0); bm.setTextureThreshold(0); bm.setSpeckleWindowSize(0)
    tl = _ts_region(evl.x, evl.y, evl.t, ALL, float(t_ref), float(tau))
    tr = _ts_region(evr.x, evr.y, evr.t, ALL, float(t_ref), float(tau))
    tl, tr = (cv2.copyMakeBorder(a, 0, 0, d_max + block, 0, cv2.BORDER_CONSTANT, value=0) for a in (tl, tr))
    d = bm.compute(tl, tr)[:, d_max + block:].astype(np.float32) / 16
    d[(d > np.arange(d.shape[1])) | ~moving] = 0
    return d


def stereo_strips(evl, evr, t_ref, moving, tau, block, surfaces_image: bool):
    stereo._ts_u8_region = full_surfaces if surfaces_image else _ts_region
    try:
        return stereo.match_bm_strips(evl, evr, t_ref, moving, tau_us=tau, block=block)
    finally:
        stereo._ts_u8_region = _ts_region


def objects_key(moving, disp, sq, c):
    objs = detect_objects(moving, disp, sq.cam, sq.B, min_px=c.min_px, min_disp=c.min_disp,
                          max_height_m=c.max_height_m, min_obj_disp=c.min_obj_disp)
    return [tuple(np.round(o.xyz, 6)) for o in objs]


def run(seq, lo, hi, model) -> dict:
    sq, c = open_seq(seq), LearnedConfig()
    pipe = LearnedStereoPipeline(model, sq.cam, sq.B, c, engine="openvino", ov_model=model.replace(".pt", "_int8.xml"))
    allm = sorted((MASKS / seq).glob("*.png"))
    masks = [f for f in allm[int(lo * len(allm)):int(hi * len(allm))] if int(f.stem) + 1 < len(sq.ts)]
    names = ("image", "bandes_surfaces_image", "bandes")
    T = {k: [] for k in names + ("masque",)}
    same_px = {k: [] for k in names[1:]}
    same_map = {k: 0 for k in names[1:]}
    same_obj = {k: 0 for k in names[1:]}
    n_obj, n_steps = 0, 0
    for n, f in enumerate(masks):
        t1 = int(sq.ts[int(f.stem) + 1])
        ev50, evl, (sl, sr), _, old, evr50 = sq.step_inputs(t1, c)[0]
        prob = pipe.probability(ev50, t1, old, evr50)
        tic = time.perf_counter()
        moving = pipe.moving_query(prob, evl)[3]
        T["masque"].append(1000 * (time.perf_counter() - tic))
        if n == 0 or not moving.any():                          # première étape : échauffement, non comptée
            continue
        fns = dict(image=lambda: stereo_image(sl, sr, t1, moving, c.stereo_us, c.bm_block),
                   bandes_surfaces_image=lambda: stereo_strips(sl, sr, t1, moving, c.stereo_us, c.bm_block, True),
                   bandes=lambda: stereo_strips(sl, sr, t1, moving, c.stereo_us, c.bm_block, False))
        out = {}
        for k in names[n % 3:] + names[:n % 3]:                  # ordre tournant
            tic = time.perf_counter()
            out[k] = fns[k]()
            T[k].append(1000 * (time.perf_counter() - tic))
        out = {k: np.where(v > 0, v, 0) for k, v in out.items()}   # ≤ 0 : disparité inconnue
        ref, key_ref = out["image"][moving], objects_key(moving, out["image"], sq, c)
        n_obj += len(key_ref)
        n_steps += 1
        for k in names[1:]:
            eq = out[k][moving] == ref
            same_px[k].append(float(eq.mean()))
            same_map[k] += int(eq.all())
            same_obj[k] += int(objects_key(moving, out[k], sq, c) == key_ref)
        print(f"\r{seq} : étape {n + 1}/{len(masks)}", end="", flush=True)
    print()
    sq.close()
    return dict(etapes=n_steps, objets=n_obj, temps_ms={k: float(np.mean(v)) for k, v in T.items()},
                pixels_identiques={k: float(np.mean(v)) for k, v in same_px.items()},
                cartes_identiques=same_map, etapes_objets_identiques=same_obj,
                temps_par_etape={k: np.round(v, 3).tolist() for k, v in T.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {s: run(s, lo, hi, a.model) for s, lo, hi in VAL}
    n = sum(r["etapes"] for r in res.values())
    tot = dict(etapes=n, objets=sum(r["objets"] for r in res.values()),
               temps_ms={k: sum(r["etapes"] * r["temps_ms"][k] for r in res.values()) / n
                         for k in ("image", "bandes_surfaces_image", "bandes", "masque")},
               cartes_identiques={k: sum(r["cartes_identiques"][k] for r in res.values())
                                  for k in ("bandes_surfaces_image", "bandes")},
               etapes_objets_identiques={k: sum(r["etapes_objets_identiques"][k] for r in res.values())
                                         for k in ("bandes_surfaces_image", "bandes")},
               pixels_identiques={k: sum(r["etapes"] * r["pixels_identiques"][k] for r in res.values()) / n
                                  for k in ("bandes_surfaces_image", "bandes")})
    res["total"] = tot
    save_json(a.out, res)
    print(f"{n} étapes, {tot['objets']} objets")
    for k, v in tot["temps_ms"].items():
        print(f"  {k:<24}{v:6.2f} ms")
    for k in ("bandes_surfaces_image", "bandes"):
        print(f"  {k} : pixels identiques {100 * tot['pixels_identiques'][k]:.3f} %, cartes identiques "
              f"{tot['cartes_identiques'][k]}/{n}, étapes aux objets identiques {tot['etapes_objets_identiques'][k]}/{n}")
    print(f"détail : {a.out}")


if __name__ == "__main__":
    main()
