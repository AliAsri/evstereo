"""Précision 3D de la chaîne contre la vérité terrain de DSEC (disparité issue du LiDAR, 10 Hz).

DSEC ne publie pas la vérité de ses séquences de test : ``13_a`` n'en a pas. Mesure sur ``09_e`` (test, nuit) et,
signalés à part, sur la validation (``04_e`` jour, dernier quart de ``09_b`` nuit). Seules les étapes qui ont une
carte vraie au même instant sont évaluées (toutes les 100 ms ; la grille passée du réseau est celle de l'étape
précédente).

Deux niveaux :
    pixels : pixels mobiles appariés ayant une disparité vraie ; erreur |d − d_vraie| (px) et erreur relative de
             profondeur |d_vraie / d − 1| ;
    objets : profondeur de chaque objet détecté contre la profondeur de la disparité vraie médiane sur l'objet,
             au moins 5 valeurs vraies ; deux définitions : pixels de l'objet élargis de 7 × 7 (comme le
             regroupement ; définition principale) et de 3 × 3 seulement (« intérieur » : points sur l'objet).
Un objet est « mobile » si la moitié au moins de ses pixels est dans le masque DSEC-MOS.

Par classe de distance vraie (``CLASSES`` : proche, moyen, loin) : rappel des objets vrais (même définition que
``evaluate.py`` ; distance : médiane du LiDAR dans le masque vrai) et erreur de profondeur des objets mobiles
détectés. Priorité : la classe donnée par la stéréo est-elle celle du LiDAR ?

Usage :
    python scripts/eval_depth_gt.py --out outputs/profondeur.json
    python scripts/eval_depth_gt.py --seqs zurich_city_04_e zurich_city_09_b --out <json>   # validation seule
"""

from __future__ import annotations

from common import MASKS, MODEL, active, gt_depth, lidar_index, mos_gt, open_seq, save_json  # en premier

import argparse

import numpy as np

from evstereo.evaluation import mos_targets
from evstereo.io_dsec import load_disparity
from evstereo.learned import LearnedConfig, LearnedStereoPipeline

SEQS = {"zurich_city_09_e": (0.0, 1.0, "test"), "zurich_city_04_e": (0.0, 1.0, "validation"),
        "zurich_city_09_b": (0.75, 1.0, "validation")}            # séquence : (début, fin en fraction, rôle)

CLASSES, LIMITES = ("proche", "moyen", "loin"), (15.0, 30.0)      # moins de 15 m, de 15 à 30 m, plus de 30 m


def distance_stats(vrais, obj) -> dict:
    """``vrais`` : (distance vraie ou nan, retrouvé) par objet vrai ; ``obj`` : (distance stéréo, distance vraie,
    mobile) par objet détecté qui a une distance vraie."""
    v, o = np.asarray(vrais, float).reshape(-1, 2), np.asarray(obj, float).reshape(-1, 3)
    out = {}
    for c, nom in enumerate(CLASSES + ("sans LiDAR",)):
        k = np.isnan(v[:, 0]) if c == 3 else ~np.isnan(v[:, 0]) & (np.digitize(v[:, 0], LIMITES) == c)
        e = o[(o[:, 2] > 0) & (np.digitize(o[:, 1], LIMITES) == c)]
        rel = np.abs(e[:, 0] - e[:, 1]) / e[:, 1]
        out[nom] = dict(vrais=int(k.sum()), rappel=float(v[k, 1].mean()) if k.any() else None, mesures=len(e),
                        rel_med=float(np.median(rel)) if len(e) else None,
                        sup_25=float(np.mean(rel > 0.25)) if len(e) else None)
    prio = {}
    for nom, q in (("tous", o), ("mobiles", o[o[:, 2] > 0])):
        s, t = np.digitize(q[:, 0], LIMITES), np.digitize(q[:, 1], LIMITES)
        prio[nom] = dict(objets=len(q), classe_juste=int((s == t).sum()), proches=int((t == 0).sum()),
                         proches_annonces_plus_loin=int(((t == 0) & (s > 0)).sum()),
                         annonces_proches=int((s == 0).sum()), annonces_proches_a_tort=int(((s == 0) & (t > 0)).sum()))
    return dict(classes=out, priorite=prio)


def pixel_stats(err, rel) -> dict:
    if not err.size:
        return dict(n=0)
    return dict(n=int(err.size), epe_moy=float(err.mean()), epe_med=float(np.median(err)),
                sup_1px=float(np.mean(err > 1)), sup_3px=float(np.mean(err > 3)), rel_med=float(np.median(rel)))


def object_stats(rel, n_det) -> dict:
    rel = np.asarray(rel)
    return dict(detectes=int(n_det), avec_verite=int(rel.size),
                rel_med=float(np.median(rel)) if rel.size else None,
                sup_10=float(np.mean(rel > 0.1)) if rel.size else None,
                sup_25=float(np.mean(rel > 0.25)) if rel.size else None)


def run(seq, lo, hi, a) -> dict:
    sq = open_seq(seq)
    ts, cam, B, cfg = sq.ts, sq.cam, sq.B, LearnedConfig()
    lidar = lidar_index(seq)
    f_b = cam.fx * B
    pipe = LearnedStereoPipeline(a.model, cam, B, cfg, engine="openvino", ov_model=None if a.fp32 else a.model.replace(".pt", "_int8.xml"))
    allm = sorted((MASKS / seq).glob("*.png"))
    masks = [f for f in allm[int(lo * len(allm)):int(hi * len(allm))]   # étapes ayant une carte vraie au même
             if int(f.stem) + 1 < len(ts) and int(ts[int(f.stem) + 1]) in lidar][:a.n or None]   # instant
    err, rel = [], []
    obj = {k: [] for k in ("tous", "mobiles")}
    obj3 = {k: [] for k in obj}                                  # vérité « intérieur » (3 × 3)
    n_det = dict(tous=0, mobiles=0)
    vrais, paires = [], []                                       # pour ``distance_stats``
    for n, f in enumerate(masks):
        t1 = int(ts[int(f.stem) + 1])
        inputs, _ = sq.step_inputs(t1, cfg)
        gtd, valid = load_disparity(lidar[t1])
        mos = mos_gt(f)
        r = pipe.step(*inputs)
        m = (r.disp > 0) & valid
        err.append(np.abs(r.disp[m] - gtd[m]))
        rel.append(np.abs(gtd[m] / r.disp[m] - 1))
        det = np.zeros_like(mos)
        for o in r.objects:
            det |= o.mask
        for g in mos_targets(dict(gt=mos, act=active(inputs[1])))["gts"]:
            z = gt_depth(g, gtd, valid, f_b, 1)
            vrais.append((np.nan if z is None else z, (g & det).sum() >= 20))
        for o in r.objects:
            moving_obj = (o.mask & mos).sum() >= 0.5 * o.mask.sum()
            n_det["tous"] += 1
            n_det["mobiles"] += int(moving_obj)
            for store, dil in ((obj, 7), (obj3, 3)):
                z = gt_depth(o.mask, gtd, valid, f_b, dil)
                if z is not None:
                    e = abs(o.xyz[2] - z) / z
                    store["tous"].append(e)
                    if dil == 7:
                        paires.append((o.xyz[2], z, moving_obj))
                    if moving_obj:
                        store["mobiles"].append(e)
        print(f"\r{seq} : étape {n + 1}/{len(masks)}", end="", flush=True)
    print()
    sq.close()
    return dict(etapes=len(masks), pixels=pixel_stats(np.concatenate(err), np.concatenate(rel)),
                objets={k: object_stats(v, n_det[k]) for k, v in obj.items()},
                objets_interieur={k: object_stats(v, n_det[k]) for k, v in obj3.items()},
                distance=distance_stats(vrais, paires))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=list(SEQS), choices=list(SEQS))
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--fp32", action="store_true", help="réseau non quantifié (défaut : INT8, scripts/quantize_int8.py)")
    ap.add_argument("--n", type=int, default=0, help="étapes au plus par séquence (0 = toutes)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {f"{s} ({SEQS[s][2]})": run(s, *SEQS[s][:2], a) for s in a.seqs}
    save_json(a.out, res)

    pct = lambda v: f"{100 * v:5.1f} %" if v is not None else "    – "  # noqa: E731
    for name, r in res.items():
        p = r["pixels"]
        print(f"\n{name} : {r['etapes']} étapes ; pixels : {p['n']}, erreur médiane {p.get('epe_med', 0):.2f} px, "
              f"> 3 px {pct(p.get('sup_3px'))}, profondeur {pct(p.get('rel_med'))}")
        print(f"  {'objets':<24}{'détectés':>9}{'avec vérité':>12}{'erreur méd':>11}{'> 10 %':>8}{'> 25 %':>8}")
        for title, part in (("vérité 7 × 7", "objets"), ("vérité intérieur 3 × 3", "objets_interieur")):
            print(f"  {title}")
            for k, o in r[part].items():
                print(f"  {k:<24}{o['detectes']:>9}{o['avec_verite']:>12}{pct(o['rel_med']):>11}"
                      f"{pct(o['sup_10']):>8}{pct(o['sup_25']):>8}")
        for nom, c in r["distance"]["classes"].items():
            print(f"  {nom:<12}{c['vrais']:>5} objets vrais, rappel {pct(c['rappel'])} ; {c['mesures']:>5} mesures de "
                  f"profondeur, erreur médiane {pct(c['rel_med'])}, > 25 % {pct(c['sup_25'])}")
        for nom, d in r["distance"]["priorite"].items():
            print(f"  priorité ({nom}) : classe juste {d['classe_juste']}/{d['objets']} ; proches annoncés plus loin "
                  f"{d['proches_annonces_plus_loin']}/{d['proches']} ; annoncés proches à tort "
                  f"{d['annonces_proches_a_tort']}/{d['annonces_proches']}")
    print(f"\ndétail : {a.out}")


if __name__ == "__main__":
    main()
