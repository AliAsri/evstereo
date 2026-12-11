"""Évaluation de la chaîne en mode continu sur DSEC-MOS : temps de calcul, temps de réaction et détection.

Mode continu : chaque étape repart dès la fin de la précédente ; la qualité est mesurée à chaque masque DSEC-MOS
(toutes les 50 ms) et la réaction est calculée à partir des temps de calcul mesurés
(``evaluation.continuous_reaction``). Temps de calcul = rectification + détecteur + stéréo + objets, après une étape
d'échauffement non comptée ; seule la lecture des fichiers est exclue. La rectification comptée est celle des fenêtres
entières de l'étape (gauche 50 ms, droite 30 ms) : borne haute, un système au fil de l'eau ne rectifiant que les
événements arrivés depuis l'étape précédente.

Détection (``evaluation.match_objects``, objets tels que la chaîne les forme) : métrique plusieurs-à-un, un-à-un et
IoU pixel ; intervalles à 95 % par bootstrap en blocs d'une seconde (20 étapes ; les étapes voisines sont corrélées).

Détection précoce (``evaluation.track_step``) : délai de première détection des objets vrais apparus pendant la
séquence, et rappel selon la vitesse apparente de l'objet dans l'image (déplacement de son centre entre deux masques).

Mesures de l'article DSEC-MOS (Zhou et al., 2024 ; segmentation vidéo, DAVIS) : J (IoU des masques) et F (contours, à
0,008 × diagonale près), moyenne et « recall » (part des étapes à plus de 0,5), sur les 440 lignes annotées ; le masque
prédit est l'union des enveloppes convexes des objets détectés.

Usage :
    python scripts/evaluate.py --split val  --out <json>    # validation : 04_e, dernier quart de 09_b
    python scripts/evaluate.py --split test --out <json>    # test : 13_a (jour), 09_e (nuit), une fois
    python scripts/evaluate.py --split nouveau --out <json> # test vierge : 13_b, une fois (protocole écrit d'avance)
"""

from __future__ import annotations

from common import MASKS, MODELS, active, mos_gt, open_seq, save_json, since  # en premier : variables OpenMP

import argparse
import time

import numpy as np

from evstereo.evaluation import (block_bootstrap, continuous_reaction, delay_summary, first_detection_delays,
                                 hull_mask, match_objects, mos_targets, object_scores, region_contour, timing_stats,
                                 track_step)
from evstereo.io_dsec import rectify
from evstereo.learned import ROWS, LearnedConfig, LearnedStereoPipeline

SPLITS = dict(val=(("zurich_city_04_e", 0.0, 1.0), ("zurich_city_09_b", 0.75, 1.0)),
              test=(("zurich_city_13_a", 0.0, 1.0), ("zurich_city_09_e", 0.0, 1.0)),
              nouveau=(("zurich_city_13_b", 0.0, 1.0),))    # test vierge : outputs/protocole_test_13_b.md
SPEED_BINS = (0, 30, 70, np.inf)         # vitesse apparente (px/s) : tertiles de la validation, arrondis
TOL_F = round(0.008 * np.hypot(640, ROWS))   # tolérance des contours (DAVIS) : 6 px


def run(seq: str, lo: float, hi: float, a) -> dict:
    sq = open_seq(seq)
    cam, B, cfg = sq.cam, sq.B, LearnedConfig()
    if a.ablation in ("hauteur", "3d"):                          # étude d'ablation (validation seulement)
        cfg.max_height_m = 0.0
    if a.ablation == "3d":
        cfg.min_disp = 0
    pipe = LearnedStereoPipeline(a.model, cam, B, cfg, engine="openvino", ov_threads=a.cores or None,
                                 ov_model=None if a.fp32 else a.model.replace(".pt", "_int8.xml"))
    allm = sorted((MASKS / seq).glob("*.png"))
    masks = [f for f in allm[int(lo * len(allm)):int(hi * len(allm))] if int(f.stem) + 1 < len(sq.ts)][:a.n or None]
    t1 = int(sq.ts[int(masks[0].stem) + 1])                      # échauffement, non compté
    ev50, evl, evs, _ = sq.step_inputs(t1, cfg)
    pipe.step(ev50, evl, evs, t1)
    lat, stages, rect, cnt, frac_q, frac_m, n_obj = [], {}, [], [], [], [], []
    suivi, vitesses, jf = {}, [], []
    for n, f in enumerate(masks):
        t1 = int(sq.ts[int(f.stem) + 1])
        raw50, rawr = sq.slicers["left"].get(t1 - 50000, t1), sq.slicers["right"].get(t1 - cfg.stereo_us, t1)
        tic = time.perf_counter()                                # rectification des deux fenêtres de l'étape
        ev50, evr = rectify(raw50, sq.maps["left"]), rectify(rawr, sq.maps["right"])
        rect.append(1000 * (time.perf_counter() - tic))
        evl = since(ev50, t1 - 10000)
        old50 = sq.events("left", t1 - 150000, t1 - 100000)      # déjà rectifiés 100 ms plus tôt
        act = active(evl)
        z = mos_targets(dict(gt=mos_gt(f), act=act))
        r = pipe.step(ev50, evl, (since(ev50, t1 - cfg.stereo_us), evr), t1, old50)
        lat.append(rect[-1] + sum(r.times_ms.values()))
        for k, v in r.times_ms.items():
            stages.setdefault(k, []).append(v)
        cnt.append(match_objects([o.mask for o in r.objects], z))
        det = np.zeros_like(act)
        for o in r.objects:
            det |= o.mask
        vitesses += [(20 * m, f) for m, f in track_step(z["gt"], act, det, suivi, n) if m is not None]   # px/s
        jf.append(region_contour(hull_mask([o.mask for o in r.objects], act.shape)[:ROWS], z["gt"][:ROWS], TOL_F))
        frac_q.append(r.n_query / max(r.n_active, 1))
        frac_m.append(r.n_matched / max(r.n_active, 1))
        n_obj.append(len(r.objects))
        print(f"\r{seq} : étape {n + 1}/{len(masks)}", end="", flush=True)
    print()
    sq.close()
    return dict(etapes=len(masks), latence=dict(timing_stats(lat), **continuous_reaction(lat)),
                postes=dict(rectification=float(np.mean(rect)), **{k: float(np.mean(v)) for k, v in stages.items()}),
                detection=object_scores(np.sum(cnt, 0), len(cnt)), comptes_par_etape=np.asarray(cnt).tolist(),
                pixels_masque=float(np.mean(frac_q)), pixels_apparies=float(np.mean(frac_m)),
                objets_par_etape=float(np.mean(n_obj)),
                delais_premiere_detection=first_detection_delays(suivi.get("pistes", {})),
                vitesse_retrouve=vitesses, davis=davis_scores(jf))


def davis_scores(jf) -> dict:
    j, f = np.asarray(jf).T
    return dict(J_moyenne=float(j.mean()), J_recall=float((j > 0.5).mean()), F_moyenne=float(f.mean()),
                F_recall=float((f > 0.5).mean()), JF_moyenne=float((j.mean() + f.mean()) / 2))


def speed_recall(rows) -> list:
    """Rappel des objets vrais par tranche de vitesse apparente (``SPEED_BINS``) : [bas, haut, objets, rappel]."""
    v = np.asarray(rows, float).reshape(-1, 2)
    out = []
    for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        k = (v[:, 0] >= lo) & (v[:, 0] < hi)
        out.append([lo, hi, int(k.sum()), float(v[k, 1].mean()) if k.any() else None])
    return out


def limit_cores(n: int) -> None:
    """Simule un processeur de ``n`` cœurs : processus attaché à un fil logique de chacun des ``n`` premiers cœurs
    physiques (Windows, 2 fils logiques par cœur sur ce PC), et ``n`` fils pour numba, OpenCV et OpenVINO."""
    import sys
    if sys.platform != "win32":
        raise SystemExit("--cores n'est disponible que sous Windows (affinité par SetProcessAffinityMask)")
    import ctypes
    import cv2
    import numba
    mask = sum(1 << (2 * i) for i in range(n))
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    assert k32.SetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.c_size_t(mask))
    numba.set_num_threads(n)
    cv2.setNumThreads(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLITS), required=True)
    ap.add_argument("--model", default=str(MODELS / "unet_mos_EP_12seq.pt"))
    ap.add_argument("--n", type=int, default=0, help="étapes au plus par séquence (0 = toutes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp32", action="store_true", help="réseau non quantifié (défaut : INT8, scripts/quantize_int8.py)")
    ap.add_argument("--cores", type=int, default=0,
                    help="limite le processus à N cœurs physiques et N fils (numba, OpenCV, OpenVINO) ; 0 = défaut")
    ap.add_argument("--ablation", choices=["hauteur", "3d"],
                    help="hauteur : sans filtre de hauteur ; 3d : ni filtre de hauteur ni disparités requises")
    a = ap.parse_args()
    if a.cores:
        limit_cores(a.cores)
    seqs = SPLITS[a.split]
    res = {s: run(s, lo, hi, a) for s, lo, hi in seqs}
    per = [np.asarray(res[s]["comptes_par_etape"]) for s, _, _ in seqs]
    n = sum(len(p) for p in per)
    reac = {k: sum(res[s]["etapes"] * res[s]["latence"][k] for s, _, _ in seqs) / n
            for k in ("moyenne", "reaction_moyenne", "reaction_pire")}   # moyennes pondérées par les étapes
    for s, _, _ in seqs:
        res[s]["premiere_detection"] = delay_summary(res[s]["delais_premiere_detection"])
        res[s]["rappel_par_vitesse"] = speed_recall(res[s]["vitesse_retrouve"])
    res["total"] = dict(object_scores(np.sum([p.sum(0) for p in per], 0), n), latence=reac,
                        ic95=block_bootstrap(per, block=20),             # blocs d'une seconde
                        premiere_detection=delay_summary(sum((res[s]["delais_premiere_detection"] for s, _, _ in seqs),
                                                             [])),
                        rappel_par_vitesse=speed_recall(sum((res[s]["vitesse_retrouve"] for s, _, _ in seqs), [])))
    save_json(a.out, res)

    pc = lambda v: f"{100 * v:5.1f}"  # noqa: E731
    print(f"\n{'séquence':<18}{'calcul':>8}{'p95':>6}{'réaction':>9}{'pire':>6}{'P':>7}{'R':>7}{'F1':>7}"
          f"{'F1 1:1':>8}{'IoU':>7}")
    for s, _, _ in seqs:
        L, D = res[s]["latence"], res[s]["detection"]
        print(f"{s:<18}{L['moyenne']:>8.1f}{L['p95']:>6.0f}{L['reaction_moyenne']:>9.0f}{L['reaction_pire']:>6.0f}"
              f"{pc(D['precision']):>7}{pc(D['rappel']):>7}{pc(D['f1']):>7}{pc(D['f1_1a1']):>8}{pc(D['iou_pixels']):>7}")
        print(f"{'':<18}postes : " + ", ".join(f"{k} {v:.1f} ms" for k, v in res[s]["postes"].items())
              + f" ; masque {100 * res[s]['pixels_masque']:.1f} % des pixels actifs")
    T = res["total"]
    print(f"{'total':<18}{T['latence']['moyenne']:>8.1f}{'':>6}{T['latence']['reaction_moyenne']:>9.0f}"
          f"{T['latence']['reaction_pire']:>6.0f}{pc(T['precision']):>7}{pc(T['rappel']):>7}{pc(T['f1']):>7}"
          f"{pc(T['f1_1a1']):>8}{pc(T['iou_pixels']):>7}")
    print(f"IC 95 % (blocs d'1 s) : F1 [{pc(T['ic95']['f1'][0])} ; {pc(T['ic95']['f1'][1])}]")
    for s in [s for s, _, _ in seqs] + ["total"]:
        P = res[s]["premiere_detection"]
        print(f"{s:<18}nouveaux objets {P['objets']} : retrouvés dès l'apparition {pc(P['part_des_0'])} %, "
              f"<= 1 étape {pc(P['part_des_1'])} %, <= 4 étapes {pc(P['part_des_4'])} %, jamais {P['jamais']} ; "
              "rappel par vitesse " + ", ".join(f"[{lo:g} ; {hi:g}[ px/s : {pc(r) if r is not None else '  —  '} % "
                                               f"({k})" for lo, hi, k, r in res[s]["rappel_par_vitesse"]))
    for s, _, _ in seqs:
        Dv = res[s]["davis"]
        print(f"{s:<18}DAVIS : J {pc(Dv['J_moyenne'])} (recall {pc(Dv['J_recall'])}), F {pc(Dv['F_moyenne'])} "
              f"(recall {pc(Dv['F_recall'])}), J&F {pc(Dv['JF_moyenne'])}")
    print(f"détail : {a.out}")


if __name__ == "__main__":
    main()
