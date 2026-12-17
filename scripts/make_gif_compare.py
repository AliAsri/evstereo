"""GIF de comparaison : caméra classique (images couleur à 20 i/s + YOLO11n) contre caméra événementielle (chaîne).

À chaque instant annoté (toutes les 50 ms), côte à côte et dans le même repère (image couleur reportée dans la vue
événementielle par l'homographie de ``eval_frames.rect1_to_rect0``) :

- à gauche, l'image couleur de cet instant et les boîtes de YOLO11n (OpenVINO FP32, score ≥ 0,4 choisi sur la
  validation, sans filtre de mouvement, comme dans ``eval_frames.py``) ;
- à droite, les événements des 10 dernières ms et les objets 3D de la chaîne (INT8), avec leur distance.

Contour blanc : vérité DSEC-MOS. Les temps affichés sont ceux de l'étape (calcul, lecture exclue) ; les réactions
moyennes de l'en-tête sont celles mesurées en test dans une même session (``outputs/temps_comparaison.json``).

    python scripts/make_gif_compare.py --seq zurich_city_13_a --out outputs/gif/comparaison_13_a.gif
"""

from __future__ import annotations

from common import MASKS, MODEL, mos_gt, open_seq  # en premier : variables OpenMP

import argparse
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eval_frames import RGB, Detector, rect1_to_rect0, to_event_boxes
from evstereo.io_dsec import HEIGHT, WIDTH
from evstereo.learned import LearnedConfig, LearnedStereoPipeline
from make_gifs import (CYAN, GREEN, ORANGE, WHITE, busiest, draw_objects, events_gray, font, fr, header, outline,
                       panel, save_animation)

YOLO_SCORE = 0.4                                   # seuil choisi sur la validation (eval_frames.py --choose)


def draw_boxes(p, boxes, labels, scale, gt):
    d = ImageDraw.Draw(p, "RGBA")
    f = font(13, True)
    for (x0, y0, x1, y1), lab in zip(boxes, labels):
        ok = gt[int(y0):int(y1) + 1, int(x0):int(x1) + 1].any()
        col = CYAN if ok else ORANGE
        b = [x0 * scale, y0 * scale, x1 * scale, y1 * scale]
        d.rectangle(b, outline=col, width=2)
        tb = d.textbbox((0, 0), lab, font=f)
        ty = b[1] - tb[3] - 3 if b[1] > tb[3] + 3 else b[3] + 2
        d.rectangle([b[0], ty, b[0] + tb[2] + 6, ty + tb[3] + 3], fill=(0, 0, 0, 190))
        d.text((b[0] + 3, ty + 1), lab, font=f, fill=col)
    return p


def footer(width, left, right, h=30):
    im = Image.new("RGB", (width, h), (18, 18, 22))
    d = ImageDraw.Draw(im)
    d.text((10, 6), left, font=font(15, True), fill=CYAN)
    d.text((width // 2 + 10, 6), right, font=font(15, True), fill=GREEN)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--n", type=int, default=120, help="nombre d'étapes (120 = 6 s)")
    ap.add_argument("--start", type=int, default=None, help="première étape (défaut : extrait le plus actif)")
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--out", required=True, help="fichier .gif ou .webp")
    a = ap.parse_args()

    sq, cfg = open_seq(a.seq), LearnedConfig()
    model = str(MODEL)
    pipe = LearnedStereoPipeline(model, sq.cam, sq.B, cfg, engine="openvino", ov_model=model.replace(".pt", "_int8.xml"))
    det, H = Detector("yolo"), rect1_to_rect0(a.seq)
    masks = [f for f in sorted((MASKS / a.seq).glob("*.png")) if int(f.stem) + 1 < len(sq.ts)]
    s0 = busiest(masks, a.n) if a.start is None else a.start
    masks = masks[s0:s0 + a.n]
    read = lambda k: cv2.imread(str(RGB / a.seq / f"{k:06d}.png"))  # noqa: E731
    PW, PH = int(WIDTH * a.scale), int(HEIGHT * a.scale)

    t_first = int(sq.ts[int(masks[0].stem) + 1])                 # échauffement des deux côtés, non montré
    pipe.step(*sq.step_inputs(t_first, cfg)[0])
    bgr = read(int(masks[0].stem) + 1)
    det(bgr[..., ::-1].copy(), bgr)
    frames = []
    for n, f in enumerate(masks):
        k = int(f.stem) + 1                                      # masque i <-> image i + 1 (convention DSEC-MOS)
        t1 = int(sq.ts[k])
        gt = mos_gt(f)
        bgr = read(k)
        rgb = bgr[..., ::-1].copy()
        tic = time.perf_counter()
        b, s, c = det(rgb, bgr)
        ms_yolo = 1000 * (time.perf_counter() - tic)
        keep = s >= YOLO_SCORE
        eb, ok = to_event_boxes(b[keep], H)
        labels = [f"{det.cls[int(ci)]} {fr(si, 2)}" for ci, si in zip(c[keep][ok], s[keep][ok])]
        inputs, rect = sq.step_inputs(t1, cfg)
        evl, r = inputs[1], pipe.step(*inputs)
        ms_ev = rect + sum(r.times_ms.values())             # rectification comprise, comme dans evaluate.py

        view = cv2.warpPerspective(rgb, H, (WIDTH, HEIGHT))      # image couleur dans la vue événementielle
        outline(view, gt, WHITE, 2)
        pl = draw_boxes(panel(view, (PW, PH), "Caméra classique (20 i/s) + YOLO11n",
                              "bleu : objet mobile vrai · orange : autre"), eb[ok], labels, a.scale, gt)
        gray = events_gray(evl)
        outline(gray, gt, WHITE, 1)
        pr = draw_objects(panel(gray, (PW, PH), "Caméra événementielle + chaîne (INT8)",
                                "vert : objet mobile vrai · orange : faux · Z : distance"), r.objects, a.scale, gt)
        frame = Image.new("RGB", (2 * PW, PH + 80))
        frame.paste(header(2 * PW, [f"{a.seq} — t = {fr((t1 - t_first) / 1e6)} s — même instant, même ordinateur (CPU)",
                                    "Réaction moyenne en test, même session : caméra classique (20 i/s) + YOLO11n 50 ms · événements 38 ms"]), (0, 0))
        frame.paste(pl, (0, 50))
        frame.paste(pr, (PW, 50))
        frame.paste(footer(2 * PW, f"calcul {fr(ms_yolo, 0)} ms + attente de l'image (0 à 50 ms)",
                           f"calcul {fr(ms_ev, 0)} ms, sans attente (mode continu)"), (0, 50 + PH))
        frames.append(frame)
        print(f"\r{a.seq} : image {n + 1}/{len(masks)}", end="", flush=True)
    print()
    sq.close()
    save_animation(frames, a.out, 200)
    print(f"étapes {s0} à {s0 + len(frames) - 1}")


if __name__ == "__main__":
    main()
