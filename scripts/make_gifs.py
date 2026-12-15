"""GIF de la chaîne en mode continu sur DSEC-MOS : 1 image = 1 masque DSEC-MOS, toutes les 50 ms (lecture en temps
réel) ; réaction affichée ≈ 1,5 × calcul (``evaluation.continuous_reaction``).

Quatre panneaux : événements | probabilité du U-Net + vérité DSEC-MOS | disparité (StereoBM sur les bandes des
objets) | objets 3D ; avec ``--gt``, la profondeur vraie (LiDAR, une image sur deux) est affichée sous chaque objet.
Le temps affiché est le calcul de l'étape mesuré dans ce script, rectification comprise comme dans ``evaluate.py``
(lecture et dessin exclus ; PC non dédié). Extrait montré : les
``--n`` étapes consécutives où la vérité DSEC-MOS a le plus de pixels mobiles (choix fait sur la vérité seule, pas
sur les sorties de la chaîne).

Usage :
    python scripts/make_gifs.py --seq zurich_city_13_a --out outputs/gif/continu_13_a_jour.gif
    python scripts/make_gifs.py --seq zurich_city_09_e --gt --out outputs/gif/continu_09_e_nuit.gif
    python scripts/make_gifs.py --seq zurich_city_09_e --gt --scale 0.5 --out outputs/gif/continu_09_e_nuit_leger.gif
"""

from __future__ import annotations

from common import MASKS, MODELS, gt_depth, lidar_index, mos_gt, open_seq  # en premier

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evstereo.io_dsec import HEIGHT, WIDTH, load_disparity
from evstereo.learned import LearnedConfig, LearnedStereoPipeline

GREEN, ORANGE, CYAN, WHITE = (60, 230, 90), (255, 150, 30), (60, 200, 255), (255, 255, 255)
DMAX = 50.0                                    # échelle de couleur des disparités (px)


def font(size, bold=False):
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def fr(v, nd=1):
    return f"{v:.{nd}f}".replace(".", ",")


def pix(ev):
    return (np.clip(np.rint(ev.y), 0, HEIGHT - 1).astype(int), np.clip(np.rint(ev.x), 0, WIDTH - 1).astype(int))


def events_rgb(ev):
    img = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    y, x = pix(ev)
    pos = ev.p > 0
    img[y[pos], x[pos]] = (255, 90, 70)
    img[y[~pos], x[~pos]] = (70, 150, 255)
    return img


def events_gray(ev, level=110):
    c = np.zeros((HEIGHT, WIDTH), np.float32)
    np.add.at(c, pix(ev), 1)
    return np.dstack([np.clip(c * level, 0, level).astype(np.uint8)] * 3)


def colorize(v, vmax, cmap):
    return cv2.applyColorMap(np.clip(v / vmax * 255, 0, 255).astype(np.uint8), cmap)[..., ::-1]


def paint_disp(base, disp, grow=3):
    """Disparités (> 0) en couleur sur ``base`` ; points grossis pour être visibles une fois l'image réduite."""
    d = cv2.dilate(disp.astype(np.float32), np.ones((grow, grow), np.uint8)) if grow > 1 else disp
    out = base.copy()
    m = d > 0
    out[m] = colorize(d, DMAX, cv2.COLORMAP_TURBO)[m]
    return out


def outline(img, mask, color, thick=2):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, color, thick)
    return img


def panel(img, size, title, sub=None):
    """Image réduite à ``size`` avec titre (et sous-titre) en haut à gauche ; renvoie une image PIL."""
    p = Image.fromarray(np.ascontiguousarray(img)).resize(size, Image.BILINEAR)
    d = ImageDraw.Draw(p, "RGBA")
    f = font(15, True)
    lines = [(title, f)] + ([(sub, font(13))] if sub else [])
    h = sum(d.textbbox((0, 0), t, font=ff)[3] + 4 for t, ff in lines) + 6
    w = max(d.textbbox((0, 0), t, font=ff)[2] for t, ff in lines) + 14
    d.rectangle([0, 0, w, h], fill=(0, 0, 0, 170))
    y = 4
    for t, ff in lines:
        d.text((7, y), t, font=ff, fill=WHITE)
        y += d.textbbox((0, 0), t, font=ff)[3] + 4
    return p


def draw_objects(p, objects, scale, gt_mask, depth_fn=None):
    """Boîtes et profondeurs des objets ; ``depth_fn(masque)`` : profondeur vraie affichée entre parenthèses."""
    d = ImageDraw.Draw(p, "RGBA")
    f = font(13, True)
    placed = []                                                  # étiquettes déjà posées (pas de chevauchement)
    for o in objects:
        x, y, w, h = o.box
        ok = (o.mask & gt_mask).sum() >= 0.5 * o.mask.sum()
        col = GREEN if ok else ORANGE
        box = [x * scale, y * scale, (x + w) * scale, (y + h) * scale]
        d.rectangle(box, outline=col, width=2)
        txt = f"{'≤ ' if o.at_limit else ''}{fr(o.xyz[2])} m"     # limite de la plage de disparité
        if depth_fn is not None:
            z = depth_fn(o.mask)
            txt += f" (vrai {fr(z)})" if z is not None else ""
        tb = d.textbbox((0, 0), txt, font=f)
        lw, lh = tb[2] + 6, tb[3] + 3
        ty = box[1] - lh if box[1] > lh else box[3] + 2
        while any(box[0] < q[2] and box[0] + lw > q[0] and ty < q[3] and ty + lh > q[1] for q in placed):
            ty += lh
        placed.append((box[0], ty, box[0] + lw, ty + lh))
        d.rectangle([box[0], ty, box[0] + lw, ty + lh], fill=(0, 0, 0, 190))
        d.text((box[0] + 3, ty + 1), txt, font=f, fill=col)
    return p


def header(width, lines, h=50):
    im = Image.new("RGB", (width, h), (18, 18, 22))
    d = ImageDraw.Draw(im)
    d.text((10, 5), lines[0], font=font(17, True), fill=WHITE)
    d.text((10, 28), lines[1], font=font(15), fill=(210, 210, 210))
    return im


def busiest(masks, n):
    """Début des ``n`` étapes consécutives où la vérité DSEC-MOS compte le plus de pixels mobiles."""
    s = np.array([(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 0).sum() for f in masks], float)
    if len(s) <= n:
        return 0
    c = np.convolve(s, np.ones(n), "valid")
    return int(np.argmax(c))


def save_animation(frames, out, colors: int) -> None:
    """GIF (palette commune de ``colors`` couleurs) ou, si ``out`` finit par ``.webp``, WebP : bien plus léger."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    opts = dict(save_all=True, duration=50, loop=0)
    if out.suffix == ".webp":
        frames[0].save(out, append_images=frames[1:], quality=25, method=4, **opts)
    else:
        pal = Image.fromarray(np.vstack([np.asarray(frames[k]) for k in np.linspace(0, len(frames) - 1, 6).astype(int)]))
        pal = pal.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        pal.putpalette(pal.getpalette()[:3 * colors] + [*GREEN, *ORANGE, *CYAN, *WHITE])   # couleurs des boîtes exactes
        gif = [fm.quantize(palette=pal, dither=Image.Dither.NONE) for fm in frames]
        gif[0].save(out, append_images=gif[1:], optimize=True, **opts)
    print(f"{out} : {len(frames)} images, {out.stat().st_size / 1e6:.1f} Mo")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--gt", action="store_true", help="profondeur vraie (LiDAR) affichée sous chaque objet")
    ap.add_argument("--n", type=int, default=160, help="nombre d'étapes (160 = 8 s)")
    ap.add_argument("--start", type=int, default=None, help="première étape (défaut : extrait le plus actif)")
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--model", default=str(MODELS / "unet_mos_EP_12seq.pt"))
    ap.add_argument("--fp32", action="store_true", help="réseau non quantifié (défaut : INT8, scripts/quantize_int8.py)")
    ap.add_argument("--out", required=True, help="fichier .gif ou .webp")
    a = ap.parse_args()

    sq = open_seq(a.seq)
    ts, cam, B, cfg = sq.ts, sq.cam, sq.B, LearnedConfig()
    pipe = LearnedStereoPipeline(a.model, cam, B, cfg, engine="openvino", ov_model=None if a.fp32 else a.model.replace(".pt", "_int8.xml"))
    lidar = lidar_index(a.seq) if a.gt else {}
    masks = [f for f in sorted((MASKS / a.seq).glob("*.png")) if int(f.stem) + 1 < len(ts)]
    s0 = busiest(masks, a.n) if a.start is None else a.start
    masks = masks[s0:s0 + a.n]
    role = {"13_a": "test", "09_e": "test", "13_b": "gardée de côté", "04_e": "validation"}.get(a.seq[-4:], "apprentissage")
    kind = f"{role}, {'nuit' if '09' in a.seq else 'jour'}"
    PW, PH = int(WIDTH * a.scale), int(HEIGHT * a.scale)

    t_first = int(ts[int(masks[0].stem) + 1])
    ev50, evl, evs, _ = sq.step_inputs(t_first, cfg)             # échauffement (compilation numba), non montré
    pipe.step(ev50, evl, evs, t_first)
    frames = []
    for n, f in enumerate(masks):
        t1 = int(ts[int(f.stem) + 1])
        (ev50, evl, evs, old), rect = sq.timed_inputs(t1, cfg)
        gt = mos_gt(f)
        r = pipe.step(ev50, evl, evs, t1, old)
        T = r.times_ms
        total = rect + sum(T.values())
        gray = events_gray(evl)
        depth_fn = None
        if a.gt and t1 in lidar:                                 # LiDAR à 10 Hz : une image sur deux
            gtd, valid = load_disparity(lidar[t1])

            def depth_fn(mask, gtd=gtd, valid=valid):
                return gt_depth(mask, gtd, valid, cam.fx * B)
        heat = (0.4 * gray + 0.6 * colorize(r.prob, 1.0, cv2.COLORMAP_INFERNO)).astype(np.uint8)
        outline(heat, gt, GREEN)
        cv2.line(heat, (0, 2 * cfg.row0), (WIDTH - 1, 2 * cfg.row0), (110, 110, 110), 1)   # au-dessus : non lu
        frac = 100 * r.n_query / max(r.n_active, 1)
        p1 = panel(events_rgb(evl), (PW, PH), "1. Événements gauches (10 ms)", "rouge : ON · bleu : OFF")
        p2 = panel(heat, (PW, PH), "2. U-Net : probabilité « mobile »", "vert : vérité DSEC-MOS · gris : limite du réseau")
        p3 = panel(paint_disp(gray, r.disp), (PW, PH), "3. StereoBM sur les objets",
                   f"pixels mobiles : {fr(frac)} % des pixels actifs")
        p4 = draw_objects(panel(outline(gray.copy(), gt, (40, 120, 50), 1), (PW, PH), "4. Objets 3D (profondeur Z)",
                                "vert : objet mobile vrai · orange : faux"), r.objects, a.scale, gt, depth_fn)
        frame = Image.new("RGB", (2 * PW, 2 * PH + 50))
        frame.paste(header(2 * PW, [f"{a.seq} ({kind}) — t = {fr((t1 - t_first) / 1e6)} s — mode continu, "
                                    f"réaction ≈ {fr(1.5 * total, 0)} ms",
                                    f"calcul de l'étape : {fr(total, 0)} ms (rectification {fr(rect, 0)} · "
                                    f"détecteur {fr(T['detecteur'], 0)} · "
                                    f"stéréo {fr(T['stereo'], 0)} · objets {fr(T['objets'], 0)})"
                                    f" — {len(r.objects)} objet(s)"]), (0, 0))
        for k, p in enumerate((p1, p2, p3, p4)):
            frame.paste(p, ((k % 2) * PW, 50 + (k // 2) * PH))
        frames.append(frame)
        print(f"\r{a.seq} : image {n + 1}/{len(masks)}", end="", flush=True)
    print()
    sq.close()
    save_animation(frames, a.out, 160)
    print(f"étapes {s0} à {s0 + len(frames) - 1}")


if __name__ == "__main__":
    main()
