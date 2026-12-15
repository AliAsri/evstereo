"""Comparaison avec une caméra classique : détecteurs d'objets sur les images couleur de DSEC (20 images/s).

Détecteurs pré-entraînés sur COCO, sans réapprentissage : YOLO11n (ultralytics, exporté en OpenVINO FP32,
images 640 × 640), SSDLite320-MobileNetV3 (torchvision, réseau en OpenVINO FP32) et Faster R-CNN ResNet-50 FPN (torchvision,
PyTorch FP32). Classes gardées : personne, vélo, voiture, moto, bus, camion. La chaîne
événementielle (``--det events``) passe par le même compte, ses objets réduits à leur boîte.

- **Alignement** : les boîtes de l'image couleur rectifiée (camRect1, 1440 × 1080) sont reportées dans l'image
  événementielle rectifiée (camRect0, 640 × 480) par l'homographie des rotations de calibration ; la translation
  (4,4 cm) est négligée : erreur de 5 px à 5 m, 12 px à 2 m.
- **Filtre de mouvement** (les détecteurs signalent aussi les objets immobiles) : homographie du fond entre l'image
  précédente et l'image courante (ORB + RANSAC), puis déplacement résiduel du centre de chaque boîte par rapport à
  la boîte de l'image précédente qui la recouvre le mieux, rapporté à sa hauteur ; une boîte sans correspondante
  est gardée. Le filtre n'ajoute pas d'attente : l'image précédente est déjà là.
- **Compte** (identique pour toutes les méthodes) : objets vrais = composantes du masque DSEC-MOS d'au moins
  100 pixels (lignes < 440), réduits à leur boîte ; appariement un-à-un glouton par IoU de boîtes décroissante,
  correct si IoU ≥ 0,5 (et ≥ 0,3, plus indulgent).
- **Temps** : calcul par image (détecteur, et filtre s'il est retenu), lecture du fichier exclue. Réaction d'une
  caméra à 20 images/s simulée image par image (``frame_reaction``) : attente de l'image, puis du détecteur s'il est
  occupé, puis calcul. ``--cadence`` refait cette simulation de 20 à 1000 images/s à partir des mêmes temps.
  Temps de pose et de transfert négligés (à l'avantage de la caméra classique).

Le script garde toutes les boîtes de score ≥ 0,05 et leur déplacement résiduel ; les seuils (score, mouvement)
sont choisis sur la validation (``--choose``) puis appliqués tels quels au test (``--apply``).

    python scripts/eval_frames.py --det yolo --split val --out outputs/images/yolo_val.json
    python scripts/eval_frames.py --choose outputs/images/yolo_val.json
    python scripts/eval_frames.py --det yolo --split test --out outputs/images/yolo_test.json
    python scripts/eval_frames.py --apply outputs/images/yolo_test.json --seuils outputs/images/yolo_val.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from common import DATA, MASKS, MODELS, SPLITS, mos_gt, save_json  # en premier : variables OpenMP

import cv2
import numpy as np
import yaml

from evstereo.evaluation import block_bootstrap

RGB = DATA / "rgb"                               # images couleur rectifiées : RGB / <séquence> / <i>.png
ROWS, MIN_GT_PX, PERIOD_MS = 440, 100, 50.0
COCO_YOLO = {0: "personne", 1: "velo", 2: "voiture", 3: "moto", 5: "bus", 7: "camion"}
COCO_TV = {1: "personne", 2: "velo", 3: "voiture", 4: "moto", 6: "bus", 8: "camion"}
SCORES = np.round(np.arange(0.10, 0.75, 0.05), 2)
MOTION = [None, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2]   # déplacement résiduel / hauteur ; None = sans filtre


def rect1_to_rect0(seq: str) -> np.ndarray:
    """Homographie camRect1 (couleur) -> camRect0 (événements), rotations seules."""
    c = yaml.safe_load(open(DATA / seq / "calibration" / "cam_to_cam.yaml", encoding="utf-8"))
    K = {k: np.array([[f[0], 0, f[2]], [0, f[1], f[3]], [0, 0, 1]])
         for k, f in ((k, c["intrinsics"][k]["camera_matrix"]) for k in ("camRect0", "camRect1"))}
    R10 = np.array(c["extrinsics"]["T_10"])[:3, :3]            # cam0 -> cam1
    R0, R1 = (np.array(c["extrinsics"][k]) for k in ("R_rect0", "R_rect1"))
    return K["camRect0"] @ R0 @ R10.T @ R1.T @ np.linalg.inv(K["camRect1"])


def warp_boxes(boxes: np.ndarray, H: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    x0, y0, x1, y1 = boxes.T
    pts = np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x0, y1], 1), np.stack([x1, y1], 1)], 1)
    w = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 4, 2)
    return np.concatenate([w.min(1), w.max(1)], 1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], 1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


class Detector:
    def __init__(self, name: str):
        import torch
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        self.name, self.torch = name, torch
        if name == "yolo":
            from ultralytics import YOLO
            self.m, self.cls = YOLO(str(MODELS / "yolo11n_openvino_model"), task="detect"), COCO_YOLO   # OpenVINO FP32
        else:
            os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))
            import torchvision.models.detection as d
            f = d.ssdlite320_mobilenet_v3_large if name == "ssdlite" else d.fasterrcnn_resnet50_fpn
            self.m, self.cls = f(weights="COCO_V1", box_score_thresh=0.05).eval(), COCO_TV
            if name == "ssdlite":                        # réseau en OpenVINO FP32, sélection des boîtes en clair
                self._ssd_openvino()

    def _ssd_openvino(self):
        """SSDLite : réseau (normalisation, tronc, têtes) exécuté par OpenVINO ; décodage et suppression des
        non-maxima comme torchvision (score > 0,05, 300 meilleures par classe, NMS 0,55), sur les 6 classes gardées
        seulement : la boucle Python de torchvision sur les 90 classes coûtait à elle seule ~40 ms."""
        import openvino as ov
        from torchvision.models.detection.image_list import ImageList
        torch, m = self.torch, self.m

        class Raw(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone, self.head = m.backbone, m.head

            def forward(self, x):
                o = self.head(list(self.backbone((x - 0.5) / 0.5).values()))
                return o["bbox_regression"], o["cls_logits"]

        x = torch.zeros(1, 3, 320, 320)
        with torch.inference_mode():
            self.anchors = m.anchor_generator(ImageList(x, [(320, 320)]), list(m.backbone(x).values()))[0]
        with torch.inference_mode():
            ovm = ov.convert_model(Raw().eval(), example_input=x)
        comp = ov.Core().compile_model(ovm, "CPU",
                                       {"PERFORMANCE_HINT": "LATENCY",
                                        "INFERENCE_NUM_THREADS": max(1, (os.cpu_count() or 2) // 2)})
        self.ov = comp.create_infer_request()

    def _ssd(self, x: np.ndarray):
        from torchvision.ops import batched_nms
        torch = self.torch
        r = self.ov.infer({0: x})
        reg, logit = torch.from_numpy(r[0][0]), r[1][0]
        e = np.exp(logit - logit.max(1, keepdims=True))
        sc = e / e.sum(1, keepdims=True)
        boxes = self.m.box_coder.decode_single(reg, self.anchors).clamp(0, 320)
        B, S, C = [], [], []
        for lab in self.cls:
            s = torch.from_numpy(sc[:, lab])
            i = torch.nonzero(s > 0.05)[:, 0]
            i = i[s[i].argsort(descending=True)[:300]]
            B.append(boxes[i]), S.append(s[i]), C.append(torch.full((len(i),), lab))
        b, s, c = torch.cat(B), torch.cat(S), torch.cat(C)
        k = batched_nms(b, s, c, 0.55)[:300]
        return b[k].numpy(), s[k].numpy(), c[k].numpy()

    def __call__(self, rgb: np.ndarray):
        """Boîtes (N, 4) en pixels de l'image couleur, scores, classes ; image RGB uint8."""
        if self.name == "yolo":
            r = self.m.predict(rgb[..., ::-1], imgsz=640, conf=0.05, device="cpu", verbose=False)[0].boxes
            b, s, c = r.xyxy.numpy(), r.conf.numpy(), r.cls.numpy().astype(int)
        else:
            h, w = rgb.shape[:2]                         # réduction en uint8 avant le réseau (même entrée, plus rapide)
            size = (320, 320) if self.name == "ssdlite" else (round(800 * w / h), 800)
            small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            if self.name == "ssdlite":
                b, s, c = self._ssd(np.ascontiguousarray(small.transpose(2, 0, 1)[None], np.float32) / 255)
            else:
                with self.torch.inference_mode():
                    r = self.m([self.torch.from_numpy(small).permute(2, 0, 1).float().div_(255)])[0]
                b, s, c = r["boxes"].numpy(), r["scores"].numpy(), r["labels"].numpy()
            b, c = b * np.array([w / size[0], h / size[1]] * 2), c.astype(int)
        keep = np.isin(c, list(self.cls))
        return b[keep], s[keep], c[keep]


class Motion:
    """Déplacement résiduel des boîtes après compensation du mouvement de la caméra (homographie du fond)."""

    def __init__(self, scale: float = 1 / 4):
        self.orb, self.bf, self.s = cv2.ORB_create(500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True), scale
        self.prev = None                                 # (points-clés, descripteurs, boîtes)

    def __call__(self, rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None, fx=self.s, fy=self.s)
        kp, des = self.orb.detectAndCompute(g, None)
        res = np.full(len(boxes), np.inf)
        if self.prev is not None and des is not None and self.prev[1] is not None and len(boxes):
            m = self.bf.match(self.prev[1], des)
            if len(m) >= 8:
                src = np.float32([self.prev[0][x.queryIdx].pt for x in m]) / self.s
                dst = np.float32([kp[x.trainIdx].pt for x in m]) / self.s
                H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
                if H is not None and len(self.prev[2]):
                    pw = warp_boxes(self.prev[2], H)
                    iou = iou_matrix(boxes, pw)
                    for i in range(len(boxes)):
                        j = int(iou[i].argmax())
                        if iou[i, j] >= 0.3:
                            d = (boxes[i, :2] + boxes[i, 2:]) / 2 - (pw[j, :2] + pw[j, 2:]) / 2
                            res[i] = np.hypot(*d) / max(boxes[i, 3] - boxes[i, 1], 1)
        self.prev = (kp, des, boxes)
        return res


def gt_boxes(png) -> np.ndarray:
    gt = mos_gt(png)[:ROWS].astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(gt)
    return np.array([[x, y, x + w, y + h] for x, y, w, h, a in st[1:] if a >= MIN_GT_PX], float).reshape(-1, 4)


def to_event_boxes(b: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Boîtes couleur -> événementielles, coupées aux lignes annotées ; écartées si moins de la moitié y reste."""
    w = warp_boxes(b, H)
    if len(w) == 0:
        return w, np.zeros(0, bool)
    c = w.copy()
    c[:, [0, 2]], c[:, [1, 3]] = np.clip(c[:, [0, 2]], 0, 640), np.clip(c[:, [1, 3]], 0, ROWS)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), 1)
    return c, area(c) >= 0.5 * np.maximum(area(w), 1e-9)


def run(seq: str, lo: float, hi: float, det_name: str) -> dict:
    ts = np.loadtxt(DATA / seq / "images" / "timestamps.txt", dtype=np.int64)
    allm = sorted((MASKS / seq).glob("*.png"))
    masks = [f for f in allm[int(lo * len(allm)):int(hi * len(allm))] if int(f.stem) + 1 < len(ts)]
    steps = []
    if det_name == "events":
        steps = run_events(seq, masks)
    else:
        H, det, mot = rect1_to_rect0(seq), Detector(det_name), Motion()
        read = lambda k: cv2.imread(str(RGB / seq / f"{k:06d}.png"))[..., ::-1].copy()
        k0 = int(masks[0].stem) + 1
        prev = read(k0 - 1)                              # échauffement et image précédente, non comptés
        mot(prev, det(prev)[0])
        for f in masks:
            k = int(f.stem) + 1                          # masque i <-> image i + 1 (convention DSEC-MOS)
            img = read(k)
            tic = time.perf_counter()
            b, s, c = det(img)
            ms = 1000 * (time.perf_counter() - tic)
            tic = time.perf_counter()
            res = mot(img, b)
            ms_filtre = 1000 * (time.perf_counter() - tic)
            eb, ok = to_event_boxes(b, H)
            steps.append(dict(ms=ms, ms_filtre=ms_filtre, boxes=eb[ok].round(1).tolist(),
                              scores=s[ok].round(3).tolist(),
                              mouvement=[None if not np.isfinite(r) else round(float(r), 4) for r in res[ok]],
                              gt=gt_boxes(f).tolist()))
            print(f"\r{seq} : {len(steps)}/{len(masks)}", end="", flush=True)
        print()
    return dict(sequence=seq, etapes=steps)


def run_events(seq: str, masks: list) -> list:
    """Chaîne événementielle (INT8, configuration de evaluate.py), objets réduits à leurs boîtes."""
    from common import open_seq, since
    from evstereo.io_dsec import rectify
    from evstereo.learned import LearnedConfig, LearnedStereoPipeline
    sq, cfg = open_seq(seq), LearnedConfig()
    model = str(MODELS / "unet_mos_EP_12seq.pt")
    pipe = LearnedStereoPipeline(model, sq.cam, sq.B, cfg, engine="openvino", ov_model=model.replace(".pt", "_int8.xml"))
    t1 = int(sq.ts[int(masks[0].stem) + 1])
    pipe.step(*sq.step_inputs(t1, cfg)[:3], t1)
    steps = []
    for f in masks:
        t1 = int(sq.ts[int(f.stem) + 1])
        raw50, rawr = sq.slicers["left"].get(t1 - 50000, t1), sq.slicers["right"].get(t1 - cfg.stereo_us, t1)
        tic = time.perf_counter()
        ev50, evr = rectify(raw50, sq.maps["left"]), rectify(rawr, sq.maps["right"])
        rect = 1000 * (time.perf_counter() - tic)
        r = pipe.step(ev50, since(ev50, t1 - 10000), (since(ev50, t1 - cfg.stereo_us), evr), t1,
                      sq.events("left", t1 - 150000, t1 - 100000))
        boxes = []
        for o in r.objects:
            ys, xs = np.nonzero(o.mask[:ROWS])
            if len(xs):
                boxes.append([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])
        steps.append(dict(ms=rect + sum(r.times_ms.values()), boxes=boxes, scores=[1.0] * len(boxes),
                          mouvement=[None] * len(boxes), gt=gt_boxes(f).tolist()))
        print(f"\r{seq} : {len(steps)}/{len(masks)}", end="", flush=True)
    print()
    return steps


def step_counts(st: dict, score: float, motion, iou_thr: float) -> np.ndarray:
    """[corrects, détectés, corrects, vrais] d'une étape (appariement un-à-un par IoU de boîtes)."""
    keep = [i for i, (s, m) in enumerate(zip(st["scores"], st["mouvement"]))
            if s >= score and (motion is None or m is None or m >= motion)]
    b, g = np.array([st["boxes"][i] for i in keep]).reshape(-1, 4), np.array(st["gt"]).reshape(-1, 4)
    iou = iou_matrix(b, g)
    tp, used_b, used_g = 0, set(), set()
    for i, j in sorted(np.argwhere(iou >= iou_thr).tolist(), key=lambda ij: -iou[ij[0], ij[1]]):
        if i not in used_b and j not in used_g:
            used_b.add(i), used_g.add(j)
            tp += 1
    return np.array([tp, len(b), tp, len(g)])


def scores(data: dict, score: float, motion, iou_thr: float = 0.5) -> dict:
    per = [np.array([step_counts(st, score, motion, iou_thr) for st in s["etapes"]]) for s in data["sequences"]]
    def sc(a):
        t = a.sum(0)
        p, r = t[0] / max(t[1], 1), t[2] / max(t[3], 1)
        return dict(precision=p, rappel=r, f1=2 * p * r / max(p + r, 1e-9))
    out = {s["sequence"]: sc(a) for s, a in zip(data["sequences"], per)}
    out["total"] = dict(sc(np.concatenate(per)), ic95=block_bootstrap(per, block=20))
    return out


def timing(data: dict) -> dict:
    """Calcul par image et réaction d'une caméra à 20 images/s (voir l'en-tête). Le filtre de mouvement n'est compté
    que si les seuils retenus l'utilisent (les fichiers du 11/12/2026 l'ont toujours compté dans ``ms``)."""
    out = {}
    filtre = data.get("seuils", {}).get("mouvement") is not None
    for s in data["sequences"] + [dict(sequence="total", etapes=[e for s in data["sequences"] for e in s["etapes"]])]:
        c = np.array([e["ms"] + (e.get("ms_filtre", 0.0) if filtre else 0.0) for e in s["etapes"]])
        if data["detecteur"] == "events":            # mode continu, comme evaluate.py
            from evstereo.evaluation import continuous_reaction
            out[s["sequence"]] = dict(calcul=float(c.mean()), **continuous_reaction(c))
        else:
            out[s["sequence"]] = dict(calcul=float(c.mean()), calcul_p95=float(np.percentile(c, 95)),
                                      **frame_reaction(c))
    return out


def frame_reaction(c, period: float = PERIOD_MS, n: int = 200000, seed: int = 0) -> dict:
    """Réaction d'une caméra à images (période ``period``) suivie d'un détecteur en continu : dès qu'il est libre,
    le détecteur prend la dernière image prise (ou attend la suivante) ; ses temps de calcul sont ``c``, dans
    l'ordre mesuré. Un mouvement apparu à l'instant u est vu par la première image traitée prise après u ; la
    réaction est la fin de son calcul moins u (u uniforme). Renvoie moyenne, p95, part des images traitées."""
    caps, done, t, last = [], [], 0.0, -1
    for ck in np.tile(c, 3):
        j = max(int(t // period), last + 1)          # dernière image prise, ou la suivante si déjà traitée
        start = max(t, j * period)
        caps.append(j * period), done.append(start + ck)
        t, last = start + ck, j
    caps, done = np.array(caps), np.array(done)
    u = np.random.default_rng(seed).uniform(0, caps[-1], n)
    r = done[np.searchsorted(caps, u)] - u
    return dict(reaction_moyenne=float(r.mean()), reaction_pire=float(np.percentile(r, 95)),
                images_traitees=float(len(caps) / (last + 1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", choices=["yolo", "ssdlite", "frcnn", "events"])
    ap.add_argument("--split", choices=list(SPLITS))
    ap.add_argument("--out")
    ap.add_argument("--choose", help="sortie de validation : choisit les seuils (F1, IoU 0,5) et les y écrit")
    ap.add_argument("--apply", help="sortie de test : applique les seuils de --seuils")
    ap.add_argument("--seuils")
    ap.add_argument("--cadence", help="sortie d'un détecteur : réaction de 20 à 1000 images/s, écrite dans --out")
    a = ap.parse_args()
    if a.det:
        data = dict(detecteur=a.det, split=a.split, sequences=[run(*s, a.det) for s in SPLITS[a.split]])
        data["temps"] = timing(data)
        save_json(a.out, data)
        print("écrit :", a.out, {k: round(v["reaction_moyenne"], 1) for k, v in data["temps"].items()})
    elif a.cadence:
        c = [e["ms"] for s in json.load(open(a.cadence, encoding="utf-8"))["sequences"] for e in s["etapes"]]
        save_json(a.out, {str(f): frame_reaction(c, 1000 / f) for f in (20, 30, 60, 120, 240, 1000)})
    elif a.choose:
        data = json.load(open(a.choose, encoding="utf-8"))
        grid = [(s, m) for s in (SCORES if data["detecteur"] != "events" else [1.0])
                for m in (MOTION if data["detecteur"] != "events" else [None])]
        best = max(grid, key=lambda sm: scores(data, *sm)["total"]["f1"])
        data["seuils"] = dict(score=float(best[0]), mouvement=best[1])
        data["temps"] = timing(data)
        data["sans_filtre"] = dict(score=float(max(SCORES if data["detecteur"] != "events" else [1.0],
                                                   key=lambda s: scores(data, s, None)["total"]["f1"])))
        data["resultats"] = {"iou_0.5": scores(data, *best), "iou_0.3": scores(data, *best, 0.3),
                             "sans_filtre_iou_0.5": scores(data, data["sans_filtre"]["score"], None)}
        save_json(a.choose, data)
        print(data["seuils"], {k: round(v, 3) for k, v in data["resultats"]["iou_0.5"]["total"].items() if k != "ic95"})
    elif a.apply:
        data, ref = json.load(open(a.apply, encoding="utf-8")), json.load(open(a.seuils, encoding="utf-8"))
        s, m = ref["seuils"]["score"], ref["seuils"]["mouvement"]
        data["seuils"], data["sans_filtre"] = ref["seuils"], ref["sans_filtre"]
        data["temps"] = timing(data)
        data["resultats"] = {"iou_0.5": scores(data, s, m), "iou_0.3": scores(data, s, m, 0.3),
                             "sans_filtre_iou_0.5": scores(data, ref["sans_filtre"]["score"], None)}
        save_json(a.apply, data)
        for k, v in data["resultats"].items():
            print(k, {q: {x: round(y, 3) for x, y in r.items() if x != "ic95"} for q, r in v.items()})


if __name__ == "__main__":
    main()
