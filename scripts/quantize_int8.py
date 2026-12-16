"""Quantification INT8 (NNCF, post-apprentissage) du réseau de la chaîne, pour OpenVINO.

Étalonnage sur les entrées réelles du réseau prises dans les séquences d'apprentissage seulement (25 instants
annotés par séquence, répartis régulièrement), jamais sur la validation ni sur le test. Écrit le modèle
``<modèle>_int8.xml`` (format OpenVINO) à côté du modèle PyTorch ; ``evaluate.py`` l'utilise par défaut (``--fp32`` :
réseau non quantifié). Refuse d'écraser un modèle INT8 existant, sauf avec ``--force``.

    python scripts/quantize_int8.py --model <modèles>/unet_mos_essai.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import MASKS, MODEL, open_seq  # en premier : variables OpenMP

import nncf
import numpy as np
import openvino as ov
import torch

from evstereo.learned import LearnedConfig, LearnedStereoPipeline

TRAIN = [("zurich_city_04_b", 0, 1), ("zurich_city_04_c", 0, 1), ("zurich_city_04_d", 0, 1),
         ("zurich_city_04_f", 0, 1), ("zurich_city_00_a", 0, 1), ("zurich_city_00_b", 0, 1),
         ("zurich_city_01_c", 0, 1), ("zurich_city_01_d", 0, 1), ("zurich_city_01_e", 0, 1),
         ("zurich_city_14_b", 0, 1), ("zurich_city_14_c", 0, 1), ("zurich_city_09_b", 0, 0.7)]   # mêmes séquences que train_mos_unet.TRAIN


def calibration_inputs(model: str, per_seq: int) -> list:
    samples = []
    for seq, lo, hi in TRAIN:
        sq, cfg = open_seq(seq, calib=False), LearnedConfig()
        pipe = LearnedStereoPipeline(model, None, 1.0, cfg)
        allm = sorted((MASKS / seq).glob("*.png"))
        masks = [f for f in allm[int(lo * len(allm)):int(hi * len(allm))] if int(f.stem) + 1 < len(sq.ts)]
        for f in [masks[i] for i in np.linspace(0, len(masks) - 1, per_seq).astype(int)]:
            ev50, _, _, t1, old, right = sq.step_inputs(int(sq.ts[int(f.stem) + 1]), cfg)[0]
            pipe._past = []                              # grille passée recalculée à partir de ``old``
            pipe.probability(ev50, t1, old, right)
            samples.append(pipe._x.copy())
        sq.close()
        print(seq, len(samples), flush=True)
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--per-seq", type=int, default=25)
    ap.add_argument("--force", action="store_true", help="écrase le modèle INT8 s'il existe")
    a = ap.parse_args()
    out = Path(a.model).with_name(Path(a.model).stem + "_int8.xml")
    if out.exists() and not a.force:
        raise SystemExit(f"{out} existe déjà : --force pour l'écraser")
    samples = calibration_inputs(a.model, a.per_seq)
    net = LearnedStereoPipeline(a.model, None, 1.0).net.to(memory_format=torch.contiguous_format)
    ovm = ov.convert_model(net, example_input=torch.from_numpy(samples[0]))
    q = nncf.quantize(ovm, nncf.Dataset(samples), subset_size=len(samples))
    ov.save_model(q, out)
    print("écrit :", out)


if __name__ == "__main__":
    main()
