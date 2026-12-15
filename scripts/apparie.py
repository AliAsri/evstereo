"""Écart apparié (chaîne − variante) de précision, rappel et F1 sur la validation, bootstrap par blocs d'une seconde
(20 étapes) : les mêmes blocs sont tirés pour les deux variantes, évaluées sur les mêmes instants.

    python scripts/apparie.py --out runs/ecarts_apparies.json
"""
from common import OUTPUTS, save_json  # en premier

import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a_ = ap.parse_args()
SEQS = ["zurich_city_04_e", "zurich_city_09_b"]
load = lambda f: [np.asarray(json.loads((OUTPUTS / f).read_text("utf-8"))[s]["comptes_par_etape"], float)[:, :4] for s in SEQS]
ref = load("validation_int8_bandes.json")


def scores(c):
    p, r = c[..., 0] / c[..., 1], c[..., 2] / c[..., 3]
    return np.stack([p, r, 2 * p * r / (p + r)], -1)


out = {}
for nom in ["sans_hauteur", "sans_3d"]:
    var = load(f"ablation/val_{nom}.json")
    rng = np.random.default_rng(0)
    ta, tb = np.zeros((2000, 4)), np.zeros((2000, 4))
    for a, b in zip(ref, var):
        assert len(a) == len(b)
        m, blk = len(a), 20
        k = -(-m // blk)
        lens = np.full(k, blk); lens[-1] = m - (k - 1) * blk
        ca, cb = (np.vstack([np.zeros(4), np.cumsum(x, 0)]) for x in (a, b))
        st = rng.integers(0, m - blk + 1, (2000, k))
        ta += (ca[st + lens] - ca[st]).sum(1); tb += (cb[st + lens] - cb[st]).sum(1)
    d = 100 * (scores(ta) - scores(tb))
    obs = 100 * (scores(sum(x.sum(0) for x in ref)) - scores(sum(x.sum(0) for x in var)))
    out[nom] = {k: dict(ecart=round(float(obs[i]), 2), ic95=[round(float(v), 2) for v in np.percentile(d[:, i], [2.5, 97.5])])
                for i, k in enumerate(["precision", "rappel", "f1"])}
    print(nom, out[nom])
save_json(a_.out, out)
