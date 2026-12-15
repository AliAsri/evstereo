import numpy as np

from evstereo.detection import group_masks
from evstereo.evaluation import (block_bootstrap, continuous_reaction, delay_summary, first_detection_delays,
                                 hull_mask, match_objects, mos_targets, object_scores, region_contour, timing_stats,
                                 track_step)


def _step(gt: np.ndarray) -> dict:
    """Étape DSEC-MOS synthétique : tous les pixels annotés actifs."""
    act = np.zeros((480, 640), bool)
    act[:440] = True
    return mos_targets(dict(gt=gt, act=act))


def _match(mov, z):
    return match_objects(group_masks(mov, 20), z)


def test_one_detection_merging_two_true_objects():
    gt = np.zeros((480, 640), bool)
    gt[100:120, 100:120] = True                        # objet vrai A (400 px)
    gt[100:120, 124:144] = True                        # objet vrai B, séparé de A par 4 colonnes
    mov = np.zeros((480, 640), bool)
    mov[100:120, 100:144] = True                       # une seule détection couvre A, B et l'espace entre eux
    c = _match(mov, _step(gt))
    # plusieurs-à-un : la détection est correcte et retrouve A et B ; un-à-un : une seule paire
    assert c.tolist() == [1, 1, 2, 2, 1, 800, 880]
    s = object_scores(c, 1)
    assert s["rappel"] == 1.0 and s["rappel_1a1"] == 0.5 and s["iou_pixels"] == 800 / 880


def test_two_detections_on_one_true_object_and_a_false_one():
    gt = np.zeros((480, 640), bool)
    gt[200:240, 200:260] = True
    mov = np.zeros((480, 640), bool)
    mov[205:235, 200:220] = True                       # deux détections dans le même objet vrai
    mov[205:235, 240:260] = True                       # (20 colonnes d'écart : non fusionnées par la dilatation)
    mov[300:320, 400:420] = True                       # fausse détection loin de tout objet vrai
    c = _match(mov, _step(gt))
    assert c.tolist() == [2, 3, 1, 1, 1, 1200, 2400 + 400]
    s = object_scores(c, 2)
    assert np.isclose(s["precision"], 2 / 3) and np.isclose(s["precision_1a1"], 1 / 3)
    assert s["objets_par_etape"] == 1.5 and s["vrais_par_etape"] == 0.5


def test_min_overlap_and_no_detection():
    gt = np.zeros((480, 640), bool)
    gt[100:110, 100:110] = True                        # 100 px ; dilaté 11×11 : lignes et colonnes 95 à 114
    for rows, n_pairs in ((slice(96, 115), 0), (slice(95, 115), 1)):   # 19 puis 20 px dans l'objet dilaté
        mov = np.zeros((480, 640), bool)
        mov[rows, 114:124] = True
        c = _match(mov, _step(gt))
        assert c[4] == n_pairs and c[:4].tolist() == [0, 1, 0, 1] and c[5] == 0
    assert _match(np.zeros_like(mov), _step(gt)).tolist() == [0, 0, 0, 1, 0, 0, 100]


def test_object_scores_with_4_or_7_counts():
    s4 = object_scores(np.array([1, 2, 3, 4]), 2)
    assert (s4["precision"], s4["rappel"]) == (0.5, 0.75) and np.isclose(s4["f1"], 0.6)
    assert "f1_1a1" not in s4
    s7 = object_scores(np.array([1, 2, 3, 4, 1, 30, 60]), 2)
    assert {k: s7[k] for k in s4} == s4
    assert (s7["precision_1a1"], s7["rappel_1a1"], s7["iou_pixels"]) == (0.5, 0.25, 0.5)
    assert np.isclose(s7["f1_1a1"], 1 / 3)
    assert object_scores(np.zeros(7), 1)["f1_1a1"] == 0                   # aucun objet : pas de division par zéro


def test_block_bootstrap():
    rng = np.random.default_rng(0)
    seqs = []
    for m in (60, 45):                                 # deux séquences de longueurs différentes
        det = rng.integers(0, 4, m)
        corr = rng.binomial(det, 0.7)
        true = rng.integers(1, 4, m)
        found = np.minimum(rng.binomial(true, 0.6), true)
        seqs.append(np.column_stack([corr, det, found, true, np.minimum(corr, found), rng.integers(0, 50, m),
                                     rng.integers(50, 100, m)]))
    point = object_scores(sum(a.sum(0) for a in seqs), 105)
    ci = block_bootstrap(seqs)
    assert set(ci) == {"precision", "rappel", "f1", "precision_1a1", "rappel_1a1", "f1_1a1", "iou_pixels"}
    for k, (lo, hi) in ci.items():
        assert lo < point[k] < hi, k
    assert block_bootstrap(seqs) == ci                                   # même graine : mêmes bornes
    assert block_bootstrap(seqs, seed=1) != ci
    four = block_bootstrap([a[:, :4] for a in seqs], n=200)
    assert set(four) == {"precision", "rappel", "f1"}
    same = block_bootstrap([np.tile([1, 2, 1, 2], (30, 1))], block=7, n=50)  # étapes identiques : intervalle nul
    assert same["precision"] == [0.5, 0.5] and same["rappel"] == [0.5, 0.5]


def test_timing_stats():
    s = timing_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert (s["moyenne"], s["mediane"], s["max"]) == (40.0, 30.0, 100.0)
    assert np.isclose(s["p95"], 88.0)


def test_continuous_reaction():
    r = continuous_reaction([40.0] * 50)                  # calcul constant : c/2 d'attente + c de calcul
    assert np.isclose(r["reaction_moyenne"], 60.0) and np.isclose(r["reaction_pire"], 80.0)
    assert np.isclose(r["reaction_p95"], 78.0, atol=0.01)             # uniforme entre 40 et 80 ms
    r = continuous_reaction([20.0, 60.0, 20.0, 60.0, 20.0])
    a = np.array([20.0, 60.0, 20.0, 60.0]); b = np.array([60.0, 20.0, 60.0, 20.0])
    assert np.isclose(r["reaction_moyenne"], (a * (a / 2 + b)).sum() / a.sum())


def test_track_step_and_first_detection_delay():
    """Un objet présent dès le départ (non compté), un objet qui apparaît à l'étape 1, se déplace de 10 px par étape
    et n'est détecté qu'à l'étape 3 : délai de 2 étapes."""
    act = np.ones((480, 640), bool)
    state, moves = {}, []
    for n in range(5):
        gt = np.zeros((480, 640), bool)
        gt[50:70, 50:70] = True                                   # objet fixe, présent dès l'étape 0
        det = np.zeros_like(gt)
        if n >= 1:
            gt[200:220, 100 + 10 * n:120 + 10 * n] = True         # objet nouveau, 10 px par étape
            if n >= 3:
                det[200:220, 100 + 10 * n:120 + 10 * n] = True
        moves.append(track_step(gt, act, det, state, n))
    assert first_detection_delays(state["pistes"]) == [2]
    assert moves[2] == [(0.0, False), (10.0, False)] and moves[1][1] == (None, False)
    s = delay_summary([0, 2, None, 1])
    assert s["objets"] == 4 and s["jamais"] == 1 and s["part_des_0"] == 0.25 and s["part_des_2"] == 0.75
    assert s["mediane_ms"] == 50.0


def test_region_contour_and_hull():
    gt = np.zeros((440, 640), bool)
    gt[100:200, 100:200] = True
    assert region_contour(gt, gt, 6) == (1.0, 1.0)
    assert region_contour(np.zeros_like(gt), np.zeros_like(gt), 6) == (1.0, 1.0)
    j, f = region_contour(np.zeros_like(gt), gt, 6)
    assert j == 0.0 and f == 0.0
    sparse = np.zeros_like(gt)
    sparse[100, 100] = sparse[100, 199] = sparse[199, 100] = sparse[199, 199] = True
    hull = hull_mask([sparse], gt.shape)
    j, f = region_contour(hull, gt, 6)
    assert j == 1.0 and f == 1.0
    shifted = np.roll(gt, 3, axis=1)                              # contour à 3 px : F = 1, J < 1
    j, f = region_contour(shifted, gt, 6)
    assert 0.9 < j < 1.0 and f == 1.0
