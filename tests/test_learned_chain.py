"""Chaîne (U-Net → masque → StereoBM sur les bandes des objets → objets 3D) : instantané et propriétés.

L'instantané ``data/learned_chain.npz`` a été produit UNE FOIS avec le code d'avant le nettoyage du 10/12/2026 (même
fonction ``chain_outputs``, mêmes graines, un seul fil PyTorch) : la chaîne doit le reproduire au bit près. Il dépend
des versions de PyTorch, OpenCV et numba et du processeur ; s'ils changent, le régénérer avec le code de référence.
"""

from pathlib import Path

import numpy as np
import torch

from evstereo.io_dsec import Camera, Events
from evstereo.learned import ROWS, LearnedConfig, LearnedStereoPipeline, UNet, voxel

DATA = Path(__file__).resolve().parent / "data" / "learned_chain.npz"
CAM, B = Camera(560.0, 560.0, 320.0, 240.0), 0.6
T0 = 1_000_000                       # instant de la première étape (µs) ; étapes espacées de 100 ms
CFG = dict(threshold=0.8, min_px=20, min_disp=5, min_peak=0.99,    # réseau non entraîné : seuils plus hauts
           d_max=80)                                               # plage de l'instantané


def make_model(path: Path) -> Path:
    """Petit U-Net (10 canaux : grille courante + précédente, largeur 8) à poids aléatoires fixés par graine. Non
    entraîné, il ne s'écarte de 0,5 que de quelques millièmes : tête amplifiée (et de signe choisi) pour que l'objet
    dense dépasse le seuil et que le fond n'y laisse que quelques taches peu sûres."""
    torch.manual_seed(0)
    net = UNet(10, 8)
    with torch.no_grad():
        net.head.weight.mul_(-2000.0)
        net.head.bias.zero_()
    torch.save(net.state_dict(), path)
    return path


def scene(k: int, seed: int = 0) -> tuple[Events, Events, Events, int]:
    """Étape k : événements gauches sur 50 ms (détecteur), gauches et droits sur 10 ms (stéréo), instant t1.
    Fond texturé épars (disparité 8 px), objet dense (24 px) qui avance de 30 px par étape, petit objet (40 px) ;
    un événement droit sur cinq manque, les autres sont les événements gauches décalés de la disparité à ±0,8 px
    près ; bruit non apparié à droite."""
    rng = np.random.default_rng(seed + k)
    t1 = T0 + 100_000 * k
    #        x0           x1           y0   y1   nombre disparité
    parts = ((0, 639, 0, 479, 6000, 8.0), (200 + 30 * k, 300 + 30 * k, 150, 260, 9000, 24.0),
             (450, 490, 300, 340, 2500, 40.0))
    x = np.concatenate([rng.uniform(a, b, n) for a, b, _, _, n, _ in parts]).astype(np.float32)
    y = np.concatenate([rng.uniform(a, b, n) for _, _, a, b, n, _ in parts]).astype(np.float32)
    d = np.concatenate([np.full(n, v) for *_, n, v in parts]).astype(np.float32)
    t = rng.integers(t1 - 50_000, t1, x.size)
    p = rng.integers(0, 2, x.size).astype(np.uint8)
    o = np.argsort(t, kind="stable")
    ev50 = Events(x[o], y[o], t[o], p[o])
    s = t >= t1 - 10_000
    n_noise = 5000
    xr = x[s] - d[s] + rng.uniform(-0.8, 0.8, s.sum()).astype(np.float32)
    ok = (xr >= 0) & (rng.random(s.sum()) >= 0.2)
    xr = np.concatenate([xr[ok], rng.uniform(0, 639, n_noise).astype(np.float32)])
    yr = np.concatenate([y[s][ok], rng.uniform(0, 479, n_noise).astype(np.float32)])
    tr = np.concatenate([t[s][ok], rng.integers(t1 - 10_000, t1, n_noise)])
    pr = np.concatenate([p[s][ok], rng.integers(0, 2, n_noise).astype(np.uint8)])
    o_l, o_r = np.argsort(t[s], kind="stable"), np.argsort(tr, kind="stable")
    evl = Events(x[s][o_l], y[s][o_l], t[s][o_l], p[s][o_l])
    evr = Events(xr[o_r], yr[o_r], tr[o_r], pr[o_r])
    return ev50, evl, evr, t1


def run_chain(model_path: Path, n_steps: int = 3) -> list:
    """Résultats de ``LearnedStereoPipeline(engine="torch").step`` sur ``n_steps`` étapes, avec un seul fil PyTorch
    (le nombre de fils change les probabilités au dernier bit près)."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        pipe = LearnedStereoPipeline(model_path, CAM, B, LearnedConfig(**CFG), engine="torch")
        out = []
        for k in range(n_steps):
            ev50, evl, evr, t1 = scene(k)
            out.append(pipe.step(ev50, evl, (evl, evr), t1))
        return out
    finally:
        torch.set_num_threads(n_threads)


def chain_outputs(results: list) -> dict:
    """Sorties comparées à l'instantané (``cnt`` : pixels actifs et pixels du masque)."""
    out = {}
    for k, r in enumerate(results):
        out[f"moving_{k}"] = r.moving
        out[f"disp_{k}"] = r.disp
        out[f"obj_{k}"] = np.array([[*o.box, o.disp, *o.xyz] for o in r.objects], np.float64).reshape(-1, 8)
        out[f"cnt_{k}"] = np.array([r.n_active, r.n_query])
    return out


def test_chain_matches_snapshot(tmp_path):
    ref = np.load(DATA)
    out = chain_outputs(run_chain(make_model(tmp_path / "net.pt")))
    assert sorted(out) == sorted(ref.files)
    assert all(out[f"obj_{k}"].size for k in range(3))                  # l'instantané contient des objets
    for key in out:
        assert np.array_equal(out[key], ref[key]), key


def test_counts_query_and_matched(tmp_path):
    """``n_query`` : pixels du masque ; ``n_matched`` : disparités valides."""
    for r in run_chain(make_model(tmp_path / "net.pt")):
        assert r.n_matched == int((r.disp > 0).sum()) <= r.n_query <= r.n_active
        assert r.prob.shape == r.moving.shape and r.prob.dtype == np.float32
        assert set(r.times_ms) == {"detecteur", "stereo", "objets"}
        assert not r.disp[~r.moving].any()


def test_history_jump_duplicates_current_grid(tmp_path):
    """Sans ``ev50_old``, écart à l'étape précédente hors de 100 ms ± 10 ms : la grille courante la remplace."""
    path = make_model(tmp_path / "net.pt")
    ev_a, ev_b = scene(0)[0], scene(1)[0]
    alone = LearnedStereoPipeline(path, CAM, B).probability(ev_b, T0 + 100_000)
    for gap, uses_history in ((100_000, True), (109_000, True), (111_000, False), (250_000, False)):
        pipe = LearnedStereoPipeline(path, CAM, B)
        pipe.probability(ev_a, T0 + 100_000 - gap)
        p = pipe.probability(ev_b, T0 + 100_000)
        assert np.array_equal(p, alone) != uses_history, gap


def test_continuous_mode_reuses_or_recomputes_the_100ms_grid(tmp_path):
    """Mode continu : grille d'une étape passée si elle a 100 ms ± 25 ms, sinon recalculée à partir de ``ev50_old``
    (fenêtre finissant 100 ms plus tôt) : même probabilité qu'avec la grille gardée."""
    path = make_model(tmp_path / "net.pt")
    ev_a, ev_b = scene(0)[0], scene(1)[0]
    ref = LearnedStereoPipeline(path, CAM, B)
    ref.probability(ev_a, T0)
    p_kept = ref.probability(ev_b, T0 + 100_000)
    pipe = LearnedStereoPipeline(path, CAM, B)
    pipe.probability(ev_b, T0 + 37_000)                  # étape à un instant quelconque, sans effet
    assert np.array_equal(pipe.probability(ev_b, T0 + 100_000, ev50_old=ev_a), p_kept)
    pipe = LearnedStereoPipeline(path, CAM, B)
    pipe.probability(ev_a, T0 + 20_000)                  # étape d'il y a 80 ms : sa grille est reprise
    fresh = LearnedStereoPipeline(path, CAM, B).probability(ev_b, T0 + 100_000, ev50_old=ev_b)
    assert not np.array_equal(pipe.probability(ev_b, T0 + 100_000, ev50_old=ev_b), fresh)


def test_past_grid_closest_to_100ms(tmp_path):
    """Deux grilles passées admissibles (il y a 100 et 80 ms) : la plus proche de 100 ms est prise, pas la plus récente."""
    path = make_model(tmp_path / "net.pt")
    ev_a, ev_b = scene(0)[0], scene(1)[0]
    ref = LearnedStereoPipeline(path, CAM, B)
    ref.probability(ev_a, T0)
    p = ref.probability(ev_b, T0 + 100_000, ev50_old=ev_a)
    pipe = LearnedStereoPipeline(path, CAM, B)
    pipe.probability(ev_a, T0)
    pipe.probability(ev_b, T0 + 20_000)
    assert np.array_equal(pipe.probability(ev_b, T0 + 100_000, ev50_old=ev_a), p)


def shifted_pair(disp: float) -> tuple[Events, Events]:
    """Texture aléatoire vue par les deux caméras, à une seule disparité."""
    rng = np.random.default_rng(2)
    n = 60_000
    x, y = rng.uniform(0, 639, n).astype(np.float32), rng.uniform(0, 479, n).astype(np.float32)
    t, p = np.sort(rng.integers(T0 - 30000, T0, n)).astype(np.int64), np.ones(n, np.uint8)
    ok = x >= disp
    return Events(x, y, t, p), Events(x[ok] - np.float32(disp), y[ok], t[ok], p[ok])


def test_stereo_at_left_border_and_close_range():
    """Objet entièrement dans les premières colonnes, puis objet très proche (140 px, environ 2,5 m) : disparité
    retrouvée. Aucune disparité ne dépasse l'abscisse du pixel (le point serait hors de l'image droite)."""
    from evstereo.stereo import match_bm_strips
    for disp, x0, x1 in ((12.0, 25, 70), (140.0, 300, 400)):
        moving = np.zeros((480, 640), bool)
        moving[160:250, x0:x1] = True
        d = match_bm_strips(*shifted_pair(disp), T0, moving)
        assert (np.abs(d[moving] - disp) <= 1).mean() > 0.9
        assert (d <= np.arange(640)).all()


def test_moving_query_with_min_peak(tmp_path):
    """Avec ``min_peak > 0`` : requêtes ⊂ masque, et le masque est exactement l'ensemble des pixels requêtés."""
    pipe = LearnedStereoPipeline(make_model(tmp_path / "net.pt"), CAM, B, LearnedConfig(**CFG))
    ev50, evl, _, t1 = scene(0)
    prob = pipe.probability(ev50, t1)
    xi, yi, query, moving = pipe.moving_query(prob, evl)
    raw = prob[yi, xi] > CFG["threshold"]
    assert query.any() and (query <= raw).all() and (query < raw).any()   # des groupes peu sûrs sont retirés
    assert moving[yi[query], xi[query]].all()
    m = np.zeros_like(moving)
    m[yi[query], xi[query]] = True
    assert np.array_equal(m, moving) and not moving[ROWS:].any()


def test_network_reads_only_lower_rows(tmp_path):
    """Probabilité nulle au-dessus de la ligne 2·row0 (réseau limité aux lignes basses)."""
    pipe = LearnedStereoPipeline(make_model(tmp_path / "net.pt"), CAM, B)
    p = pipe.probability(scene(0)[0], T0)
    assert not p[:2 * pipe.cfg.row0].any() and p[2 * pipe.cfg.row0:ROWS].any()


def test_default_config():
    c = LearnedConfig()
    assert (c.threshold, c.min_px, c.min_peak, c.min_disp) == (0.3, 20, 0.99, 5)
    assert (c.max_height_m, c.min_obj_disp) == (4.0, 4.0)
    assert (c.row0, c.stereo_us, c.bm_block) == (60, 30000, 19)
    assert (c.d_max, c.dilate_px) == (160, 7)


def test_bm_strips_finds_object_disparity():
    """StereoBM sur les bandes des objets : disparité de l'objet retrouvée, rien hors du masque."""
    from evstereo.stereo import match_bm_strips
    _, evl, evr, t1 = scene(0)
    moving = np.zeros((480, 640), bool)
    moving[160:250, 210:290] = True                                     # objet à 24 px de disparité
    d = match_bm_strips(evl, evr, t1, moving, tau_us=10000)
    v = d[moving & (d > 0)]
    assert v.size > 0.3 * moving.sum() and abs(np.median(v) - 24) <= 1
    assert not d[~moving].any()


def test_bm_strips_at_image_corners():
    """Objets plus petits que le bloc, collés aux bords de l'image : pas d'erreur d'OpenCV."""
    from evstereo.stereo import match_bm_strips
    _, evl, evr, t1 = scene(0)
    moving = np.zeros((480, 640), bool)
    moving[0:3, 0:3] = moving[477:480, 637:640] = moving[0:2, 600:640] = True
    d = match_bm_strips(evl, evr, t1, moving)
    assert d.shape == moving.shape and not d[~moving].any()


def test_bm_strips_near_left_border_stay_in_range():
    """Objet près du bord gauche, sur une bande étroite : disparités dans [0, d_max[, les
    mêmes d'un appel à l'autre (StereoBM rendait alors des valeurs arbitraires)."""
    from evstereo.stereo import match_bm_strips
    rng = np.random.default_rng(1)
    n = 40_000
    ev = Events(rng.uniform(0, 639, n).astype(np.float32), rng.uniform(0, 479, n).astype(np.float32),
                np.sort(rng.integers(T0 - 30000, T0, n)).astype(np.int64), np.ones(n, np.uint8))
    moving = np.zeros((480, 640), bool)
    moving[220:250, 45:65] = True
    outs = [match_bm_strips(ev, ev, T0, moving) for _ in range(5)]
    assert all(np.array_equal(o, outs[0]) for o in outs)
    assert outs[0].min() >= 0 and outs[0].max() < 160


def test_time_surface_on_region_matches_full_image():
    from evstereo.stereo import _ts_u8_region, time_surface
    rng = np.random.default_rng(1)
    n = 20000
    t = np.sort(rng.integers(0, 30000, n)).astype(np.int64)
    ev = Events(x=rng.uniform(-1, 640, n).astype(np.float32), y=rng.uniform(-1, 480, n).astype(np.float32),
                t=t, p=np.ones(n, np.int8))
    region = np.zeros((480, 640), bool)
    region[100:200, 0:300] = True
    region[400:480, 500:640] = True
    full = (time_surface(ev, 30000, 30000.0) * 255).astype(np.uint8)
    part = _ts_u8_region(ev.x, ev.y, ev.t, region, 30000.0, 30000.0)
    assert np.array_equal(part[region], full[region]) and not part[~region].any()


def test_two_camera_network_reads_the_right_grid(tmp_path):
    """Réseau à 15 canaux : grilles gauche, gauche d'il y a 100 ms, droite, dans cet ordre, sur les lignes lues."""
    torch.manual_seed(0)
    path = tmp_path / "net15.pt"
    torch.save(UNet(15).state_dict(), path)
    pipe = LearnedStereoPipeline(path, CAM, B)
    ev_a, ev_b = scene(0)[0], scene(1)[0]
    t, r0, nr = T0 + 100_000, pipe.cfg.row0, 220 - pipe.cfg.row0
    p = pipe.probability(ev_b, t, ev50_old=ev_a, ev50_right=ev_a)
    for c, ev, t_ref in ((0, ev_b, t), (5, ev_a, T0), (10, ev_a, t)):
        assert np.array_equal(pipe._x[0, c:c + 5, :nr], voxel(ev, t_ref)[:, r0:])
    assert not np.array_equal(p, LearnedStereoPipeline(path, CAM, B).probability(ev_b, t, ev50_old=ev_a, ev50_right=ev_b))
