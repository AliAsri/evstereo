import numpy as np
import pytest
import torch

from evstereo.io_dsec import Camera, Events
from evstereo.learned import H2, W2, LearnedStereoPipeline, UNet, _voxel_kernel, keep_confident, voxel


def _voxel_reference(ev, t1, bins=5, win_us=50000, rows=440):
    """Version vectorisée d'origine (celle qui a servi à construire le jeu d'apprentissage)."""
    keep = ev.y < rows
    x = (ev.x[keep] * 0.5).astype(np.int64).clip(0, W2 - 1)
    y = (ev.y[keep] * 0.5).astype(np.int64).clip(0, H2 - 1)
    tb = (bins - 1) * (1 - (t1 - ev.t[keep].astype(np.int64)) / win_us)
    pol = np.where(ev.p[keep] > 0, 1.0, -1.0)
    vox = np.zeros(bins * H2 * W2)
    b0 = np.floor(tb).astype(np.int64).clip(0, bins - 1)
    w1 = (tb - b0).clip(0, 1)
    for b, w in ((b0, 1 - w1), ((b0 + 1).clip(0, bins - 1), w1)):
        vox += np.bincount((b * H2 + y) * W2 + x, pol * w, bins * H2 * W2)
    vox = vox.reshape(bins, H2, W2)
    return np.sign(vox) * np.log1p(np.abs(vox))


def _events(n, t1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(t1 - 50000, t1 + 1, n)).astype(np.int64)
    return Events(rng.uniform(0, 639, n).astype(np.float32), rng.uniform(0, 479, n).astype(np.float32),
                  t, rng.integers(0, 2, n).astype(np.uint8))


def test_voxel_matches_reference():
    ev = _events(20000, 1_000_000)
    assert np.allclose(voxel(ev, 1_000_000), _voxel_reference(ev, 1_000_000), atol=1e-12)


def test_voxel_same_grid_for_any_thread_count():
    """Ni le nombre de volumes (un par fil), ni la limitation aux lignes ≥ ``row0``, ni un appel précédent ne changent
    un seul bit de la grille."""
    ev = _events(20000, 1_000_000, seed=3)
    part = lambda n, row0=0: np.zeros((n, H2 - row0, W2, 5), np.int32)  # noqa: E731
    args = (ev.x, ev.y, ev.t, ev.p, np.int64(1_000_000), 50000, 440)
    ref = _voxel_kernel(*args, 0, part(1))
    for n in (2, 3, 7):
        work = part(n)
        for _ in range(2):
            assert np.array_equal(_voxel_kernel(*args, 0, work), ref)
    assert np.array_equal(voxel(ev, 1_000_000, row0=60), ref[:, 60:])


def test_learned_chain_runs(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "net.pt"
    torch.save(UNet(5).state_dict(), path)
    pipe = LearnedStereoPipeline(path, Camera(560.0, 560.0, 320.0, 240.0), 0.6)
    pipe.cfg.threshold, pipe.cfg.min_peak = 0.0, 0.0  # réseau non entraîné : tout pixel actif est « mobile »
    t1 = 1_000_000
    ev = _events(30000, t1)
    r = pipe.step(ev, _events(5000, t1, 1), (_events(5000, t1, 1), _events(5000, t1, 2)), t1)
    assert r.moving.shape == (480, 640) and r.moving[:440].any() and not r.moving[440:].any()
    assert r.n_query > 0 and set(r.times_ms) == {"detecteur", "stereo", "objets"}


def test_keep_confident_drops_unsure_groups():
    moving = np.zeros((480, 640), bool)
    moving[100:110, 100:110] = True                  # groupe sûr (un pixel à 0,99)
    moving[300:310, 300:310] = True                  # groupe peu sûr (0,8 partout)
    prob = np.where(moving, 0.8, 0.0)
    prob[105, 105] = 0.99
    kept = keep_confident(moving, prob, 0.95)
    assert kept[100:110, 100:110].all() and not kept[300:310, 300:310].any()
    assert (keep_confident(moving, prob, 0.0) == moving).all()


def test_history_input_uses_previous_step(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "net10.pt"
    torch.save(UNet(10).state_dict(), path)
    pipe = LearnedStereoPipeline(path, Camera(560.0, 560.0, 320.0, 240.0), 0.6)
    assert pipe.cin == 10
    ev_a, ev_b = _events(20000, 1_000_000, 3), _events(20000, 1_100_000, 4)
    pipe.probability(ev_a, 1_000_000)                        # 1re étape : grille courante en double
    p_hist = pipe.probability(ev_b, 1_100_000)               # 100 ms plus tard : grille précédente = ev_a
    fresh = LearnedStereoPipeline(path, Camera(560.0, 560.0, 320.0, 240.0), 0.6)
    p_alone = fresh.probability(ev_b, 1_100_000)             # sans passé : grille courante en double
    assert not np.allclose(p_hist, p_alone)


def test_keep_confident_matches_reference_on_random_maps():
    import cv2
    rng = np.random.default_rng(2)
    moving = rng.random((480, 640)) < 0.01
    prob = rng.random((480, 640)).astype(np.float32)
    n, lab = cv2.connectedComponents(cv2.dilate(moving.astype(np.uint8), np.ones((7, 7), np.uint8)), connectivity=8)
    peak = np.zeros(n)
    np.maximum.at(peak, lab[moving], prob[moving])           # version d'origine
    assert (keep_confident(moving, prob, 0.97) == (moving & (peak >= 0.97)[lab])).all()


def test_openvino_engine_matches_torch(tmp_path):
    pytest.importorskip("openvino")
    torch.manual_seed(1)
    path = tmp_path / "net10_w8.pt"
    torch.save(UNet(10, 8).state_dict(), path)
    cam = Camera(560.0, 560.0, 320.0, 240.0)
    pipes = [LearnedStereoPipeline(path, cam, 0.6, engine=e) for e in ("torch", "openvino")]
    for k, t1 in enumerate((1_000_000, 1_100_000)):          # 2e étape : avec la grille précédente
        ev = _events(20000, t1, 5 + k)
        p_torch, p_ov = (p.probability(ev, t1) for p in pipes)
        assert np.abs(p_torch - p_ov).max() < 1e-4
