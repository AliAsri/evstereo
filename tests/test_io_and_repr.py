"""Lecture DSEC (événements, rectification, disparité, calibration) et surfaces temporelles, sur une petite séquence
synthétique écrite au format DSEC dans un dossier temporaire."""

from pathlib import Path

import cv2
import h5py
import hdf5plugin
import numpy as np
import pytest
import yaml

from evstereo.io_dsec import Events, EventSlicer, load_calibration, load_disparity, load_rectify_map, rectify
from evstereo.stereo import time_surface

H, W, FX, B, DISP, T_OFF = 480, 640, 560.0, 0.6, 20.0, 1_000_000


def _write_events(path: Path, rng, n_ms=100) -> None:
    t = np.sort(rng.integers(0, n_ms * 1000, 60 * n_ms))
    path.parent.mkdir(parents=True, exist_ok=True)
    comp = hdf5plugin.Blosc(cname="zstd")
    with h5py.File(path, "w") as f:
        g = f.create_group("events")
        g.create_dataset("x", data=rng.integers(0, W, t.size).astype(np.uint16), **comp)
        g.create_dataset("y", data=rng.integers(0, H, t.size).astype(np.uint16), **comp)
        g.create_dataset("t", data=t.astype(np.uint32), **comp)
        g.create_dataset("p", data=rng.integers(0, 2, t.size).astype(np.uint8), **comp)
        f.create_dataset("ms_to_idx", data=np.searchsorted(t, np.arange(n_ms + 2) * 1000).astype(np.uint64), **comp)
        f.create_dataset("t_offset", data=np.int64(T_OFF))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)               # rectification identité
    with h5py.File(path.parent / "rectify_map.h5", "w") as f:
        f.create_dataset("rectify_map", data=np.stack([xx, yy], axis=-1))


@pytest.fixture(scope="module")
def seq(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    _write_events(out / "events" / "left" / "events.h5", np.random.default_rng(0))
    Q = [[1, 0, 0, -320.0], [0, 1, 0, -240.0], [0, 0, 0, FX], [0, 0, -1.0 / B, 0]]
    (out / "calibration").mkdir()
    with open(out / "calibration" / "cam_to_cam.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"intrinsics": {"camRect0": {"camera_matrix": [FX, FX, 320.0, 240.0]},
                                       "camRect3": {"camera_matrix": [FX, FX, 320.0, 240.0]}},
                        "disparity_to_depth": {"cams_03": Q}}, f)
    disp = np.zeros((H, W), np.uint16)
    disp[200:280, 300:380] = int(DISP * 256)
    (out / "disparity" / "event").mkdir(parents=True)
    cv2.imwrite(str(out / "disparity" / "event" / "000000.png"), disp)
    return out


def test_slicer_exact_window(seq):
    with EventSlicer(seq / "events" / "left" / "events.h5") as sl:
        t0 = sl.t_first + 20_500
        ev = sl.get(t0, t0 + 10_000)
        assert len(ev) > 0
        assert ev.t.min() >= t0 and ev.t.max() < t0 + 10_000
        t_all = np.asarray(sl.events["t"], dtype=np.int64) + sl.t_offset    # même résultat qu'un filtrage brut
        assert len(ev) == int(((t_all >= t0) & (t_all < t0 + 10_000)).sum())


def test_window_before_file_start_is_empty(seq):
    with EventSlicer(seq / "events" / "left" / "events.h5") as sl:
        assert len(sl.get(sl.t_offset - 150_000, sl.t_offset - 100_000)) == 0


def test_rectify_identity(seq):
    d = seq / "events" / "left"
    with EventSlicer(d / "events.h5") as sl:
        ev = sl.get(sl.t_first, sl.t_first + 5_000)
    evr = rectify(ev, load_rectify_map(d / "rectify_map.h5"))
    assert len(evr) == len(ev)
    np.testing.assert_allclose(evr.x, ev.x)


def test_rectify_matches_numpy_reference():
    """Rectification parallèle : mêmes événements gardés, mêmes valeurs, même ordre que le calcul NumPy."""
    rng = np.random.default_rng(0)
    rmap = np.stack([rng.uniform(-20, 660, (480, 640)), rng.uniform(-20, 500, (480, 640))], -1).astype(np.float32)
    rmap[0, 0] = (639.0, 479.0)                                     # bords exacts : gardés
    n = 100_003
    ev = Events(rng.integers(0, 640, n).astype(np.uint16), rng.integers(0, 480, n).astype(np.uint16),
                np.sort(rng.integers(0, 10**6, n)).astype(np.int64), rng.integers(0, 2, n).astype(np.uint8))
    ev.x[:5], ev.y[:5] = 0, 0
    xy = rmap[ev.y.astype(np.int64), ev.x.astype(np.int64)]
    keep = (xy[:, 0] >= 0) & (xy[:, 0] <= 639) & (xy[:, 1] >= 0) & (xy[:, 1] <= 479)
    r = rectify(ev, rmap)
    for got, ref in ((r.x, xy[keep, 0]), (r.y, xy[keep, 1]), (r.t, ev.t[keep]), (r.p, ev.p[keep])):
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(got, ref)
    assert len(rectify(Events(*(a[:0] for a in (ev.x, ev.y, ev.t, ev.p))), rmap)) == 0


def test_time_surface(seq):
    with EventSlicer(seq / "events" / "left" / "events.h5") as sl:
        t0 = sl.t_first + 30_000
        ev = sl.get(t0, t0 + 10_000)
    ts = time_surface(ev, t0 + 10_000)
    assert ts.shape == (H, W) and 0.0 <= ts.min() and 0.0 < ts.max() <= 1.0


def test_disparity_and_depth(seq):
    disp, valid = load_disparity(seq / "disparity" / "event" / "000000.png")
    assert valid.any()
    np.testing.assert_allclose(disp[valid], DISP)
    z = load_calibration(seq / "calibration" / "cam_to_cam.yaml").disparity_to_depth(disp)
    np.testing.assert_allclose(z[valid], FX * B / DISP, rtol=1e-5)
