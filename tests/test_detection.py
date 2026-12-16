import numpy as np

from evstereo.detection import detect_objects, group_masks, mode_disparity
from evstereo.io_dsec import Camera


def test_two_blobs_give_two_objects_at_right_depth():
    cam, B = Camera(500.0, 500.0, 320.0, 240.0), 0.5
    moving = np.zeros((480, 640), bool)
    disp = np.zeros((480, 640), np.float32)
    moving[100:120, 100:120] = True; disp[100:120, 100:120] = 25.0      # Z = 10 m
    moving[300:330, 400:420] = True; disp[300:330, 400:420] = 50.0      # Z = 5 m
    moving[10, 10] = True                                               # bruit isolé : ignoré
    objs = sorted(detect_objects(moving, disp, cam, B), key=lambda o: o.xyz[2])
    assert len(objs) == 2
    assert np.isclose(objs[0].xyz[2], 5.0) and np.isclose(objs[1].xyz[2], 10.0)
    assert np.isclose(objs[1].xyz[0], (109.5 - 320) * 10 / 500)


def test_mode_resists_spread_outliers():
    cam, B = Camera(500.0, 500.0, 320.0, 240.0), 0.5
    moving = np.zeros((480, 640), bool); moving[100:120, 100:120] = True
    disp = np.zeros((480, 640), np.float32)
    rng = np.random.default_rng(0)
    disp[100:120, 100:108] = 10.0 + rng.uniform(-0.4, 0.4, (20, 8))         # 40 % de bons appariements
    disp[100:120, 108:120] = rng.uniform(30, 70, (20, 12))                   # 60 % de faux, étalés plus loin
    assert np.median(disp[moving]) > 30                                      # la médiane tombe dans les faux
    mode, = detect_objects(moving, disp, cam, B)
    assert abs(mode.disp - 10.0) < 0.2 and np.isclose(mode.xyz[2], 25.0, rtol=0.02)


def test_min_disp():
    cam, B = Camera(500.0, 500.0, 320.0, 240.0), 0.5
    moving = np.zeros((480, 640), bool); moving[100:120, 100:120] = True     # 400 px
    disp = np.zeros((480, 640), np.float32); disp[100:103, 100:102] = 25.0  # 6 disparités seulement
    assert detect_objects(moving, disp, cam, B) == []                       # défaut : min_px / 2 = 10 disparités
    assert len(detect_objects(moving, disp, cam, B, min_disp=5)) == 1


def test_object_at_disparity_limit_is_flagged():
    cam, B = Camera(500.0, 500.0, 320.0, 240.0), 0.5
    moving = np.zeros((480, 640), bool); moving[100:120, 100:120] = True
    for d, flagged in ((154.0, False), (157.0, True)):                       # plage cherchée : 0 à 159 px
        obj, = detect_objects(moving, np.where(moving, d, 0).astype(np.float32), cam, B)
        assert obj.at_limit == flagged


def _detect_reference(moving, disp, cam, B, dilate_px=7, min_px=40, min_disp=None):
    """Version d'origine (composantes parcourues sur toute l'image), pour vérifier la version par boîtes."""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(moving.astype(np.uint8),
                                                                   np.ones((dilate_px, dilate_px), np.uint8)), connectivity=8)
    out = []
    for i in range(1, n):
        m = (lab == i) & moving
        d = disp[m]
        d = d[d > 0]
        if m.sum() < min_px or d.size < (min_px // 2 if min_disp is None else min_disp):
            continue
        dm = mode_disparity(d)
        z = cam.fx * B / dm
        ys, xs = np.nonzero(m)
        out.append((m, dm, np.array([(xs.mean() - cam.cx) * z / cam.fx, (ys.mean() - cam.cy) * z / cam.fy, z])))
    return out


def test_detect_objects_matches_reference_on_random_masks():
    cam, B = Camera(560.0, 560.0, 320.0, 240.0), 0.6
    rng = np.random.default_rng(1)
    for _ in range(5):
        moving = rng.random((480, 640)) < 0.002
        for _ in range(8):                                   # quelques taches de tailles variées
            y, x, h, w = rng.integers(0, 440), rng.integers(0, 600), rng.integers(3, 40), rng.integers(3, 40)
            moving[y:y + h, x:x + w] |= rng.random((min(h, 480 - y), min(w, 640 - x))) < 0.6
        disp = np.where(moving & (rng.random((480, 640)) < 0.7), rng.uniform(1, 60, (480, 640)), 0).astype(np.float32)
        new = detect_objects(moving, disp, cam, B, min_px=20, min_disp=5)
        ref = _detect_reference(moving, disp, cam, B, min_px=20, min_disp=5)
        assert len(new) == len(ref) > 0
        for o, (m, dm, xyz) in zip(new, ref):
            assert (o.mask == m).all() and o.disp == dm and np.array_equal(o.xyz, xyz)


def test_mode_disparity():
    good = [10.0, 10.2, 9.8, 10.4]
    # histogramme cumulé avec les voisines : maximum 4 en 9, 10 et 11, premier pic 9 ; à ±1,5 px : les 4 bonnes
    assert mode_disparity(np.array(good + [25.0, 40.0, 55.0, 70.0])) == np.median(good)   # médiane : 17,7
    near = [20.0, 20.4, 21.0, 19.6, 20.2]               # maximum 5 en 20 et 21 → pic 20 ; les 5 px sont écartés
    assert mode_disparity(np.array([5.0, 5.0, 5.0] + near)) == np.median(near)
    assert mode_disparity(np.array([33.3], np.float32)) == np.float32(33.3)              # une seule valeur


def test_height_filter_and_disparity_floor():
    from evstereo.detection import detect_objects
    from evstereo.io_dsec import Camera
    cam = Camera(500.0, 500.0, 320.0, 240.0)
    moving = np.zeros((480, 640), bool)
    moving[10:20, 100:110] = True          # haut de l'image : au-dessus de la caméra
    moving[300:310, 400:410] = True        # bas de l'image : sous la caméra
    disp = np.zeros((480, 640), np.float32)
    disp[10:20, 100:110] = 2.0             # 2 px : très loin, donc très haut
    disp[300:310, 400:410] = 20.0
    disp[300:302, 400:410] = 1.0           # quelques faux appariements à 1 px
    kw = dict(min_px=20, min_disp=5)
    assert len(detect_objects(moving, disp, cam, 0.6, **kw)) == 2
    objs = detect_objects(moving, disp, cam, 0.6, max_height_m=4.0, **kw)
    assert len(objs) == 1 and objs[0].xyz[1] > 0
    floor = detect_objects(moving, disp, cam, 0.6, max_height_m=4.0, min_obj_disp=4.0, **kw)
    assert floor[0].disp == 20.0 and np.isclose(floor[0].xyz[2], 500.0 * 0.6 / 20.0)


def test_group_masks_matches_detect_objects_groups():
    """Groupes sans 3D (choix du seuil à l'apprentissage) = groupes de ``detect_objects`` quand toutes les
    disparités sont connues."""
    cam = Camera(560.0, 560.0, 320.0, 240.0)
    rng = np.random.default_rng(2)
    moving = rng.random((480, 640)) < 0.003
    moving[100:130, 200:240] = moving[300:305, 50:52] = True
    groups = group_masks(moving, 20)
    objs = detect_objects(moving, np.where(moving, 10.0, 0).astype(np.float32), cam, 0.6, min_px=20, min_disp=1)
    assert len(groups) == len(objs) > 0
    assert all((g == o.mask).all() for g, o in zip(groups, objs))
