"""Mesures de la chaîne sur DSEC-MOS : objets vrais, appariement détections / objets vrais, scores, intervalles de
confiance par bootstrap en blocs, temps de calcul et temps de réaction en mode continu.

Une étape est un dict ``z`` : ``gt`` masque vrai (H, W) (440 premières lignes annotées), ``act`` pixels actifs.
Un objet détecté est correct si au moins la moitié de ses pixels tombent dans le masque vrai dilaté (11×11) ; un objet
vrai (composante du masque avec ≥ 50 pixels actifs) est retrouvé si au moins 20 pixels d'objets détectés tombent
dedans. Ces deux comptes sont « plusieurs-à-un » : une détection qui couvre deux objets vrais les retrouve tous les
deux ; l'appariement un-à-un et l'IoU pixel sont donnés à côté.
"""

from __future__ import annotations

import cv2
import numpy as np

DILATE_GT = np.ones((11, 11), np.uint8)


def timing_stats(compute_ms) -> dict:
    """Moyenne, médiane, p95 et maximum des temps de calcul (ms)."""
    v = np.asarray(compute_ms, float)
    return dict(moyenne=float(v.mean()), mediane=float(np.median(v)), p95=float(np.percentile(v, 95)),
                max=float(v.max()))


def continuous_reaction(compute_ms) -> dict:
    """Réaction en **mode continu** : chaque étape démarre dès la fin de la précédente (période = son calcul).
    Un mouvement apparu pendant l'étape k (durée c_k) est vu par l'étape k + 1, rendue c_k+1 après son début :
    réaction moyenne = Σ c_k (c_k / 2 + c_k+1) / Σ c_k (instant d'apparition uniforme ; les longues étapes pèsent
    davantage) ; p95 = 95e centile de cette réaction ; pire cas = p95 de c_k + c_k+1 (mouvement apparu juste au début
    d'une étape), plus sévère que le p95 ; max = max de c_k + c_k+1."""
    c = np.asarray(compute_ms, float)
    a, b = c[:-1], c[1:]
    fin = np.cumsum(a)
    u = (np.arange(200000) + 0.5) / 200000 * fin[-1]         # instants d'apparition, répartis uniformément
    k = np.searchsorted(fin, u, side="right")
    return dict(periode=float(c.mean()), reaction_moyenne=float((a * (a / 2 + b)).sum() / a.sum()),
                reaction_p95=float(np.percentile(fin[k] - u + b[k], 95)),
                reaction_pire=float(np.percentile(a + b, 95)), reaction_max=float((a + b).max()))


def mos_targets(z: dict) -> dict:
    """Ajoute les objets vrais (composantes avec ≥ 50 pixels actifs) et le masque vrai dilaté."""
    n_lab, lab = cv2.connectedComponents(z["gt"].astype(np.uint8))
    z["gts"] = [lab == j for j in range(1, n_lab) if ((lab == j) & z["act"]).sum() >= 50]
    z["gt_d"] = cv2.dilate(z["gt"].astype(np.uint8), DILATE_GT) > 0
    return z


def match_objects(masks: list, z: dict) -> np.ndarray:
    """Comptes d'une étape (``z`` préparé par ``mos_targets``) pour les objets détectés ``masks`` (un masque (H, W)
    par objet) : [corrects, détectés, retrouvés, vrais, tp_un_a_un, inter, union].

    - ``tp_un_a_un`` : appariement glouton un-à-un. Une paire (détection, objet vrai) est possible si au moins
      20 pixels de la détection tombent dans l'objet vrai dilaté (11×11) ; les paires sont prises par recouvrement
      décroissant, chaque détection et chaque objet vrai au plus une fois.
    - ``inter``, ``union`` : pixels de l'union des objets détectés et des pixels actifs du masque vrai
      (``gt & act``) ; IoU pixel = inter / union."""
    det = np.zeros_like(z["gt"])
    for m in masks:
        det |= m
    pairs = []
    for j, g in enumerate(z["gts"]):
        g_d = cv2.dilate(g.astype(np.uint8), DILATE_GT) > 0
        for i, m in enumerate(masks):
            n_in = int((m & g_d).sum())
            if n_in >= 20:
                pairs.append((-n_in, i, j))
    used_det, used_gt = set(), set()
    for _, i, j in sorted(pairs):                    # recouvrement décroissant (égalités : ordre des indices)
        if i not in used_det and j not in used_gt:
            used_det.add(i)
            used_gt.add(j)
    gt_act = z["gt"] & z["act"]
    return np.array([sum((m & z["gt_d"]).sum() >= 0.5 * m.sum() for m in masks), len(masks),
                     sum((g & det).sum() >= 20 for g in z["gts"]), len(z["gts"]), len(used_det),
                     (det & gt_act).sum(), (det | gt_act).sum()], np.int64)


def object_scores(acc: np.ndarray, n_steps: int) -> dict:
    """Scores objet à partir des comptes cumulés de ``match_objects`` (4 premiers : plusieurs-à-un ; avec 7 comptes,
    aussi les scores un-à-un et l'IoU pixel)."""
    prec, rec = acc[0] / max(acc[1], 1), acc[2] / max(acc[3], 1)
    out = dict(precision=prec, rappel=rec, f1=2 * prec * rec / max(prec + rec, 1e-9),
               objets_par_etape=acc[1] / n_steps, vrais_par_etape=acc[3] / n_steps)
    if len(acc) >= 7:
        p1, r1 = acc[4] / max(acc[1], 1), acc[4] / max(acc[3], 1)
        out.update(precision_1a1=p1, rappel_1a1=r1, f1_1a1=2 * p1 * r1 / max(p1 + r1, 1e-9),
                   iou_pixels=acc[5] / max(acc[6], 1))
    return out


def block_bootstrap(per_step, block: int = 10, n: int = 2000, seed: int = 0) -> dict:
    """Intervalles de confiance à 95 % des scores objet, par bootstrap par blocs.

    ``per_step`` : une liste de tableaux (un par séquence) des comptes de ``match_objects`` par étape
    (n_étapes × 4 ou 7). Dans chaque séquence, on tire avec remise des blocs de ``block`` étapes consécutives
    jusqu'à retrouver sa longueur (des étapes voisines se ressemblent : les tirer une à une sous-estimerait
    l'incertitude) ; les comptes tirés sont cumulés sur les séquences et les scores recalculés, ``n`` fois.
    Renvoie {score: [borne 2,5 %, borne 97,5 %]} pour precision, rappel, f1 (et, avec 7 comptes, leurs versions
    un-à-un et iou_pixels)."""
    rng = np.random.default_rng(seed)
    per_step = [np.asarray(a, float) for a in per_step]
    total = np.zeros((n, per_step[0].shape[1]))
    n_steps = 0
    for a in per_step:
        m = len(a)
        b = min(block, m)
        k = -(-m // b)                                   # blocs par tirage (le dernier est tronqué)
        lens = np.full(k, b)
        lens[-1] = m - (k - 1) * b
        c = np.vstack([np.zeros(a.shape[1]), np.cumsum(a, 0)])   # somme d'un bloc = différence de cumuls (exacte)
        starts = rng.integers(0, m - b + 1, (n, k))
        total += (c[starts + lens] - c[starts]).sum(1)
        n_steps += m
    keys = ["precision", "rappel", "f1"]
    if total.shape[1] >= 7:
        keys += ["precision_1a1", "rappel_1a1", "f1_1a1", "iou_pixels"]
    draws = [object_scores(t, n_steps) for t in total]
    return {key: [float(v) for v in np.percentile([d[key] for d in draws], [2.5, 97.5])] for key in keys}


def link_targets(prev: list, cur: list) -> list:
    """Suivi des objets vrais d'un masque au suivant : pour chaque objet de ``cur``, indice de l'objet de ``prev``
    qui le recouvre le plus une fois dilaté (11×11), ou None (objet nouveau) ; chaque objet de ``prev`` sert une
    fois au plus (recouvrement décroissant)."""
    pairs = []
    for i, p in enumerate(prev):
        p_d = cv2.dilate(p.astype(np.uint8), DILATE_GT) > 0
        for j, c in enumerate(cur):
            n = int((p_d & c).sum())
            if n:
                pairs.append((-n, i, j))
    out, used = [None] * len(cur), set()
    for _, i, j in sorted(pairs):
        if out[j] is None and i not in used:
            out[j] = i
            used.add(i)
    return out


def track_step(gt: np.ndarray, act: np.ndarray, det: np.ndarray, state: dict, n: int) -> list:
    """Suit les objets vrais à l'étape de masque ``n`` (``state`` : dict vide au départ, mis à jour). Les composantes
    du masque vrai (≥ 20 px) sont reliées à celles de l'étape précédente (``link_targets``) ; un objet vrai (≥ 50
    pixels actifs) est retrouvé si au moins 20 pixels détectés (``det``) tombent dedans, comme dans ``match_objects``.
    ``state["pistes"]`` : {id: [première étape comme objet vrai, première étape retrouvé ou None, étapes comme objet
    vrai]}. Renvoie, pour chaque objet vrai de l'étape, (déplacement de son centre depuis l'étape précédente en px, ou
    None si l'objet est nouveau ou si sa surface a changé de plus d'un facteur 2, retrouvé)."""
    n_lab, lab, st, cen = cv2.connectedComponentsWithStats(gt.astype(np.uint8))
    keep = [j for j in range(1, n_lab) if st[j, cv2.CC_STAT_AREA] >= 20]
    comps = [lab == j for j in keep]
    link = link_targets(state.get("comps", []), comps)
    pistes = state.setdefault("pistes", {})
    ids, out = [], []
    for j, c, i in zip(keep, comps, link):
        if i is None:
            state["suivant"] = state.get("suivant", 0) + 1
        ids.append(state["suivant"] if i is None else state["ids"][i])
        if (c & act).sum() < 50:
            continue
        found = bool((c & det).sum() >= 20)
        p = pistes.setdefault(ids[-1], [n, None, 0])
        p[2] += 1
        if found and p[1] is None:
            p[1] = n
        move = None
        if i is not None and 0.5 <= st[j, cv2.CC_STAT_AREA] / state["aires"][i] <= 2:
            move = float(np.hypot(*(cen[j] - state["centres"][i])))
        out.append((move, found))
    state.update(comps=comps, ids=ids, centres=[cen[j] for j in keep], aires=[st[j, cv2.CC_STAT_AREA] for j in keep])
    return out


def first_detection_delays(pistes: dict) -> list:
    """Délai de première détection (en étapes de masque, None si jamais retrouvé) des objets vrais apparus pendant
    la séquence : absents comme objets vrais à la première étape, objets vrais pendant au moins deux étapes."""
    return [None if f is None else f - s for s, f, k in pistes.values() if s > 0 and k >= 2]


def delay_summary(delays: list, step_ms: float = 50.0) -> dict:
    """Résumé des délais de première détection : objets, jamais retrouvés, part retrouvée dès l'étape d'apparition
    et au plus 1, 2 ou 4 étapes après, médiane (ms) des délais des objets retrouvés."""
    found = np.array([d for d in delays if d is not None])
    n = max(len(delays), 1)
    return dict(objets=len(delays), jamais=len(delays) - len(found),
                **{f"part_des_{k}": float((found <= k).sum() / n) for k in (0, 1, 2, 4)},
                mediane_ms=float(step_ms * np.median(found)) if len(found) else None)


def hull_mask(masks: list, shape: tuple) -> np.ndarray:
    """Union des enveloppes convexes des objets détectés (masque plein, pour les mesures J et F)."""
    out = np.zeros(shape, np.uint8)
    for m in masks:
        cv2.fillConvexPoly(out, cv2.convexHull(cv2.findNonZero(m.astype(np.uint8))), 1)
    return out > 0


def region_contour(pred: np.ndarray, gt: np.ndarray, tol_px: int) -> tuple:
    """Mesures de la segmentation vidéo (DAVIS) : J = IoU des masques, F = mesure F des contours à ``tol_px`` près ;
    1 si les deux masques sont vides."""
    union = (pred | gt).sum()
    j = 1.0 if union == 0 else float((pred & gt).sum() / union)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    edge = lambda m: m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)  # noqa: E731
    bp, bg = edge(pred), edge(gt)
    if not bp.any() and not bg.any():
        return j, 1.0
    if not bp.any() or not bg.any():
        return j, 0.0
    p = (bp & (cv2.dilate(bg.astype(np.uint8), k) > 0)).sum() / bp.sum()
    r = (bg & (cv2.dilate(bp.astype(np.uint8), k) > 0)).sum() / bg.sum()
    return j, 0.0 if p + r == 0 else float(2 * p * r / (p + r))
