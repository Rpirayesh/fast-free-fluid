"""Interpretable free fluid detector for FAST ultrasound clips.

Steps
1. Fan mask from temporal statistics: the scan sector changes from frame to frame (speckle, motion), the black
   background and burned-in text do not. The convex hull of the largest changing component is the fan; dark
   fluid inside the fan is therefore kept.
2. Candidate anechoic regions: pixels darker than a fraction of the fan's median brightness (per frame), after
   smoothing; connected components above a minimum size.
3. Region features with a physical meaning (see FEATURES).
4. Per frame, the most fluid-like interior region (bounded by tissue, not touching the fan edge) is kept.
   Per clip, features are summarized over frames.

The module is imported by run_detector.py, make_figures.py and vlm_audit.py.
"""
import cv2
import numpy as np
from scipy import ndimage

PARAMS = {
    'max_mask_frames': 80,     # frames used to estimate the fan mask
    'std_thr': 3.0,            # temporal std (gray levels) for "changing" pixels
    'erode': 4,                # px eroded from the fan hull
    'blur': 7,                 # Gaussian blur kernel before thresholding
    'dark_frac': 0.45,         # candidate pixels: gray < dark_frac * fan median
    'min_area_frac': 0.002,    # minimum region area as a fraction of the fan
    'ring': 7,                 # ring width (px) around a region
    'edge_touch_max': 0.25,    # "interior" region: at most this share of its boundary on the fan edge
}

FEATURES = ['area_frac', 'darkness', 'ring_contrast', 'ring_bright', 'uniformity', 'solidity',
            'acute_corners', 'elongation', 'verticality', 'depth', 'edge_touch']

FEATURE_TEXT = {
    'area_frac': 'region area / fan area',
    'darkness': 'region mean / fan median (low = anechoic)',
    'ring_contrast': '(ring mean - region mean) / fan median',
    'ring_bright': 'share of ring pixels brighter than the fan 75th percentile',
    'uniformity': 'region std / fan std (low = uniform)',
    'solidity': 'area / convex hull area (low = angular, conforming shape)',
    'acute_corners': 'number of acute corners (20-80 degrees, folded) on the outline',
    'elongation': 'share of variance on the first principal axis',
    'verticality': '|cos| between principal axis and the beam (vertical) direction',
    'depth': 'centroid depth / fan height',
    'edge_touch': 'share of the outline lying on the fan edge',
}


# ---------------------------------------------------------------------------
def read_gray_frames(path, stride=1, max_frames=None):
    cap = cv2.VideoCapture(path)
    out, idx, k = [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % stride == 0:
            out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            idx.append(k)
            if max_frames and len(out) >= max_frames:
                break
        k += 1
    cap.release()
    return out, idx


def fan_mask(frames):
    """Binary mask of the scan sector, from the temporal std of the frames."""
    stack = np.stack(frames).astype(np.float32)
    std = stack.std(axis=0)
    mean = stack.mean(axis=0)
    changing = (cv2.GaussianBlur(std, (9, 9), 0) > PARAMS['std_thr']).astype(np.uint8)
    changing = cv2.morphologyEx(changing, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(changing)
    if n <= 1:
        m = (mean > 10).astype(np.uint8)
    else:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == big).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cnts))
    mask = np.zeros_like(m)
    cv2.fillPoly(mask, [hull], 1)
    # drop static bright overlay pixels (text, markers) that the hull may include
    static_bright = (std < 1.0) & (mean > 120)
    mask[static_bright] = 0
    e = PARAMS['erode']
    mask = cv2.erode(mask, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    return mask.astype(bool)


def _acute_corners(cnt, step=3):
    pts = cnt.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 2 * step + 1:
        return 0
    c = 0
    for i in range(n):
        p1, p2, p3 = pts[(i - step) % n], pts[i], pts[(i + step) % n]
        a = np.degrees(np.abs(np.arctan2(p3[1] - p2[1], p3[0] - p2[0]) - np.arctan2(p1[1] - p2[1], p1[0] - p2[0])))
        if a > 180:
            a = 360 - a
        if 20 <= a <= 80:
            c += 1
    return c


def frame_regions(gray, mask, mask_info):
    """Candidate dark regions in one frame with their features."""
    fan_vals = gray[mask]
    med = float(np.median(fan_vals)) + 1e-6
    sd = float(fan_vals.std()) + 1e-6
    p75 = float(np.percentile(fan_vals, 75))
    g = cv2.GaussianBlur(gray, (PARAMS['blur'], PARAMS['blur']), 0)
    cand = ((g < PARAMS['dark_frac'] * med) & mask).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(cand)
    fan_area = mask_info['area']
    edge = mask_info['edge']
    top, bottom = mask_info['top'], mask_info['bottom']
    rk = np.ones((2 * PARAMS['ring'] + 1, 2 * PARAMS['ring'] + 1), np.uint8)
    regs = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < PARAMS['min_area_frac'] * fan_area:
            continue
        x, y, w, h = stats[i, :4]
        pad = PARAMS['ring'] + 2
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, gray.shape[1]), min(y + h + pad, gray.shape[0])
        r = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(r, rk) > 0) & (r == 0) & mask[y0:y1, x0:x1]
        gsub = gray[y0:y1, x0:x1]
        rv = gsub[r > 0].astype(np.float64)
        ringv = gsub[ring].astype(np.float64)
        cnts, _ = cv2.findContours(r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        pts = cnt.reshape(-1, 2).astype(np.float64)
        pc = pts - pts.mean(0)
        ev, evec = np.linalg.eigh(pc.T @ pc / max(len(pc) - 1, 1))
        major = evec[:, int(np.argmax(ev))]
        boundary = cnt.reshape(-1, 2) + np.array([x0, y0])
        on_edge = edge[boundary[:, 1].clip(0, edge.shape[0] - 1), boundary[:, 0].clip(0, edge.shape[1] - 1)]
        cy = cents[i][1]
        regs.append({
            'label_id': i, 'bbox': (int(x), int(y), int(w), int(h)), 'offset': (int(x0), int(y0)),
            'contour': boundary.astype(np.int32),
            'area_frac': area / fan_area,
            'darkness': rv.mean() / med,
            'ring_contrast': ((ringv.mean() if ringv.size else rv.mean()) - rv.mean()) / med,
            'ring_bright': float((ringv > p75).mean()) if ringv.size else 0.0,
            'uniformity': rv.std() / sd,
            'solidity': min(area / hull_area, 1.0),
            'acute_corners': _acute_corners(cnt),
            'elongation': float(ev.max() / (ev.sum() + 1e-9)),
            'verticality': float(abs(major[1])),
            'depth': float((cy - top) / max(bottom - top, 1)),
            'edge_touch': float(on_edge.mean()),
        })
    return regs


def mask_info(mask):
    ys = np.where(mask.any(axis=1))[0]
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return {'area': int(mask.sum()), 'edge': edge, 'top': int(ys.min()), 'bottom': int(ys.max())}


def fluid_score(r):
    """Pre-specified ranking score for "most fluid-like" region in a frame (no training):
    dark, bounded by brighter tissue, not on the fan edge. Larger is more fluid-like."""
    if r['edge_touch'] > PARAMS['edge_touch_max']:
        return -1.0
    return r['ring_contrast'] * np.sqrt(r['area_frac'])


def best_region(regs):
    if not regs:
        return None
    b = max(regs, key=fluid_score)
    return b if fluid_score(b) > 0 else None


def analyze_clip(path, stride=5):
    """Per-frame best interior region features for one clip."""
    frames, idx = read_gray_frames(path, stride=1)
    sub = frames[::max(1, len(frames) // PARAMS['max_mask_frames'])]
    mask = fan_mask(sub)
    mi = mask_info(mask)
    rows = []
    for k in range(0, len(frames), stride):
        regs = frame_regions(frames[k], mask, mi)
        b = best_region(regs)
        row = {'frame': idx[k], 'n_candidates': len(regs), 'has_interior': int(b is not None)}
        for f in FEATURES:
            row[f] = b[f] if b is not None else np.nan
        rows.append(row)
    return {'mask': mask, 'mask_info': mi, 'frames': rows}


def clip_features(frame_rows):
    """Clip descriptor: share of frames with an interior candidate, and medians of the best-region features."""
    d = {'interior_rate': float(np.mean([r['has_interior'] for r in frame_rows]))}
    for f in FEATURES:
        v = np.array([r[f] for r in frame_rows], dtype=float)
        v = v[~np.isnan(v)]
        d[f] = float(np.median(v)) if v.size else np.nan
    return d
