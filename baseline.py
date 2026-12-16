"""Baseline: rule-labeled contour pipeline (thresholding, contour features, hand-set rules, RBF SVM).

Regions are found by inverted binary thresholding (gray 50) and cv2.findContours, described by eight
features, labeled by five hand-set rules, and an RBF SVM (C=1, gamma='auto') is trained to reproduce the
rule labels. A clip is positive if more than one frame has a positive region. The evaluation reports label
counts, a majority-class baseline, a random region split (E1), a leave-one-clip-out split (E2) and clip-level
results against the clip labels (E3).

Options:
    --contours external   cv2.RETR_EXTERNAL (outer contours only; default)
    --contours ccomp      cv2.RETR_CCOMP, also keeps regions inside holes
    --fold-angle          fold the corner angle into 0..180 degrees

Usage
    python baseline.py --videos DIR --labels labels.csv --out OUTDIR [--stride 5] [--max-train 40000]
                       [--contours external|ccomp] [--fold-angle]

labels.csv columns
    file   video file name inside DIR
    label  1 if the clip shows free fluid, 0 if not
    view   FAST view, for example RUQ, LUQ, pelvis (free text)
    source where the clip comes from and its license (free text)
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = ['area', 'centroid_x', 'centroid_y', 'roundness', 'linearity',
            'sharpness', 'echogenicity', 'echo_variability']

CFG = {'contours': 'external', 'fold_angle': False, 'max_train': 0}


def cap(X, y, seed=42):
    """Random subsample of the training regions for the SVM fit (labeled deviation; 0 = no cap)."""
    n = CFG['max_train']
    if not n or len(y) <= n:
        return X, y
    idx = np.random.default_rng(seed).choice(len(y), n, replace=False)
    return X[idx], y[idx]


# ---------------------------------------------------------------------------
# Features and rules
# ---------------------------------------------------------------------------
def pca_first_ratio(points):
    """Same number as sklearn PCA(n_components=2).fit(points).explained_variance_ratio_[0]."""
    pts = points.astype(np.float64).reshape(-1, 2)
    pts = pts - pts.mean(axis=0)
    cov = pts.T @ pts / max(len(pts) - 1, 1)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    tot = ev.sum()
    return float(ev[0] / tot) if tot > 0 else float('nan')


def extract_geometric_features(contour):
    area = cv2.contourArea(contour)
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    pts = contour.reshape(-1, 2)
    distances = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
    roundness = float(np.std(distances))
    linearity = pca_first_ratio(pts)
    # sharp corners: angle at point i between points i-2 and i+2, counted if 20..80 degrees.
    # Default: no folding into 0..180. --fold-angle folds it.
    sharpness_count = 0
    corners = []
    for i in range(2, len(contour) - 2):
        p1 = contour[i - 2][0]
        p2 = contour[i][0]
        p3 = contour[i + 2][0]
        angle = np.abs(np.arctan2(p3[1] - p2[1], p3[0] - p2[0]) - np.arctan2(p1[1] - p2[1], p1[0] - p2[0]))
        angle = np.degrees(angle)
        if CFG['fold_angle'] and angle > 180:
            angle = 360 - angle
        if 20 <= angle <= 80:
            sharpness_count += 1
            corners.append((int(p2[0]), int(p2[1])))
    return {'area': area, 'centroid': (cx, cy), 'roundness': roundness, 'linearity': linearity,
            'sharpness': sharpness_count, 'corners': corners}


def extract_grayscale_features(contour, image):
    mask = np.zeros(image.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    pixels = image[mask > 0]
    if pixels.size == 0:
        return None
    return {'echogenicity': float(np.mean(pixels)), 'echo_variability': float(np.std(pixels))}


def rule_based_labeling(g, s):
    if g['area'] < 100:
        return 'negative'
    if g['roundness'] > 15:
        return 'negative'
    if s['echogenicity'] > 100:
        return 'negative'
    if g['linearity'] < 0.8:
        return 'negative'
    if g['sharpness'] < 3:
        return 'negative'
    return 'positive'


def find_regions(gray):
    _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    mode = cv2.RETR_EXTERNAL if CFG['contours'] == 'external' else cv2.RETR_CCOMP
    contours, _ = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def process_frame(image, keep_geometry=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    feats, labels, geo = [], [], []
    for c in find_regions(gray):
        g = extract_geometric_features(c)
        s = extract_grayscale_features(c, gray) if g else None
        if g and s:
            lab = rule_based_labeling(g, s)
            feats.append([g['area'], g['centroid'][0], g['centroid'][1], g['roundness'],
                          g['linearity'], g['sharpness'], s['echogenicity'], s['echo_variability']])
            labels.append(1 if lab == 'positive' else 0)
            if keep_geometry:
                geo.append((c, g, s, lab))
    return feats, labels, geo


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def read_labels(path):
    rows = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rows.append({'file': r['file'].strip(), 'label': int(r['label']),
                         'view': (r.get('view') or '').strip(), 'source': (r.get('source') or '').strip()})
    return rows


def video_info(path):
    cap = cv2.VideoCapture(path)
    info = {'fps': cap.get(cv2.CAP_PROP_FPS), 'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return info


def extract_video(path, stride):
    """Return per-region arrays for one video: features, rule labels, frame index, frames used."""
    cap = cv2.VideoCapture(path)
    F, L, FR = [], [], []
    k = 0
    n_frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if k % stride == 0:
            f, l, _ = process_frame(frame)
            F.extend(f)
            L.extend(l)
            FR.extend([n_frames] * len(f))
            n_frames += 1
        k += 1
    cap.release()
    return (np.array(F, dtype=float).reshape(-1, len(FEATURES)), np.array(L, dtype=int),
            np.array(FR, dtype=int), n_frames)


def middle_frame(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 2, 0))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def counts(y):
    return {'negative': int((y == 0).sum()), 'positive': int((y == 1).sum())}


def video_confusion(table, key):
    tp = sum(1 for e in table if key in e and e['label'] == 1 and e[key] == 1)
    fn = sum(1 for e in table if key in e and e['label'] == 1 and e[key] == 0)
    fp = sum(1 for e in table if key in e and e['label'] == 0 and e[key] == 1)
    tn = sum(1 for e in table if key in e and e['label'] == 0 and e[key] == 0)
    sens = tp / (tp + fn) if tp + fn else float('nan')
    spec = tn / (tn + fp) if tn + fp else float('nan')
    return {'TP': tp, 'FN': fn, 'FP': fp, 'TN': tn, 'sensitivity': sens, 'specificity': spec,
            'n_videos': tp + fn + fp + tn}


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def exp_random_split(X, y):
    """E1: scaler on all regions, random 80/20 split over regions."""
    if len(np.unique(y)) < 2:
        return {'note': 'only one class in rule labels; SVM not trained', 'counts': counts(y)}
    Xn = StandardScaler().fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(Xn, y, test_size=0.2, random_state=42)
    clf = SVC(kernel='rbf', C=1, gamma='auto').fit(*cap(Xtr, ytr))
    yp = clf.predict(Xte)
    maj = max((yte == 0).mean(), (yte == 1).mean())
    return {'train_counts': counts(ytr), 'test_counts': counts(yte),
            'agreement': float(accuracy_score(yte, yp)),
            'balanced_agreement': float(balanced_accuracy_score(yte, yp)),
            'majority_baseline': float(maj),
            'confusion_rows_rule_cols_svm': confusion_matrix(yte, yp, labels=[0, 1]).tolist()}


def exp_by_video(per_video, rows):
    """E2 + E3: leave one video out. Scaler fit on the training videos only."""
    names = [r['file'] for r in rows]
    yt_all, yp_all, table = [], [], []
    for i, name in enumerate(names):
        Xte, yte, fr, nfr = per_video[name]
        Xtr = np.vstack([per_video[n][0] for n in names if n != name])
        ytr = np.concatenate([per_video[n][1] for n in names if n != name])
        entry = {'file': name, 'label': rows[i]['label'], 'view': rows[i]['view'], 'frames': nfr,
                 'regions': int(len(yte)), 'rule_positive_regions': int(yte.sum())}
        # rules only, frame positive if any region is rule-positive; video positive if > 1 frame
        rule_pos_frames = len(set(fr[yte == 1].tolist())) if len(yte) else 0
        entry['rule_positive_frames'] = rule_pos_frames
        entry['rule_video_positive'] = int(rule_pos_frames > 1)
        if len(np.unique(ytr)) < 2 or len(yte) == 0:
            entry['svm_note'] = 'skipped (one class in training data or no regions)'
            table.append(entry)
            continue
        sc = StandardScaler().fit(Xtr)
        clf = SVC(kernel='rbf', C=1, gamma='auto').fit(*cap(sc.transform(Xtr), ytr))
        yp = clf.predict(sc.transform(Xte))
        yt_all.append(yte)
        yp_all.append(yp)
        svm_pos_frames = len(set(fr[yp == 1].tolist()))
        entry['svm_positive_frames'] = svm_pos_frames
        entry['svm_video_positive'] = int(svm_pos_frames > 1)
        entry['svm_rule_agreement'] = float(accuracy_score(yte, yp))
        table.append(entry)
    res = {'table': table,
           'video_rules_vs_clip_labels': video_confusion(table, 'rule_video_positive'),
           'video_svm_vs_clip_labels': video_confusion(table, 'svm_video_positive')}
    if yt_all:
        yt = np.concatenate(yt_all)
        yp = np.concatenate(yp_all)
        res['region_agreement_with_rules'] = float(accuracy_score(yt, yp))
        res['region_balanced_agreement'] = float(balanced_accuracy_score(yt, yp))
        res['region_majority_baseline'] = float(max((yt == 0).mean(), (yt == 1).mean()))
    return res


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def annotate(frame):
    _, _, geo = process_frame(frame, keep_geometry=True)
    out = frame.copy()
    for c, g, s, lab in geo:
        col = (0, 255, 0) if lab == 'positive' else (255, 160, 0)
        cv2.drawContours(out, [c], -1, col, 1 if lab == 'negative' else 2, cv2.LINE_AA)
        for pt in g['corners']:
            cv2.circle(out, pt, 2, (0, 0, 255), -1, cv2.LINE_AA)
    n_pos = sum(1 for *_, lab in geo if lab == 'positive')
    return out, len(geo), n_pos


def fig_features(rows, vdir, path, credit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pos = [r for r in rows if r['label'] == 1][:2]
    neg = [r for r in rows if r['label'] == 0][:2]
    pick = pos + neg
    if not pick:
        return
    fig, ax = plt.subplots(2, len(pick), figsize=(3.6 * len(pick), 6.4))
    ax = np.array(ax).reshape(2, -1)
    for j, r in enumerate(pick):
        fr = middle_frame(os.path.join(vdir, r['file']))
        if fr is None:
            continue
        ann, n_all, n_pos = annotate(fr)
        tag = 'free fluid clip' if r['label'] == 1 else 'no free fluid clip'
        ax[0, j].imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        ax[0, j].set_title(f"{r['view'] or r['file']} ({tag})", fontsize=9)
        ax[1, j].imshow(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
        ax[1, j].set_title(f"{n_all} regions, {n_pos} rule-positive", fontsize=9)
        for a in ax[:, j]:
            a.axis('off')
    if credit:
        fig.text(0.5, 0.005, credit, ha='center', fontsize=7, color='#555555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_video_bars(table, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [os.path.splitext(e['file'])[0][:18] for e in table]
    frac = [e['rule_positive_frames'] / max(e['frames'], 1) for e in table]
    cols = ['#c0392b' if e['label'] == 1 else '#2e86c1' for e in table]
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(table)), 3.6))
    ax.bar(range(len(table)), frac, color=cols)
    for k, v in enumerate(frac):
        ax.text(k, v + 0.01, f"{v:.2f}", ha='center', fontsize=6)
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(names, rotation=70, ha='right', fontsize=7)
    ax.set_ylabel('fraction of frames rule-positive')
    ax.set_title('Per clip: red = free fluid label, blue = no free fluid label', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
def clean_nan(o):
    """Replace NaN with None so the JSON is strict."""
    if isinstance(o, dict):
        return {k: clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_nan(v) for v in o]
    if isinstance(o, (float, np.floating)) and np.isnan(o):
        return None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--contours', choices=['external', 'ccomp'], default='external')
    ap.add_argument('--fold-angle', action='store_true')
    ap.add_argument('--credit', default='')
    ap.add_argument('--max-train', type=int, default=0, help='cap on SVM training regions (0 = all)')
    a = ap.parse_args()
    CFG['contours'] = a.contours
    CFG['fold_angle'] = a.fold_angle
    CFG['max_train'] = a.max_train
    os.makedirs(a.out, exist_ok=True)

    rows = read_labels(a.labels)
    missing = [r['file'] for r in rows if not os.path.exists(os.path.join(a.videos, r['file']))]
    if missing:
        raise SystemExit(f'missing videos: {missing}')
    per_video, info = {}, {}
    for r in rows:
        p = os.path.join(a.videos, r['file'])
        info[r['file']] = video_info(p)
        per_video[r['file']] = extract_video(p, a.stride)
        X, y, _, n = per_video[r['file']]
        if n == 0:
            raise SystemExit(f"no decodable frames in {r['file']}")
        print(f"{r['file']}: {n} frames, {len(y)} regions, {int(y.sum())} rule-positive", flush=True)

    X = np.vstack([per_video[r['file']][0] for r in rows])
    y = np.concatenate([per_video[r['file']][1] for r in rows])
    res = {'config': {'contours': a.contours, 'fold_angle': a.fold_angle, 'stride': a.stride, 'max_train': a.max_train},
           'n_videos': len(rows), 'clip_labels': {'positive': sum(r['label'] for r in rows),
                                                  'negative': sum(1 - r['label'] for r in rows)},
           'region_counts': counts(y), 'video_info': info,
           'E1_random_region_split': exp_random_split(X, y),
           'E2_E3_leave_one_video_out': exp_by_video(per_video, rows)}
    with open(os.path.join(a.out, 'results.json'), 'w') as f:
        json.dump(clean_nan(res), f, indent=2, default=float, allow_nan=False)
    with open(os.path.join(a.out, 'per_video.csv'), 'w', newline='') as f:
        tab = res['E2_E3_leave_one_video_out']['table']
        keys = sorted({k for e in tab for k in e})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(tab)
    fig_features(rows, a.videos, os.path.join(a.out, 'fig_features.png'), a.credit)
    fig_video_bars(res['E2_E3_leave_one_video_out']['table'], os.path.join(a.out, 'fig_video_bars.png'))
    print(json.dumps({k: res[k] for k in ['n_videos', 'clip_labels', 'region_counts', 'E1_random_region_split']},
                     indent=2, default=float))
    print(json.dumps({k: v for k, v in res['E2_E3_leave_one_video_out'].items() if k != 'table'},
                     indent=2, default=float))


if __name__ == '__main__':
    main()
