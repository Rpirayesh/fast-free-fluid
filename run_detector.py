"""Evaluate the interpretable detector (detector.py) on the public clips.

Outputs in results/detector/:
  frames.csv        best interior region per sampled frame
  clips.csv         clip descriptors and scores
  results.json      AUCs with bootstrap CIs, LOCO and cross-source results, coefficients, per-feature AUCs

Methods (all at clip level)
  rule    training-free: a frame is positive if its best interior region is large, anechoic and bounded by
          brighter tissue (thresholds fixed in RULE before looking at results); clip score = share of positive
          frames.
  logreg  L2 logistic regression (C=1, balanced classes) on standardized clip descriptors, leave one clip out.
  xsrc    logreg trained on one source, tested on the other.
"""
import argparse
import csv
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import detector as D

RULE = {'area_frac': 0.01, 'darkness': 0.35, 'ring_contrast': 0.5}
CLIP_FEATS = ['interior_rate'] + D.FEATURES


def rule_frame(r):
    if not r['has_interior']:
        return 0
    return int(r['area_frac'] >= RULE['area_frac'] and r['darkness'] <= RULE['darkness']
               and r['ring_contrast'] >= RULE['ring_contrast'])


def auc_ci(y, s, n=2000, seed=0):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    a = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        bs.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {'auc': float(a), 'ci95': [float(lo), float(hi)]}


def youden_threshold(y, s):
    best, thr = -1, 0.5
    for t in np.unique(s):
        p = s >= t
        sens = (p & (y == 1)).sum() / max((y == 1).sum(), 1)
        spec = (~p & (y == 0)).sum() / max((y == 0).sum(), 1)
        if sens + spec - 1 > best:
            best, thr = sens + spec - 1, t
    return thr


def confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {'TP': tp, 'FN': fn, 'FP': fp, 'TN': tn}


def fit_predict(Xtr, ytr, Xte):
    """Median imputer, standardizer and balanced L2 logistic regression, all fit on the training clips only."""
    m = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(),
                      LogisticRegression(class_weight='balanced', max_iter=2000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', default='videos')
    ap.add_argument('--labels', default='labels.csv')
    ap.add_argument('--out', default='results/detector')
    ap.add_argument('--stride', type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.labels, encoding='utf-8-sig')))
    clips, frames_out = [], []
    for r in rows:
        res = D.analyze_clip(os.path.join(a.videos, r['file']), stride=a.stride)
        fr = res['frames']
        for f in fr:
            f['rule_pos'] = rule_frame(f)
            frames_out.append({'file': r['file'], **f})
        c = {'file': r['file'], 'label': int(r['label']), 'group': r['group'], 'evidence': r['evidence'],
             'source': 'edus2' if r['file'].startswith('edus2') else 'FASH', 'n_frames': len(fr),
             **D.clip_features(fr), 'rule_score': float(np.mean([f['rule_pos'] for f in fr]))}
        clips.append(c)
        print(f"{r['file'][:40]:40s} label={c['label']} interior={c['interior_rate']:.2f} rule={c['rule_score']:.2f}",
              flush=True)

    y = np.array([c['label'] for c in clips])
    X = np.array([[c[f] for f in CLIP_FEATS] for c in clips], dtype=float)  # NaN kept; imputed inside folds
    src = np.array([c['source'] for c in clips])
    out = {'n_clips': len(clips), 'n_pos': int(y.sum()), 'rule': RULE, 'params': D.PARAMS, 'features': CLIP_FEATS}

    # training-free rule
    s_rule = np.array([c['rule_score'] for c in clips])
    out['rule_auc'] = auc_ci(y, s_rule)

    # LOCO logistic regression (threshold chosen inside each training fold)
    p_loco, pred_loco = np.zeros(len(y)), np.zeros(len(y), dtype=int)
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        p, _, _ = fit_predict(X[tr], y[tr], X[i:i + 1])
        ptr = np.zeros(tr.sum())
        # inner LOCO on the training fold for an unbiased threshold
        idx = np.where(tr)[0]
        for k, j in enumerate(idx):
            tr2 = tr.copy(); tr2[j] = False
            ptr[k] = fit_predict(X[tr2], y[tr2], X[j:j + 1])[0][0]
        thr = youden_threshold(y[tr], ptr)
        p_loco[i] = p[0]
        pred_loco[i] = int(p[0] >= thr)
    out['logreg_loco_auc'] = auc_ci(y, p_loco)
    out['logreg_loco_confusion'] = confusion(y, pred_loco)

    # rule with LOCO threshold
    pred_rule = np.zeros(len(y), dtype=int)
    rule_thr = []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        t_i = youden_threshold(y[tr], s_rule[tr])
        rule_thr.append(float(t_i))
        pred_rule[i] = int(s_rule[i] >= t_i)
    out['rule_loco_confusion'] = confusion(y, pred_rule)
    out['rule_loco_thresholds'] = rule_thr

    # cross-source
    xs = {}
    for train_src, test_src in [('edus2', 'FASH'), ('FASH', 'edus2')]:
        tr, te = src == train_src, src == test_src
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            continue
        p, _, _ = fit_predict(X[tr], y[tr], X[te])
        xs[f'{train_src}->{test_src}'] = {'auc': float(roc_auc_score(y[te], p)), 'n_test': int(te.sum()),
                                          'rule_auc_on_test': float(roc_auc_score(y[te], s_rule[te]))}
    out['cross_source'] = xs

    # full-data model for interpretation
    _, m, sc = fit_predict(X, y, X)
    out['coefficients'] = dict(zip(CLIP_FEATS, map(float, m[-1].coef_[0])))
    ok = ~np.isnan(X).any(axis=1)  # single-feature AUCs on clips where the feature is defined
    out['feature_auc'] = {f: float(roc_auc_score(y[~np.isnan(X[:, k])], X[~np.isnan(X[:, k]), k]))
                          for k, f in enumerate(CLIP_FEATS)}
    out['feature_auc_ci'] = {f: auc_ci(y[~np.isnan(X[:, k])], X[~np.isnan(X[:, k]), k]) for k, f in enumerate(CLIP_FEATS)}
    out['feature_auc_n_clips'] = int(ok.sum())

    # by view group: pelvic views (bladder nearby) vs upper-abdominal and organ views
    views = [r['view'] for r in rows]
    pel = np.array([r['group'] == 'pelvic' for r in rows])
    out['by_view'] = {}
    for name, sel in [('upper_and_organ', ~pel), ('pelvic', pel)]:
        if len(set(y[sel])) == 2:
            out['by_view'][name] = {'n': int(sel.sum()), 'n_pos': int(y[sel].sum()),
                                    'rule_auc': auc_ci(y[sel], s_rule[sel]),
                                    'rule_loco_confusion': confusion(y[sel], pred_rule[sel])}

    # subgroup: positives vs plain negatives vs hard negatives (rule score and LOCO prob)
    for c, p in zip(clips, p_loco):
        c['logreg_loco_p'] = float(p)
    out['by_group'] = {}
    for g in ['upper_abdominal', 'pelvic', 'organ']:
        for lab in [0, 1]:
            v = [c for c in clips if c['group'] == g and c['label'] == lab]
            if v:
                out['by_group'][f'{g}_label{lab}'] = {
                    'n': len(v), 'rule_score_mean': float(np.mean([c['rule_score'] for c in v])),
                    'logreg_p_mean': float(np.mean([c['logreg_loco_p'] for c in v]))}

    with open(os.path.join(a.out, 'results.json'), 'w') as f:
        json.dump(out, f, indent=2)
    keys = list(clips[0].keys())
    with open(os.path.join(a.out, 'clips.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(clips)
    fk = list(frames_out[0].keys())
    with open(os.path.join(a.out, 'frames.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fk); w.writeheader(); w.writerows(frames_out)
    print(json.dumps({k: out[k] for k in ['rule_auc', 'logreg_loco_auc', 'logreg_loco_confusion',
                                          'rule_loco_confusion', 'cross_source']}, indent=2))
    print('by view:', json.dumps(out['by_view'], indent=1))
    print('feature AUC:', {k: round(v, 2) for k, v in out['feature_auc'].items()})


if __name__ == '__main__':
    main()
