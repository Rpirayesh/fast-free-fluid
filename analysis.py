"""Secondary analyses from the saved outputs (no GPU; videos only for the decoy geometry).

Writes results/analysis.json:
  subsets           detector AUC in post hoc subsets (case mix), a label-only shortcut and a frame-rate check
  paired_auc_diff   sector rule minus other clip scores, paired file bootstrap
  baseline_frames   rule- and SVM-positive frame counts of the contour baseline, E1 recovery of rule positives
  logreg_pairs      logistic regression with one positive and one negative clip held out together
  vlm               paired label switch, same-frame outline control, per-clip bootstrap, source subgroups
  decoy             displacement, overlap and brightness of the shifted outline
  pubmedclip        AUC for source and within-source AUCs
"""
import csv
import json
import os

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

import detector as D
import run_detector as RD
import vlm_audit as V

R = 'results'


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else None


def boot_diff(y, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, a, b))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {'diff': float(roc_auc_score(y, a) - roc_auc_score(y, b)), 'ci95': [float(lo), float(hi)]}


def main():
    labels = {r['file']: r for r in csv.DictReader(open('labels.csv'))}
    clips = list(csv.DictReader(open(f'{R}/detector/clips.csv')))
    files = [c['file'] for c in clips]
    y = np.array([int(c['label']) for c in clips])
    s_rule = np.array([float(c['rule_score']) for c in clips])
    grp = np.array([labels[f]['group'] for f in files])
    ev = np.array([labels[f]['evidence'] for f in files])
    bc = json.load(open(f'{R}/baseline_ccomp/results.json'))
    out = {}

    # ---- subsets (post hoc)
    organ = grp == 'organ'
    pel = grp == 'pelvic'
    edus_fast = np.array([f.startswith('edus2_FAST') for f in files])
    explicit = ev != 'inferred_negative'
    sub = {}
    for name, sel in [('all', np.ones(len(y), bool)), ('excluding_organ_views', ~organ),
                      ('nonpelvic_including_organ', ~pel), ('nonpelvic_excluding_organ', ~pel & ~organ),
                      ('pelvic', pel), ('edus2_FAST_titled', edus_fast), ('explicit_labels_only', explicit)]:
        sub[name] = {'n_pos': int(y[sel].sum()), 'n_neg': int((1 - y[sel]).sum()), 'auc': auc(y[sel], s_rule[sel])}
    sub['shortcut_organ0_else1'] = {'auc': auc(y, (~organ).astype(float)),
                                    'note': 'score 0 for organ views, 1 otherwise; uses no pixels'}
    fps = {f: v['fps'] for f, v in bc['video_info'].items()}
    sub['edus2_FAST_titled_fps_auc'] = auc(y[edus_fast], [fps[f] for f in np.array(files)[edus_fast]])
    out['subsets'] = sub

    # ---- baseline frame counts and paired AUC differences
    tab = {e['file']: e for e in bc['E2_E3_leave_one_video_out']['table']}
    fr = np.array([tab[f]['frames'] for f in files], dtype=float)
    rule_frac = np.array([tab[f]['rule_positive_frames'] for f in files]) / fr
    svm_frac = np.array([tab[f]['svm_positive_frames'] for f in files]) / fr
    e1 = bc['E1_random_region_split']
    cm = e1['confusion_rows_rule_cols_svm']
    out['baseline_frames'] = {
        'frames': int(fr.sum()),
        'rule_positive_frames': int(sum(tab[f]['rule_positive_frames'] for f in files)),
        'svm_positive_frames': int(sum(tab[f]['svm_positive_frames'] for f in files)),
        'rule_frac_auc': auc(y, rule_frac), 'svm_frac_auc': auc(y, svm_frac),
        'E1_rule_pos_recovered': int(cm[1][1]), 'E1_rule_pos_total': int(cm[1][0] + cm[1][1]),
        'E1_rule_neg_kept': int(cm[0][0]), 'E1_rule_neg_total': int(cm[0][0] + cm[0][1])}
    clip_rows = {r['file']: r for r in csv.DictReader(open(f'{R}/vlm/clip_scores.csv'))}
    s_clip = np.array([float(clip_rows[f]['mean_p']) for f in files])
    out['paired_auc_diff'] = {'vs_ccomp_rule': boot_diff(y, s_rule, rule_frac),
                              'vs_ccomp_svm': boot_diff(y, s_rule, svm_frac),
                              'vs_pubmedclip': boot_diff(y, s_rule, s_clip),
                              'note': 'post hoc; 2000 file bootstrap draws, seed 0, fixed scores'}

    # ---- logistic regression, one positive and one negative held out together
    X = np.array([[float(c[f]) if c[f] not in ('', 'nan') else np.nan for f in RD.CLIP_FEATS] for c in clips])
    wins = []
    for i in np.where(y == 1)[0]:
        for j in np.where(y == 0)[0]:
            tr = np.ones(len(y), bool); tr[[i, j]] = False
            p = RD.fit_predict(X[tr], y[tr], X[[i, j]])[0]
            wins.append(1.0 if p[0] > p[1] else 0.5 if p[0] == p[1] else 0.0)
    out['logreg_pairs'] = {'n_pairs': len(wins), 'auc': float(np.mean(wins))}

    # ---- VLM paired analyses (first run export: det, det_true, det_flip)
    lf = list(csv.DictReader(open(f'{R}/vlm/llama_frames.csv')))

    def iv(x):
        return None if x in ('', None) else int(float(x))
    new_format = 'label_pos' in lf[0]
    pos, neg = [], []
    for e in lf:
        if new_format:
            pos.append(iv(e['label_pos'])); neg.append(iv(e['label_neg']))
        else:  # first run: det_true / det_flip relative to the detector's own call
            d, t, fl = iv(e['det']), iv(e['det_true']), iv(e['det_flip'])
            pos.append(t if d == 1 else fl)
            neg.append(fl if d == 1 else t)
    pos, neg = np.array(pos), np.array(neg)
    det = np.array([iv(e['det']) for e in lf])
    switch = (pos == 1) & (neg == 0)
    per = {}
    for e, sw in zip(lf, switch):
        per.setdefault(e['file'], []).append(int(sw))
    props = np.array([np.mean(v) for v in per.values()])
    rng = np.random.default_rng(42)
    bs = [np.mean(props[rng.integers(0, len(props), len(props))]) for _ in range(50000)]
    src = np.array(['FASH' if e['file'].startswith('fash') else 'edus2' for e in lf])
    flip_given = 1 - det
    flip_follow = np.where(det == 1, neg == 0, pos == 1)
    region = [e for e in lf if e['box_true'] != '']
    out['vlm'] = {
        'n_frames': len(lf), 'n_clips': len(per),
        'yes_given_positive_label': int(pos.sum()), 'yes_given_negative_label': int(neg.sum()),
        'pairs_yes_to_no': int(switch.sum()), 'pairs_yes_yes': int(((pos == 1) & (neg == 1)).sum()),
        'pairs_no_to_yes': int(((pos == 0) & (neg == 1)).sum()), 'pairs_no_no': int(((pos == 0) & (neg == 0)).sum()),
        'clips_with_any_switch': int(sum(1 for v in per.values() if sum(v) > 0)),
        'switch_rate_clip_bootstrap_ci95': [float(x) for x in np.percentile(bs, [2.5, 97.5])],
        'switch_by_source': {s: [int(switch[src == s].sum()), int((src == s).sum())] for s in ['edus2', 'FASH']},
        'by_detector_call': {str(k): {'frames': int((det == k).sum()), 'yes_if_told_pos': int(pos[det == k].sum()),
                                      'yes_if_told_neg': int(neg[det == k].sum())} for k in (0, 1)},
        'flipped_label_follows': int(flip_follow.sum()),
        'flipped_label_says_positive': int((flip_given == 1).sum()),
        'always_yes_would_follow_flipped': int((flip_given == 1).sum()),
        'same_frames_outline': {
            'n': len(region), 'n_clips': len({e['file'] for e in region}),
            'green_reported_drawn': int(sum(iv(e['see_drawn']) for e in region)),
            'green_reported_not_drawn': int(sum(iv(e['see_none']) for e in region)),
            'box_true_yes': int(sum(iv(e['box_true']) for e in region)),
            'box_decoy_yes': int(sum(iv(e['box_decoy']) for e in region)),
            'region_frames_passing_rule': int(sum(iv(e['det']) for e in region))},
    }

    if new_format:
        def pair(a, b, rows=lf):
            x = [(iv(e[a]), iv(e[b])) for e in rows if e.get(a, '') != '' and e.get(b, '') != '']
            return {'n': len(x), 'yes_yes': sum(p == (1, 1) for p in x), 'yes_no': sum(p == (1, 0) for p in x),
                    'no_yes': sum(p == (0, 1) for p in x), 'no_no': sum(p == (0, 0) for p in x)}
        keys = [k for k in lf[0] if k + '_raw' in lf[0]]
        out['vlm']['controls'] = {
            'yes_counts': {k: [int(sum(iv(e[k]) or 0 for e in lf if e.get(k, '') != '')),
                               int(sum(1 for e in lf if e.get(k, '') != ''))] for k in keys},
            'unparsed': {k: int(sum(1 for e in lf if e.get(k + '_raw', '') != '' and e.get(k, '') == ''))
                         for k in keys},
            'neutral_present_vs_absent': pair('neutral', 'neutral_absent'),
            'plain_vs_neutral': pair('plain', 'neutral'),
            'blank_label_pos_vs_neg': pair('blank_label_pos', 'blank_label_neg'),
            'image_vs_blank_plain': pair('plain', 'blank_plain'),
            'neutral_by_label': {str(l): [int(sum(iv(e['neutral']) for e in lf if int(e['label']) == l)),
                                          int(sum(1 for e in lf if int(e['label']) == l))] for l in (0, 1)},
            'neutral_clip_auc': RD.auc_ci(*zip(*[(int(next(e['label'] for e in lf if e['file'] == f)),
                                                  np.mean([iv(e['neutral']) for e in lf if e['file'] == f]))
                                                 for f in sorted({e['file'] for e in lf})])),
            'raw_answer_examples': sorted({e[k + '_raw'] for e in lf for k in keys if e.get(k + '_raw')})[:40]}

    # ---- decoy geometry (recomputed deterministically on the same frames)
    geo = []
    for f in sorted({e['file'] for e in region}):
        gframes, _ = D.read_gray_frames(os.path.join('videos', f))
        mask = D.fan_mask(gframes[::max(1, len(gframes) // D.PARAMS['max_mask_frames'])])
        mi = D.mask_info(mask)
        want = {int(e['frame']) for e in region if e['file'] == f}
        for i, frm in V.frames_for(os.path.join('videos', f), 5):
            if i not in want:
                continue
            g = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            b = D.best_region(D.frame_regions(g, mask, mi))
            dc = V.decoy_contour(b['contour'], g, mask)
            m1 = np.zeros_like(g, np.uint8); cv2.fillPoly(m1, [b['contour']], 1)
            m2 = np.zeros_like(g, np.uint8); cv2.fillPoly(m2, [dc], 1)
            geo.append({'iou': (m1 & m2).sum() / max((m1 | m2).sum(), 1),
                        'shift': float(np.hypot(*(dc.reshape(-1, 2).mean(0) - b['contour'].reshape(-1, 2).mean(0)))),
                        'g1': float(g[m1 > 0].mean()), 'g2': float(g[m2 > 0].mean())})
    out['decoy'] = {'n': len(geo), 'iou_max': float(max(x['iou'] for x in geo)),
                    'frames_with_overlap': int(sum(x['iou'] > 0 for x in geo)),
                    'shift_px_median': float(np.median([x['shift'] for x in geo])),
                    'shift_px_min': float(min(x['shift'] for x in geo)),
                    'region_gray_median': float(np.median([x['g1'] for x in geo])),
                    'decoy_gray_median': float(np.median([x['g2'] for x in geo])),
                    'decoy_brighter': int(sum(x['g2'] > x['g1'] for x in geo))}

    # ---- PubMedCLIP and source
    is_fash = np.array([f.startswith('fash') for f in files])
    out['pubmedclip'] = {'auc_label': auc(y, s_clip), 'auc_source_fash': auc(is_fash.astype(int), s_clip),
                         'fash_range': [float(s_clip[is_fash].min()), float(s_clip[is_fash].max())],
                         'edus2_range': [float(s_clip[~is_fash].min()), float(s_clip[~is_fash].max())],
                         'auc_within_edus2': auc(y[~is_fash], s_clip[~is_fash]),
                         'auc_within_fash': auc(y[is_fash], s_clip[is_fash])}
    json.dump(out, open(f'{R}/analysis.json', 'w'), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
