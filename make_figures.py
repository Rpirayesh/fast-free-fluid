"""Paper figures. Output: figures/."""
import csv
import json
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import detector as D
import baseline as rp

OUT = 'figures'
POS, NEG, HARD = '#c0392b', '#2e86c1', '#7f8c8d'
EDUS = 'edus2: Kulyk and Olszynski, CC BY-NC-SA 3.0'
FASH = 'FASH: Heller et al. 2012, CC BY 2.0'


def mid_frame(path, frac=0.5):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, fr = cap.read()
    cap.release()
    return fr


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def detector_overlay(path, frac=0.5):
    frames, _ = D.read_gray_frames(path)
    mask = D.fan_mask(frames[::max(1, len(frames) // D.PARAMS['max_mask_frames'])])
    mi = D.mask_info(mask)
    fr = mid_frame(path, frac)
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    regs = D.frame_regions(g, mask, mi)
    b = D.best_region(regs)
    vis = fr.copy()
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (255, 200, 0), 1, cv2.LINE_AA)
    for r in regs:
        cv2.polylines(vis, [r['contour']], True, (0, 165, 255), 1, cv2.LINE_AA)
    if b is not None:
        cv2.polylines(vis, [b['contour']], True, (0, 255, 0), 2, cv2.LINE_AA)
    return fr, vis, len(regs), b


def conventional(fr, mode):
    rp.CFG['contours'] = mode
    _, _, geo = rp.process_frame(fr, keep_geometry=True)
    vis = fr.copy()
    npos = 0
    for c, g, s, lab in geo:
        col = (0, 255, 0) if lab == 'positive' else (0, 200, 255)
        npos += lab == 'positive'
        cv2.drawContours(vis, [c], -1, col, 2 if lab == 'positive' else 1, cv2.LINE_AA)
    return vis, len(geo), npos


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis('off')
    boxes = [('Clip\n(all frames)', 0.01), ('Fan mask\n(temporal std,\nconvex hull)', 0.175),
             ('Dark candidates\n(< 0.45 x fan\nmedian)', 0.34), ('Region features\n(11, physical)', 0.505),
             ('Selected candidate\nper frame', 0.67), ('Frame rule ->\nclip score\n(share of frames)', 0.835)]
    for t, x in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.55), 0.135, 0.33, boxstyle='round,pad=0.01', fc='#eef2f5', ec='#5b6770'))
        ax.text(x + 0.0675, 0.715, t, ha='center', va='center', fontsize=8)
    for (_, x1), (_, x2) in zip(boxes[:-1], boxes[1:]):
        ax.annotate('', xy=(x2 - 0.005, 0.715), xytext=(x1 + 0.14, 0.715), arrowprops=dict(arrowstyle='->', color='#333'))
    ax.add_patch(FancyBboxPatch((0.49, 0.06), 0.43, 0.3, boxstyle='round,pad=0.01', fc='#fdf2e9', ec='#b9770e'))
    ax.text(0.705, 0.21, 'Prompt tests of a vision-language model on the same frames:\n'
            'positive vs negative detector statement; candidate vs shifted outline;\n'
            'outline drawn vs not drawn ("is there a green outline?")', ha='center', va='center', fontsize=8)
    ax.annotate('', xy=(0.737, 0.37), xytext=(0.737, 0.54), arrowprops=dict(arrowstyle='->', color='#b9770e'))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig1_pipeline.png', dpi=200)
    plt.close(fig)


def fig_extraction():
    cases = [('videos/edus2_FAST_RUQ_positive_abdominal_fluid_.mp4', 'edus2 RUQ, free fluid', EDUS),
             ('videos/fash_S8.mp4', 'FASH pelvis, ascites', FASH)]
    fig, ax = plt.subplots(2, 4, figsize=(14, 6.4))
    info = {}
    for k, (p, name, cr) in enumerate(cases):
        fr, vis, nreg, b = detector_overlay(p, 0.5)
        ve, ne, pe = conventional(fr, 'external')
        vc, nc, pc = conventional(fr, 'ccomp')
        ax[k, 0].imshow(rgb(fr)); ax[k, 0].set_title(f'(a) {name}', fontsize=9)
        ax[k, 1].imshow(rgb(ve)); ax[k, 1].set_title(f'(b) contours, RETR_EXTERNAL: {ne} region', fontsize=9)
        ax[k, 2].imshow(rgb(vc)); ax[k, 2].set_title(f'(c) contours, RETR_CCOMP: {nc} regions, {pc} rule-pos.', fontsize=9)
        ax[k, 3].imshow(rgb(vis)); ax[k, 3].set_title(f'(d) fan mask: {nreg} candidates, best in green', fontsize=9)
        info[name] = {'external': ne, 'ccomp': nc, 'ccomp_pos': pc, 'candidates': nreg}
        for a in ax[k]:
            a.axis('off')
    fig.text(0.5, 0.01, f'Clips: {EDUS}; {FASH}.', ha='center', fontsize=7, color='#555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f'{OUT}/fig2_extraction.png', dpi=200)
    plt.close(fig)
    return info


def fig_scores():
    c = list(csv.DictReader(open('results/detector/clips.csv')))
    order = {'upper_abdominal': 0, 'pelvic': 1, 'organ': 2}
    c.sort(key=lambda r: (order[r['group']], -int(r['label'])))
    names = [r['file'].replace('edus2_', '').replace('.mp4', '').replace('fash_', 'FASH_').strip('_').replace('_', ' ') for r in c]
    v = [float(r['rule_score']) for r in c]
    col = [POS if r['label'] == '1' else (HARD if r['group'] == 'organ' else NEG) for r in c]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    y = np.arange(len(c))
    ax.barh(y, v, color=col)
    for k, x in enumerate(v):
        ax.text(x + 0.01, k, f'{x:.2f}', va='center', fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7); ax.invert_yaxis()
    gb = [i for i in range(1, len(c)) if c[i]['group'] != c[i - 1]['group']]
    for g in gb:
        ax.axhline(g - 0.5, color='#999', lw=0.6)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('detector score: share of frames with a large, anechoic, tissue-bounded region')
    ax.set_title('Red: free fluid. Blue: no free fluid. Grey: organ views (no free fluid inferred).\n'
                 'Groups, top to bottom: upper abdominal (RUQ, LUQ), pelvic, other organ views (labels inferred)', fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig3_scores.png', dpi=200)
    plt.close(fig)


def fig_failures():
    cases = [('videos/edus2_NDIUP_External_Transverse.mp4', 'no free fluid: bladder selected', EDUS),
             ('videos/fash_S3.mp4', 'no free fluid: hypoechoic lymph nodes', FASH),
             ('videos/fash_S5.mp4', 'free fluid missed: thin stripe, low gain', FASH)]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, (p, t, cr) in zip(ax, cases):
        _, vis, n, b = detector_overlay(p, 0.5)
        a.imshow(rgb(vis)); a.set_title(t, fontsize=9); a.axis('off')
    fig.text(0.5, 0.01, f'Clips: {EDUS}; {FASH}.', ha='center', fontsize=7, color='#555')
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(f'{OUT}/fig4_failures.png', dpi=200)
    plt.close(fig)


def fig_features():
    r = json.load(open('results/detector/results.json'))
    fa = r['feature_auc_ci']
    names = list(fa.keys())
    a = np.array([fa[n]['auc'] for n in names])
    lo = np.array([fa[n]['ci95'][0] for n in names])
    hi = np.array([fa[n]['ci95'][1] for n in names])
    o = np.argsort(a)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    y = np.arange(len(names))
    ax.errorbar(a[o], y, xerr=[a[o] - lo[o], hi[o] - a[o]], fmt='o', color='#5b6770', ecolor='#aab', capsize=2)
    ax.axvline(0.5, color='#333', lw=0.8, ls='--')
    ax.set_yticks(y); ax.set_yticklabels([names[i] for i in o], fontsize=8)
    ax.set_xlabel('clip-level AUC of the raw feature, 95% bootstrap CI\n(> 0.5: higher in free fluid clips; < 0.5: lower)')
    ax.set_xlim(0, 1)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig5_features.png', dpi=200)
    plt.close(fig)


def fig_audit():
    p = 'results/analysis.json'
    if not os.path.exists(p):
        return
    v = json.load(open(p))['vlm']
    sm = json.load(open('results/vlm/summary.json'))['llama']
    n, o = v['n_frames'], v['same_frames_outline']
    m = o['n']
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={'width_ratios': [1, 1]})
    a = [('no detector statement', round(sm['plain']['yes_rate'] * n), n),
         ('detector said "positive"', v['yes_given_positive_label'], n),
         ('detector said "negative"', v['yes_given_negative_label'], n)]
    yc = v.get('controls', {}).get('yes_counts')
    if yc:
        a += [('neutral wording (no FAST context)', *yc['neutral']),
              ('black image, detector said "positive"', *yc['blank_label_pos'])]
    b = [('"green outline?" (drawn)', o['green_reported_drawn'], m),
         ('"green outline?" (not drawn)', o['green_reported_not_drawn'], m),
         ('"fluid in outline?" (candidate)', o['box_true_yes'], m),
         ('"fluid in outline?" (shifted)', o['box_decoy_yes'], m)]
    for axx, items, t, xl in [(ax[0], a, f'(a) Free fluid present? Same {n} frames', 'share answering "Yes"'),
                              (ax[1], b, f'(b) Same {m} frames with a candidate region', 'share answering "Yes"')]:
        y = np.arange(len(items))
        axx.barh(y, [k / d for _, k, d in items], color='#5b6770')
        for k, (_, c, d) in enumerate(items):
            axx.text(c / d + 0.01, k, f'{c}/{d}', va='center', fontsize=8)
        axx.set_yticks(y); axx.set_yticklabels([x for x, _, _ in items], fontsize=8); axx.invert_yaxis()
        axx.set_xlim(0, 1.2); axx.set_xlabel(xl, fontsize=8); axx.set_title(t, fontsize=9)
        axx.spines[['top', 'right']].set_visible(False)
    ax[1].axhline(1.5, color='#bbb', lw=0.6)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig6_audit.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig_pipeline()
    info = fig_extraction()
    fig_scores()
    fig_failures()
    if 'feature_auc_ci' in json.load(open('results/detector/results.json')):
        fig_features()
    fig_audit()
    json.dump(info, open(f'{OUT}/extraction_info.json', 'w'), indent=2)
    print(info)
