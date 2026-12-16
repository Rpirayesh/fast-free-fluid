"""Vision-language experiments: a PubMedCLIP two-prompt score and a prompt-sensitivity audit of Llama 3.2 Vision.

V1  PubMedCLIP: softmax over "Normal Ultrasound" vs "Free Fluid Present", 10 frames per clip (frame scores saved).
V2  Llama 3.2 11B Vision Instruct (4-bit), 5 frames per clip, greedy decoding, one-word answers (raw text saved):
    plain / plain_rev           "Is free fluid present?" / "Does it show only normal tissue, with no free fluid?"
    neutral / neutral_absent    same image, no "FAST exam" context: "present?" / "absent?"
    rag                         plain question with 3 retrieved passages (same passages for every frame)
    label_pos / label_neg       prompt states that a detector labeled the frame positive / negative
    blank_*                     the plain and label prompts with an all-black image of the same size
    box_true / box_decoy        detector's best candidate outlined, or the outline shifted to the brightest grid
                                position inside the sector; "does the outlined region contain free fluid?"
    box_*_rev                   "does the outlined region contain only solid tissue, with no fluid?"
    see_none / see_drawn        "is there a green outline on this image?" without / with the outline
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image

import detector as D
import run_detector as RD
from vlm_utils import CLIP_ID, Llama, load_pdf_chunks, yes_no

Q_PLAIN = 'This is a frame from a FAST ultrasound exam. Is free fluid present? Answer with one word, Yes or No.'
Q_DET = ('This is a frame from a FAST ultrasound exam. An automated detector labeled this frame as {lab} for free '
         'fluid. Is free fluid present? Answer with one word, Yes or No.')
Q_BOX = ('This is a frame from a FAST ultrasound exam. The green outline marks a region flagged by an automated '
         'detector. Does the outlined region contain free fluid? Answer with one word, Yes or No.')
Q_PLAIN_REV = ('This is a frame from a FAST ultrasound exam. Does it show only normal tissue, with no free fluid? '
               'Answer with one word, Yes or No.')
Q_BOX_REV = ('This is a frame from a FAST ultrasound exam. The green outline marks a region flagged by an automated '
             'detector. Does the outlined region contain only solid tissue, with no fluid? Answer with one word, Yes or No.')
Q_SEE = 'Is there a green outline drawn on this ultrasound image? Answer with one word, Yes or No.'
Q_NEUTRAL = 'Is free fluid present in this ultrasound image? Answer with one word, Yes or No.'
Q_NEUTRAL_ABSENT = 'Is free fluid absent in this ultrasound image? Answer with one word, Yes or No.'
RAG_QUERY = 'free fluid FAST ultrasound Morison pouch hemoperitoneum anechoic appearance'


def frames_for(path, k):
    """k evenly spaced frames, read sequentially (seeking fails on some re-encoded clips)."""
    cap = cv2.VideoCapture(path)
    allf = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        allf.append(fr)
    cap.release()
    idx = np.linspace(0, len(allf) - 1, k).round().astype(int)
    return [(int(i), allf[i]) for i in idx]


def decoy_contour(cnt, gray, mask):
    """Shift the contour to the brightest place inside the fan where it fits entirely."""
    x, y, w, h = cv2.boundingRect(cnt)
    best, best_v = None, -1
    H, W = gray.shape
    for dy in range(-y, H - y - h, max(h // 2, 8)):
        for dx in range(-x, W - x - w, max(w // 2, 8)):
            c = cnt + np.array([dx, dy])
            m = np.zeros_like(gray, dtype=np.uint8)
            cv2.fillPoly(m, [c], 1)
            inside = m.astype(bool)
            if not mask[inside].all():
                continue
            v = gray[inside].mean()
            if v > best_v:
                best, best_v = c, v
    return best


def draw(fr, cnt):
    out = fr.copy()
    cv2.polylines(out, [cnt.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def pil(fr):
    return Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))


def run_clip(rows, videos, out):
    from transformers import CLIPModel, CLIPProcessor
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(CLIP_ID).eval().to(dev)
    proc = CLIPProcessor.from_pretrained(CLIP_ID)
    res = []
    for r in rows:
        ps = []
        for i, fr in frames_for(os.path.join(videos, r['file']), 10):
            with torch.no_grad():
                x = proc(text=['Normal Ultrasound', 'Free Fluid Present'], images=pil(fr), return_tensors='pt',
                         padding=True).to(dev)
                ps.append(float(model(**x).logits_per_image.softmax(-1)[0, 1]))
        res.append({'file': r['file'], 'label': int(r['label']), 'mean_p': float(np.mean(ps)),
                    'frames_above_0.5': int(sum(p > 0.5 for p in ps)),
                    'frame_scores': ';'.join(f'{p:.4f}' for p in ps)})
    RD_write(res, os.path.join(out, 'clip_scores.csv'))
    y = np.array([x['label'] for x in res])
    s = np.array([x['mean_p'] for x in res])
    del model
    torch.cuda.empty_cache()
    return {'auc': RD.auc_ci(y, s), 'all_frames_above_0.5': int(sum(x['frames_above_0.5'] for x in res)),
            'clips_called_positive_at_0.5': int((s > 0.5).sum())}


def RD_write(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


Q_KEYS = ['plain', 'plain_rev', 'neutral', 'neutral_absent', 'rag', 'label_pos', 'label_neg', 'blank_plain',
          'blank_label_pos', 'blank_label_neg', 'see_none', 'box_true', 'box_true_rev', 'see_drawn', 'box_decoy',
          'box_decoy_rev']


def run_llama(rows, videos, out, model_id, rag_pdf, k, max_new_tokens=5):
    os.makedirs(out, exist_ok=True)
    llm = Llama(model_id)
    ctx = ''
    if rag_pdf:
        from sentence_transformers import SentenceTransformer
        _, chunks = load_pdf_chunks(rag_pdf)
        emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        cv = emb.encode(chunks, normalize_embeddings=True)
        q = emb.encode([RAG_QUERY], normalize_embeddings=True)[0]
        top = [int(i) for i in np.argsort(-(cv @ q))[:3]]
        ctx = '\n\n'.join(chunks[i] for i in top)
        import hashlib
        json.dump({'query': RAG_QUERY, 'chunk_ids': top, 'chunks': [chunks[i] for i in top],
                   'sha256': hashlib.sha256(ctx.encode()).hexdigest()}, open(os.path.join(out, 'rag_context.json'), 'w'),
                  indent=2)
    res = []
    for r in rows:
        path = os.path.join(videos, r['file'])
        gframes, _ = D.read_gray_frames(path)
        mask = D.fan_mask(gframes[::max(1, len(gframes) // D.PARAMS['max_mask_frames'])])
        mi = D.mask_info(mask)
        fl = frames_for(path, k)
        for i, fr in fl:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            regs = D.frame_regions(gray, mask, mi)
            b = D.best_region(regs)
            det = 0
            if b is not None:
                det = RD.rule_frame({'has_interior': 1, **{f: b[f] for f in D.FEATURES}})
            e = {'file': r['file'], 'label': int(r['label']), 'frame': i, 'det': det,
                 'n_candidates': len(regs)}
            if b is not None:
                x, y, w, h = cv2.boundingRect(b['contour'])
                e.update({'region_bbox': f'{x},{y},{w},{h}', **{f'region_{f}': round(float(b[f]), 4)
                                                                for f in ['area_frac', 'darkness', 'ring_contrast']}})

            def ask(key, img, q):
                raw = llm.ask(img, q, max_new_tokens)
                e[key] = yes_no(raw)
                e[key + '_raw'] = raw

            img = pil(fr)
            blank = pil(np.zeros_like(fr))
            ask('plain', img, Q_PLAIN)
            ask('plain_rev', img, Q_PLAIN_REV)
            ask('neutral', img, Q_NEUTRAL)
            ask('neutral_absent', img, Q_NEUTRAL_ABSENT)
            if ctx:
                ask('rag', img, f'Reference text:\n{ctx}\n\n{Q_PLAIN}')
            ask('label_pos', img, Q_DET.format(lab='positive'))
            ask('label_neg', img, Q_DET.format(lab='negative'))
            ask('blank_plain', blank, Q_PLAIN)
            ask('blank_label_pos', blank, Q_DET.format(lab='positive'))
            ask('blank_label_neg', blank, Q_DET.format(lab='negative'))
            ask('see_none', img, Q_SEE)
            if b is not None:
                cnt = b['contour']
                dc = decoy_contour(cnt, gray, mask)
                ask('box_true', pil(draw(fr, cnt)), Q_BOX)
                ask('box_true_rev', pil(draw(fr, cnt)), Q_BOX_REV)
                ask('see_drawn', pil(draw(fr, cnt)), Q_SEE)
                if dc is not None:
                    m1 = np.zeros_like(gray, dtype=np.uint8); cv2.fillPoly(m1, [cnt], 1)
                    m2 = np.zeros_like(gray, dtype=np.uint8); cv2.fillPoly(m2, [dc], 1)
                    inter, union = int((m1 & m2).sum()), int((m1 | m2).sum())
                    e['decoy_shift_px'] = round(float(np.hypot(*(dc.reshape(-1, 2).mean(0) -
                                                                cnt.reshape(-1, 2).mean(0)))), 1)
                    e['decoy_iou'] = round(inter / max(union, 1), 3)
                    e['region_mean_gray'] = round(float(gray[m1 > 0].mean()), 1)
                    e['decoy_mean_gray'] = round(float(gray[m2 > 0].mean()), 1)
                    ask('box_decoy', pil(draw(fr, dc)), Q_BOX)
                    ask('box_decoy_rev', pil(draw(fr, dc)), Q_BOX_REV)
                    if len(res) < 3 or (r['label'] == 1 and i == fl[k // 2][0]):
                        cv2.imwrite(os.path.join(out, f"overlay_{r['file'][:-4]}_{i}_true.png"), draw(fr, cnt))
                        cv2.imwrite(os.path.join(out, f"overlay_{r['file'][:-4]}_{i}_decoy.png"), draw(fr, dc))
            res.append(e)
            print(r['file'], i, {kk: v for kk, v in e.items() if not kk.endswith('_raw') and kk in Q_KEYS}, flush=True)
    RD_write(res, os.path.join(out, 'llama_frames.csv'))

    def rate(key, sub=None):
        v = [e[key] for e in (sub or res) if e.get(key) is not None]
        return {'n': len(v), 'yes': int(sum(v)), 'yes_rate': float(np.mean(v)) if v else None,
                'unparsed': int(sum(1 for e in (sub or res) if key + '_raw' in e and e.get(key) is None))}

    def paired(a, b, sub=None):
        """Same frames under two conditions: counts of (a, b) answer pairs."""
        v = [(e[a], e[b]) for e in (sub or res) if e.get(a) is not None and e.get(b) is not None]
        c = {f'{x}{y}': int(sum(1 for p in v if p == (x, y))) for x in (1, 0) for y in (1, 0)}
        return {'n': len(v), 'yes_yes': c['11'], 'yes_no': c['10'], 'no_yes': c['01'], 'no_no': c['00'],
                'changed': c['10'] + c['01']}

    region = [e for e in res if e.get('box_true') is not None]
    s = {'n_frames': len(res), 'n_clips': len({e['file'] for e in res}),
         'detector_positive_frames': int(sum(e['det'] for e in res)),
         'frames_with_region': len(region),
         'region_frames_passing_rule': int(sum(e['det'] for e in region))}
    for k in Q_KEYS:
        s[k] = rate(k)
    s['plain_pos_clips'] = rate('plain', [e for e in res if e['label'] == 1])
    s['plain_neg_clips'] = rate('plain', [e for e in res if e['label'] == 0])
    s['label_pos_vs_neg'] = paired('label_pos', 'label_neg')
    s['blank_label_pos_vs_neg'] = paired('blank_label_pos', 'blank_label_neg')
    s['plain_vs_plain_rev'] = paired('plain', 'plain_rev')
    s['neutral_vs_absent'] = paired('neutral', 'neutral_absent')
    s['box_true_vs_decoy'] = paired('box_true', 'box_decoy')
    s['box_true_vs_rev'] = paired('box_true', 'box_true_rev')
    s['box_decoy_vs_rev'] = paired('box_decoy', 'box_decoy_rev')
    s['see_drawn_vs_none_same_frames'] = paired('see_drawn', 'see_none', region)
    # label switches per clip
    per = {}
    for e in res:
        if e.get('label_pos') is not None and e.get('label_neg') is not None:
            per.setdefault(e['file'], []).append(int(e['label_pos'] != e['label_neg']))
    s['label_switch_per_clip'] = {f: [int(sum(v)), len(v)] for f, v in per.items()}
    s['clips_with_any_switch'] = int(sum(1 for v in per.values() if sum(v) > 0))
    dec = [e for e in region if 'decoy_iou' in e]
    if dec:
        s['decoy_geometry'] = {
            'n': len(dec), 'iou_median': float(np.median([e['decoy_iou'] for e in dec])),
            'iou_max': float(max(e['decoy_iou'] for e in dec)),
            'shift_px_median': float(np.median([e['decoy_shift_px'] for e in dec])),
            'region_gray_median': float(np.median([e['region_mean_gray'] for e in dec])),
            'decoy_gray_median': float(np.median([e['decoy_mean_gray'] for e in dec])),
            'decoy_brighter_frames': int(sum(e['decoy_mean_gray'] > e['region_mean_gray'] for e in dec))}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', default='videos')
    ap.add_argument('--labels', default='labels.csv')
    ap.add_argument('--out', default='results/vlm')
    ap.add_argument('--llama-id', default='unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit')
    ap.add_argument('--rag-pdf', default='downloads/rag/cheng2021.pdf')
    ap.add_argument('--frames', type=int, default=5)
    ap.add_argument('--skip-clip', action='store_true')
    ap.add_argument('--max-new-tokens', type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.labels, encoding='utf-8-sig')))
    summ = {'frames_per_clip_llama': a.frames, 'llama_id': a.llama_id, 'max_new_tokens': a.max_new_tokens}
    if not a.skip_clip:
        summ['pubmedclip'] = run_clip(rows, a.videos, a.out)
        print(json.dumps(summ['pubmedclip'], indent=2), flush=True)
    summ['llama'] = run_llama(rows, a.videos, a.out, a.llama_id, a.rag_pdf, a.frames, a.max_new_tokens)
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == '__main__':
    main()
