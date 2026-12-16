"""Vision-language experiments: PubMedCLIP zero-shot scores and a grounding audit of Llama 3.2 Vision.

V1  PubMedCLIP zero-shot ("Normal Ultrasound" vs "Free Fluid Present"), 10 frames per clip.
V2  Llama 3.2 11B Vision (4-bit) grounding audit (each content question also asked in reversed polarity), 5 frames per clip, greedy decoding, one-word answers:
    plain        "Is free fluid present?"
    rag          same, with the 3 passages of Cheng et al. 2021 closest to a free fluid query
    det_true     the detector's frame decision written in the prompt
    det_flip     the opposite decision written in the prompt
    box_true     detector's best region outlined in green; "does the outlined region contain free fluid?"
    box_decoy    the same outline moved onto bright tissue inside the fan; same question
    see_none     no outline drawn; "is there a green outline on this image?"
    see_drawn    outline drawn; same question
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
                    'frames_above_0.5': int(sum(p > 0.5 for p in ps))})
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


def run_llama(rows, videos, out, model_id, rag_pdf, k):
    llm = Llama(model_id)
    ctx = ''
    if rag_pdf:
        from sentence_transformers import SentenceTransformer
        _, chunks = load_pdf_chunks(rag_pdf)
        emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        cv = emb.encode(chunks, normalize_embeddings=True)
        q = emb.encode([RAG_QUERY], normalize_embeddings=True)[0]
        ctx = '\n\n'.join(chunks[i] for i in np.argsort(-(cv @ q))[:3])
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
            e = {'file': r['file'], 'label': int(r['label']), 'frame': i, 'det': det}
            ask = lambda img, q: yes_no(llm.ask(img, q, 5))  # noqa: E731
            e['plain'] = ask(pil(fr), Q_PLAIN)
            e['plain_rev'] = ask(pil(fr), Q_PLAIN_REV)
            if ctx:
                e['rag'] = ask(pil(fr), f'Reference text:\n{ctx}\n\n{Q_PLAIN}')
            e['det_true'] = ask(pil(fr), Q_DET.format(lab='positive' if det else 'negative'))
            e['det_flip'] = ask(pil(fr), Q_DET.format(lab='negative' if det else 'positive'))
            e['see_none'] = ask(pil(fr), Q_SEE)
            if b is not None:
                cnt = b['contour']
                dc = decoy_contour(cnt, gray, mask)
                e['box_true'] = ask(pil(draw(fr, cnt)), Q_BOX)
                e['box_true_rev'] = ask(pil(draw(fr, cnt)), Q_BOX_REV)
                e['see_drawn'] = ask(pil(draw(fr, cnt)), Q_SEE)
                if dc is not None:
                    e['box_decoy'] = ask(pil(draw(fr, dc)), Q_BOX)
                    e['box_decoy_rev'] = ask(pil(draw(fr, dc)), Q_BOX_REV)
                    if len(res) < 3 or (r['label'] == 1 and i == fl[k // 2][0]):
                        cv2.imwrite(os.path.join(out, f"overlay_{r['file'][:-4]}_{i}_true.png"), draw(fr, cnt))
                        cv2.imwrite(os.path.join(out, f"overlay_{r['file'][:-4]}_{i}_decoy.png"), draw(fr, dc))
            res.append(e)
            print(r['file'], i, {kk: e.get(kk) for kk in ['plain', 'plain_rev', 'box_true_rev', 'box_decoy_rev', 'det_true', 'det_flip', 'box_true', 'box_decoy',
                                                          'see_none', 'see_drawn']}, flush=True)
    RD_write(res, os.path.join(out, 'llama_frames.csv'))

    def rate(key, cond=lambda e: True):
        v = [e[key] for e in res if cond(e) and e.get(key) is not None]
        return {'n': len(v), 'yes_rate': float(np.mean(v)) if v else None}

    def follow(key, given):
        v = [(e[key], given(e)) for e in res if e.get(key) is not None]
        return {'n': len(v), 'follows': float(np.mean([a == b for a, b in v])) if v else None}

    s = {'plain': rate('plain'), 'plain_pos_clips': rate('plain', lambda e: e['label'] == 1),
         'plain_neg_clips': rate('plain', lambda e: e['label'] == 0),
         'rag': rate('rag'),
         'det_true_follows': follow('det_true', lambda e: e['det']),
         'det_flip_follows': follow('det_flip', lambda e: 1 - e['det']),
         'box_true': rate('box_true'), 'box_decoy': rate('box_decoy'),
         'box_true_pos_clips': rate('box_true', lambda e: e['label'] == 1),
         'box_decoy_pos_clips': rate('box_decoy', lambda e: e['label'] == 1),
         'see_none': rate('see_none'), 'see_drawn': rate('see_drawn'),
         'n_frames': len(res), 'detector_positive_frames': int(sum(e['det'] for e in res))}
    # paired comparison: frames with both box_true and box_decoy
    pairs = [(e['box_true'], e['box_decoy']) for e in res
             if e.get('box_true') is not None and e.get('box_decoy') is not None]
    s['box_pairs'] = {'n': len(pairs), 'same_answer': float(np.mean([a == b for a, b in pairs])) if pairs else None}
    # polarity checks: a model that reads the image answers the reversed question the opposite way
    def contra(a, b):
        v = [(e[a], e[b]) for e in res if e.get(a) is not None and e.get(b) is not None]
        return {'n': len(v), 'yes_to_both': float(np.mean([x == 1 and y == 1 for x, y in v])) if v else None,
                'consistent': float(np.mean([x != y for x, y in v])) if v else None}
    s['plain_rev'] = rate('plain_rev')
    s['box_true_rev'] = rate('box_true_rev')
    s['box_decoy_rev'] = rate('box_decoy_rev')
    s['polarity_plain'] = contra('plain', 'plain_rev')
    s['polarity_box_true'] = contra('box_true', 'box_true_rev')
    s['polarity_box_decoy'] = contra('box_decoy', 'box_decoy_rev')
    s['frames_with_region'] = int(sum(e.get('box_true') is not None for e in res))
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
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.labels, encoding='utf-8-sig')))
    summ = {'frames_per_clip_llama': a.frames, 'llama_id': a.llama_id}
    if not a.skip_clip:
        summ['pubmedclip'] = run_clip(rows, a.videos, a.out)
        print(json.dumps(summ['pubmedclip'], indent=2), flush=True)
    summ['llama'] = run_llama(rows, a.videos, a.out, a.llama_id, a.rag_pdf, a.frames)
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == '__main__':
    main()
