#!/usr/bin/env python3
"""Droplet outline tool (SEM image only). Images are 1280 x 960; coordinates are image pixels.

  drop.py view ID [--crop x0 y0 x1 y1] [--enhance]       the image (with the current outline, if any) -> PNG path
  drop.py sam ID --box x0 y0 x1 y1 [--pos x,y ...] [--neg x,y ...] [--dry]   outline from Segment Anything
  drop.py poly ID "x,y x,y x,y ..." [--dry]              outline given by hand
  drop.py list                                           which droplets have an outline
Every saved command replaces the outline of that droplet and prints a PNG showing it.
"""
import argparse
import fcntl
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
import cv2
import numpy as np

W = Path(__file__).resolve().parent
OUT = W / 'renders'
WEIGHTS = Path.home() / '.cache/droplet-sam/sam-vit-huge'


def img(i):
    im = cv2.imread(str(W / 'images' / f'{i}.jpg'), 0)
    assert im is not None and im.shape == (960, 1280), i
    return im


def ann(i):
    p = W / 'anns' / f'{i}.json'
    return json.loads(p.read_text()) if p.exists() else None


def render(i, poly=None, crop=None, enhance=False, tag='view'):
    im = img(i)
    if enhance:
        im = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)
    x0, y0, x1, y1 = [int(v) for v in crop] if crop else (0, 0, 1280, 960)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, 1280), min(y1, 960)
    scale = min(6.0, 1200 / (x1 - x0), 900 / (y1 - y0))
    c = cv2.cvtColor(cv2.resize(im[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    if poly is not None:
        q = np.round((np.asarray(poly, float) - [x0, y0]) * scale).astype(np.int32)
        cv2.polylines(c, [q], True, (0, 176, 255), 2 if scale < 2 else 1, cv2.LINE_AA)
    L, T = 50, 36
    can = np.full((c.shape[0] + T + 6, c.shape[1] + L + 6, 3), 245, np.uint8)
    can[T:T + c.shape[0], L:L + c.shape[1]] = c
    step = 100 if x1 - x0 > 600 else 50 if x1 - x0 > 250 else 20
    for x in range((x0 // step + 1) * step if x0 % step else x0, x1 + 1, step):
        px = L + int((x - x0) * scale)
        cv2.line(can, (px, T - 6), (px, T - 1), (0, 0, 0), 1)
        cv2.putText(can, str(x), (px - 12, T - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    for y in range((y0 // step + 1) * step if y0 % step else y0, y1 + 1, step):
        py = T + int((y - y0) * scale)
        cv2.line(can, (L - 6, py), (L - 1, py), (0, 0, 0), 1)
        cv2.putText(can, str(y), (4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    OUT.mkdir(exist_ok=True)
    path = OUT / f'{i}_{tag}.png'
    cv2.imwrite(str(path), can)
    return path


def describe(poly):
    p = np.asarray(poly, float)
    a = abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2
    return f'area {a:.0f} px, bbox {[int(v) for v in (*p.min(0), *p.max(0))]}, equivalent diameter {2 * np.sqrt(a / np.pi):.0f} px, {len(p)} points'


def segment(i, box, pos, neg):
    import torch
    import torch.nn.functional as F
    from transformers import SamModel, SamProcessor
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    lock = open(W / '.sam.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)                      # one model in memory at a time
    model = SamModel.from_pretrained(WEIGHTS).eval().to(dev)
    proc = SamProcessor.from_pretrained(WEIGHTS)
    rgb = np.repeat(img(i)[:, :, None], 3, 2)
    kw = {}
    if box:
        kw['input_boxes'] = [[box]]
    pts = [p for p in pos] + [p for p in neg]
    if pts:
        kw['input_points'] = [[pts]]
        kw['input_labels'] = [[[1] * len(pos) + [0] * len(neg)]]
    inp = proc(images=rgb, return_tensors='pt', **kw)
    with torch.no_grad():
        out = model(**{k: (v.float() if v.dtype == torch.float64 else v).to(dev) for k, v in inp.items()
                       if k not in ('original_sizes', 'reshaped_input_sizes')}, multimask_output=box is None)
    masks = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'], inp['reshaped_input_sizes'])[0][0]
    k = int(torch.argmax(out.iou_scores[0, 0]))
    m = masks[k].numpy().astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        sys.exit('no region found: change the box or the points')
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True)[:, 0, :]
    return [[float(x), float(y)] for x, y in c]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['view', 'sam', 'poly', 'list'])
    ap.add_argument('rest', nargs='*')
    ap.add_argument('--crop', nargs=4, type=float)
    ap.add_argument('--box', nargs=4, type=float)
    ap.add_argument('--pos', nargs='+')
    ap.add_argument('--neg', nargs='+')
    ap.add_argument('--enhance', action='store_true')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_intermixed_args()
    if a.cmd == 'list':
        for n in range(1, 51):
            i = f'D{n:02d}'
            x = ann(i)
            print(i, describe(x['poly']) + f' ({x["source"]})' if x else '-')
        return
    i = a.rest[0]
    if a.cmd == 'view':
        x = ann(i)
        print(render(i, x['poly'] if x else None, a.crop, a.enhance, 'view' + ('_crop' + '_'.join(str(int(v)) for v in a.crop) if a.crop else '')))
        return
    if a.cmd == 'poly':
        poly = [[min(max(float(v), 0), 1280 if k == 0 else 960) for k, v in enumerate(s.split(','))] for s in ' '.join(a.rest[1:]).split()]
        assert len(poly) >= 3
        source = 'hand polygon'
    else:
        assert a.box or a.pos, 'give --box or --pos'
        pt = lambda v: [[float(t) for t in s.split(',')] for s in v or []]
        poly = segment(i, a.box, pt(a.pos), pt(a.neg))
        source = f'sam box={a.box} pos={a.pos} neg={a.neg}'
    if not a.dry:
        p = W / 'anns' / f'{i}.json'
        tmp = p.with_suffix(f'.tmp{os.getpid()}')
        tmp.write_text(json.dumps(dict(id=i, poly=poly, source=source)))
        os.replace(tmp, p)
    print(describe(poly), '(preview)' if a.dry else '(saved)')
    print('view:', render(i, poly, None, a.enhance, 'dry' if a.dry else 'saved'))


if __name__ == '__main__':
    main()
