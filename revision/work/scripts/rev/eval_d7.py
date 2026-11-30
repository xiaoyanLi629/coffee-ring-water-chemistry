#!/usr/bin/env python
"""D7 (protocol revisions 7-10): droplet outlines reviewed by the author against the model's droplet mask and the training mask.

usage (revision/work):  eval_d7.py REVIEW.json [--smoke D01]
Reference: author-reviewed outlines on the 1280x960 half-size SEM image (revision/droplet_manual/set/droplets.json maps D01.. to droplets).
Model mask: sigmoid(droplet head) > 0.5 of the single model main_recipe_s{0..4}, fold whose recipe test set holds the droplet,
IoU per droplet averaged over the five seeds (seed 0 listed separately). Training mask: e2e_targets_v2 'drop_hull'.
Masks are compared on the 1280x960 grid; boundary distance is the symmetric mean contour distance in native pixels (x2).
Writes results/rev_eval/d7.json and d7.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['COFFEE_PRECACHE'] = '/nonexistent'          # do not write image caches on this machine
import cv2
import numpy as np
import torch

WORK = Path(__file__).resolve().parents[2]
REV = WORK.parent
sys.path.insert(0, str(WORK / 'src'))
from data.dataset import CoffeeRingDataset      # noqa: E402
from data.splits import load_split              # noqa: E402
from e2e.model import E2EModel                  # noqa: E402

W, H, SEEDS = 1280, 960, 5


def fill(poly):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, float) * 8).astype(np.int32)], 1, cv2.LINE_8, 3)
    return m > 0


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def boundary_distance(a, b):
    def edge(m):
        m = m.astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)) > 0
    ea, eb = edge(a), edge(b)
    if not ea.any() or not eb.any():
        return float('nan')
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 5)
    return float((db[ea].mean() + da[eb].mean()) / 2 * 2)          # x2: half-size grid -> native pixels


def load_model(fold, seed):
    run = WORK / f'results/cv5/main_recipe_s{seed}/fold{fold}'
    ck = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
    a = dict(ck['args'], seeds='given')
    root = WORK if (WORK / a['proto'].format(fold=fold)).exists() else WORK.parent.parent
    ph = json.loads((root / a['proto'].format(fold=fold)).read_text())
    model = E2EModel.from_args(a, np.log(np.array(ph['centroids_enrichment'], np.float32)), pretrained=False)
    res = model.load_state_dict(ck['state_dict'], strict=True)
    assert a['size'] == 896 and a['fold'] == fold, (a['size'], a['fold'], fold)
    return model.eval(), a


def model_mask(model, sem):
    with torch.no_grad():
        feats = model.unet.encoder(sem[None])
        dec = model.unet.decoder(feats)
        dp = torch.sigmoid(model.aux(dec).float()[:, 0])[0].numpy()
    return cv2.resize((dp > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


def summary(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), mean=float(v.mean()), min=float(v.min()), below_0_9=int((v < 0.9).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review')
    ap.add_argument('--smoke', help='only check that this one droplet runs; prints no scores')
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '16')))
    os.chdir(WORK)
    meta = {d['id']: d for d in json.loads((REV / 'droplet_manual/set/droplets.json').read_text())['droplets']}
    rv = json.loads(Path(args.review).read_text())
    assert rv['tool'] == 'droplet-d7' and rv['mode'] == 'ai-review', 'not the review export'
    items = rv['items']
    ids = [args.smoke] if args.smoke else sorted(meta)
    not_seen = [i for i in sorted(meta) if not items[i].get('seen')]
    split = 'data/splits/cv5_seed2026.json'
    folds = {}
    for k in range(5):
        for key in load_split(split, k)[2]:
            folds[tuple(int(v) for v in key[:2])] = k
    models, rows = {}, []
    for i in sorted(ids, key=lambda i: folds[(meta[i]['table'], meta[i]['sample'])]):
        d = meta[i]
        fold = folds[(d['table'], d['sample'])]
        ref = fill(items[i]['poly'])
        z = np.load(REV / f"droplet_mask/e2e_targets_v2/Table_{d['table']}__Sample_{d['sample']}__{d['rep']}_rep.npz")
        train = cv2.resize((z['drop_hull'] > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        per = []
        sem = None
        for s in range(SEEDS if not args.smoke else 1):
            if (fold, s) not in models:
                for key in [k for k in models if k[0] != fold]:
                    del models[key]
                models[(fold, s)] = load_model(fold, s)
            model, a = models[(fold, s)]
            if sem is None:
                ds = CoffeeRingDataset('data', [(d['table'], d['sample'], d['rep'])], (896, 896), augment=False, eds_align=a['eds_align'])
                assert len(ds) == 1
                sem = ds[0]['sem']
            m = model_mask(model, sem)
            per.append((iou(ref, m), boundary_distance(ref, m)))
        if args.smoke:
            print('smoke ok:', i, 'fold', fold, 'input', tuple(sem.shape), 'mask pixels', int(m.sum()), 'reference pixels', int(ref.sum()))
            return
        rows.append(dict(id=i, sid=f"T{d['table']}_S{d['sample']}_{d['rep']}_rep", fold=fold,
                         model_iou=float(np.mean([p[0] for p in per])), model_iou_seed0=per[0][0],
                         model_dist=float(np.mean([p[1] for p in per])), model_dist_seed0=per[0][1],
                         train_iou=iou(ref, train), train_dist=boundary_distance(ref, train)))
        print(len(rows), end=' ', flush=True)
    rows.sort(key=lambda r: r['id'])
    out = dict(n=len(rows), changed_by_author=rv.get('changed', []), not_seen=not_seen, review_file=Path(args.review).name,
               model={k: summary([r[k] for r in rows]) for k in ('model_iou', 'model_iou_seed0')},
               training_mask=summary([r['train_iou'] for r in rows]),
               boundary_px={k: dict(mean=float(np.mean([r[k] for r in rows])), median=float(np.median([r[k] for r in rows])))
                            for k in ('model_dist', 'model_dist_seed0', 'train_dist')},
               rows=rows)
    o = WORK / 'results/rev_eval'
    (o / 'd7.json').write_text(json.dumps(out, indent=1))
    lines = ['# D7: reviewed droplet outlines', '', f"Droplets: {len(rows)}; changed by the author: {len(out['changed_by_author'])}; not opened: {len(not_seen)}.", '',
             '| comparison | median IoU | mean IoU | min IoU | below 0.9 | mean boundary distance (native px) |', '|---|---|---|---|---|---|']
    for name, k, dk in (('model (mean of 5 seeds)', 'model_iou', 'model_dist'), ('model (seed 0)', 'model_iou_seed0', 'model_dist_seed0'), ('training mask', None, 'train_dist')):
        s = out['training_mask'] if k is None else out['model'][k]
        lines.append(f"| {name} | {s['median']:.4f} | {s['mean']:.4f} | {s['min']:.4f} | {s['below_0_9']} | {out['boundary_px'][dk]['mean']:.1f} |")
    (o / 'd7.md').write_text('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
