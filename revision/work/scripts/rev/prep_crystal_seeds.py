#!/usr/bin/env python
"""Warm-up crystal seed cache of ONE split fold, from the predictions of that fold's pretraining checkpoint.

Same processing and file format as $COFFEE_CACHE/crystal_ds3 (scripts/crystal_dataset.py): the droplet
mask comes from the element maps predicted from the SEM image, crystals = contrast-filtered cyto3 + black-hat dark
blobs + contrast-filtered cpsam inside it; labels (EDS) = nearest centroid of cache/phases/<tag>_fold<k>.json.
In the old cache every droplet was predicted by the recipe fold that held it out. Here all droplets are predicted by
the SAME checkpoint, trained and selected without this fold's test droplets, so no fold starts from seeds made by a
model that was fitted on its test droplets. Used by train.py in the first --seed_warm epochs and by --seeds given.
Output: cache/crystal_ds3/<tag>_res<res>_fold<k>/<droplet>.npz, plus build.json (inputs) and meta.json (written last,
marks a complete cache). A directory built from other inputs is refused unless --overwrite; a complete one is skipped.
The zero-shot cyto3 / cpsam instance masks (split independent) are read from cache/crystal_inputs/ or, on the shared machine, from
$COFFEE_CACHE.
usage (project root):  python scripts/rev/prep_crystal_seeds.py --tag session --res 448 --fold 0 [--device cpu]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import crystal_dataset as CD  # noqa: E402
from baselines.models.unet_baseline import UNetBaseline  # noqa: E402
from data.dataset import CoffeeRingDataset, collate, load_recipes  # noqa: E402
from data.splits import load_split  # noqa: E402

SPLITS = {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json',
          'sessiondev': 'cache/splits/session_dev5.json'}
EVAL = 224     # resolution at which the predicted maps are turned into the droplet mask (as in the old cache)


def default_ckpt(tag, res, fold):
    if tag == 'recipe' and res == 448:                      # the existing recipe-split pretraining is reused
        return f'results/cv5/unet_pc448_reg/fold{fold}/best.pt'
    return f'results/cv5/unet_pc{res}_{tag}/fold{fold}/best.pt'


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def input_dir(name, names):
    for d in (ROOT / 'cache/crystal_inputs' / name, CD.C / name):
        if d.is_dir() and all((d / f'{n}.npz').exists() for n in names):
            return d
    raise FileNotFoundError(f'{name}: no directory holds all {len(names)} droplets (cache/crystal_inputs or {CD.C})')


@torch.no_grad()
def predict(ck, keys, res, a):
    """-> sample ids, uint8 maps (N, 7, 224, 224), computed as in train_step2.predict_loader."""
    args = ck['args']
    dev = torch.device(a.device)
    net = UNetBaseline(pretrained=False, encoder=args.get('encoder', 'resnet34'), in_channels=3)
    net.load_state_dict(ck['state_dict'])
    net.to(dev).eval()
    ds = CoffeeRingDataset(str(ROOT / 'data'), keys, image_size=(res, res), augment=False,
                           sem_destripe=args.get('sem_destripe', 0), eds_align=str(ROOT / args['eds_align']))
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.loader_workers, collate_fn=collate)
    ids, maps = [], []
    for i, b in enumerate(loader):
        m = net(b['sem'].to(dev))['element_maps'].clamp(0, 1)
        if res > EVAL:
            m = F.avg_pool2d(m, res // EVAL)
        maps.append((m.cpu() * 255).round().clamp(max=255).to(torch.uint8).numpy())
        ids += b['sample_id']
        if i % 20 == 0:
            print(f'  predicted {len(ids)}/{len(ds)}', flush=True)
    return ids, np.concatenate(maps)


def _init():
    import cv2
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True, choices=list(SPLITS))
    ap.add_argument('--res', type=int, required=True, choices=[448, 896])
    ap.add_argument('--fold', type=int, required=True, choices=range(5))
    ap.add_argument('--ckpt', default=None); ap.add_argument('--phases', default=None); ap.add_argument('--out', default=None)
    ap.add_argument('--droplets', default='all', choices=['all', 'test'], help='test: only for checks (a training cache needs all)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--batch', type=int, default=8); ap.add_argument('--loader_workers', type=int, default=4)
    ap.add_argument('--workers', type=int, default=8, help='processes for the crystal processing')
    ap.add_argument('--save_maps', default=None, help='also write the predicted uint8 maps to this npz')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    os.chdir(ROOT)
    ckpt = Path(a.ckpt or default_ckpt(a.tag, a.res, a.fold))
    phases = Path(a.phases or f'cache/phases/{a.tag}_fold{a.fold}.json')
    out = Path(a.out or f'cache/crystal_ds3/{a.tag}_res{a.res}_fold{a.fold}').resolve()

    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    c = ck['args']
    assert Path(c['split']).name == Path(SPLITS[a.tag]).name, f"checkpoint trained on {c['split']}, not on the split of tag {a.tag}"
    assert c['fold'] == a.fold and c['image_size'] == a.res and not c.get('crop', 0), \
        f"checkpoint fold/size/crop {c['fold']}/{c['image_size']}/{c.get('crop', 0)} does not match fold {a.fold} res {a.res}"
    df = load_recipes(ROOT / 'data')
    keys = [(int(t), int(s)) for t, s in zip(df['Table'], df['Sample_ID'])] if a.droplets == 'all' else load_split(SPLITS[a.tag], a.fold)[2]
    ds_all = CoffeeRingDataset(str(ROOT / 'data'), keys, image_size=(a.res, a.res), augment=False)
    reps = {f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}": f"Table_{s['recipe'][0]}/Sample_{s['recipe'][1]}/{s['rep']}" for s in ds_all.samples}
    names = [r.replace('/', '__') for r in reps.values()]
    assert a.droplets != 'all' or len(names) == 625, len(names)

    build = dict(tag=a.tag, res=a.res, fold=a.fold, split=SPLITS[a.tag], ckpt=str(ckpt), ckpt_md5=md5(ckpt),
                 ckpt_epoch=int(ck['epoch']), phases=str(phases), phases_md5=md5(phases))
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((out / 'build.json').read_text()) if (out / 'build.json').exists() else None
    stale = (old is None and any(out.glob('*.npz'))) or (old is not None and (old['ckpt_md5'], old['phases_md5']) != (build['ckpt_md5'], build['phases_md5']))
    if stale or a.overwrite:
        if not a.overwrite:
            sys.exit(f'{out} holds files built from other inputs; rerun with --overwrite')
        for f in list(out.glob('*.npz')) + [out / 'meta.json']:
            f.unlink(missing_ok=True)
    if (out / 'meta.json').exists() and all((out / f'{n}.npz').exists() for n in names):
        print('already complete:', out); return
    (out / 'meta.json').unlink(missing_ok=True)
    (out / 'build.json').write_text(json.dumps(build, indent=1))

    cyto3, cpsam = input_dir('crystals_cyto3', names), input_dir('crystals_cpsam', names)
    cent = np.log(np.array(json.loads(phases.read_text())['centroids_enrichment']))
    print(f'{a.tag} res {a.res} fold {a.fold}: ckpt {ckpt} (epoch {ck["epoch"]}), phases {phases}, {len(names)} droplets, '
          f'device {a.device}\n  cyto3 {cyto3}\n  cpsam {cpsam}\n  -> {out}', flush=True)
    t0 = time.time()
    ids, maps = predict(ck, keys, a.res, a)
    assert sorted(ids) == sorted(reps), 'prediction ids differ from the droplet list'
    if a.save_maps:
        np.savez(a.save_maps, samples=maps[:, None], sample_ids=np.array(ids))
    print(f'  predictions done in {time.time() - t0:.0f}s; processing crystals with {a.workers} processes', flush=True)
    cfg = dict(out=str(out), cent=cent, cyto3=str(cyto3), cpsam=str(cpsam), min_label_area=20.0)
    jobs = [(reps[i], maps[k].astype(np.float32) / 255.0, cfg) for k, i in enumerate(ids)]
    os.environ['OMP_NUM_THREADS'] = '1'
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn'), initializer=_init) as ex:
        for k, _ in enumerate(ex.map(CD.process, jobs, chunksize=1)):
            if k % 100 == 0:
                print(f'  crystals {k + 1}/{len(jobs)}', flush=True)
    tot = lab = empty = 0; hist = np.zeros(len(cent), int)
    for n in names:
        with np.load(out / f'{n}.npz') as z:
            l = z['label']; tot += len(l); lab += int((l >= 0).sum()); empty += int(len(l) == 0)
            hist += np.bincount(l[l >= 0], minlength=len(cent))
    meta = dict(build, droplets=a.droplets, n_droplets=len(names), n_crystals=int(tot), n_labelled=int(lab), droplets_without_crystal=int(empty),
                phase_counts=hist.tolist(), device=a.device, seconds=round(time.time() - t0))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('done', {k: meta[k] for k in ('n_droplets', 'n_crystals', 'n_labelled', 'droplets_without_crystal', 'phase_counts', 'seconds')})


if __name__ == '__main__':
    main()
