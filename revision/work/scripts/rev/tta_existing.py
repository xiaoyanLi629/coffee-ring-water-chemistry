#!/usr/bin/env python
"""8-transform test-time augmentation of the already trained SEM-only baselines (inference only, nothing is trained).

For every run directory of --src that matches --pattern (default: the ORIGINAL project results ../../results/cv5/base_*)
and every fold: load best.pt, predict the test droplets of the split the run was trained on (session5.json for
base_sess_*, cv5_seed2026.json otherwise) once plainly and as the mean of the 8 dihedral transforms of
src/e2e/train.py, at the 448 px the original runs used. The plain prediction has to reproduce the stored pred_test.npz:
same sample ids and targets, and absolute differences (each element in units of its training-set standard deviation)
with mean <= --tol_mean and maximum <= --tol_max; otherwise nothing is written for that fold and the script exits with
status 1. The defaults allow for numerical precision only: on CPU instead of the original GPU, EfficientNet-B4, the
most precision-sensitive baseline, reaches a fold mean of 0.012 and single values of 0.39 on its 25 folds.

Writes <dst>/{name}/fold{k}/pred_test_tta.npz (pred, target, sample_ids; same format as pred_test.npz) and
metrics_tta.json. The source tree is only read. Finished folds are skipped unless --overwrite 1.
This computes test-set results: run the full job only in the formal evaluation stage.

usage (cwd = revision/work):
  python scripts/rev/tta_existing.py [--shard 0/2]
  python scripts/rev/tta_existing.py --device cpu --pattern 'base_swin*_s0' --folds 0 --limit 4 --dst results/_smoke_tta
With --limit N only the first N test droplets are predicted, the reproduction check uses those, no R2 is computed.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Subset

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from data.constants import ELEMENTS  # noqa: E402
from data.dataset import CoffeeRingDataset, collate  # noqa: E402
from data.splits import load_split  # noqa: E402
from baselines.tta import DIHEDRAL, predict  # noqa: E402

SIZE = 448   # every original baseline run saw 448 px frames (its --size flag never reached the dataset)


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def split_of(name):
    return 'data/splits/session5.json' if name.startswith('base_sess_') else 'data/splits/cv5_seed2026.json'


def test_data(args, split, fold, cache):
    """SEM tensors, concentrations and ids of one test set; loaded once and shared by all runs of that split / fold."""
    if (split, fold) not in cache:
        ds = CoffeeRingDataset(args.root, load_split(split, fold)[2], (SIZE, SIZE), augment=False, eds_align=args.eds_align)
        ids = [f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}" for s in ds.samples]
        n = min(args.limit, len(ds)) if args.limit else len(ds)
        batches = list(DataLoader(Subset(ds, range(n)), batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate))
        cache[(split, fold)] = (ids, torch.cat([b['sem'] for b in batches]), torch.cat([b['conc'] for b in batches]))
    return cache[(split, fold)]


def run_fold(args, name, fold, cache):
    src = args.src / name / f'fold{fold}'
    meta = json.loads((src / 'metrics.json').read_text())
    z = np.load(src / 'pred_test.npz')
    split = split_of(name)
    ids, sem, conc = test_data(args, split, fold, cache)
    stored_ids = [str(s) for s in z['sample_ids']]
    if ids != stored_ids:
        raise RuntimeError(f'test droplets of {split} fold {fold} ({len(ids)}) differ from the stored sample_ids ({len(stored_ids)})')
    n = len(sem)
    if not np.allclose(conc.numpy(), z['target'][:n]):
        raise RuntimeError('concentrations differ from the stored targets')
    bb = meta['backbone']
    kw = dict(img_size=SIZE) if 'vit' in bb or 'swin' in bb else {}
    model = timm.create_model(bb, pretrained=False, num_classes=7, drop_rate=0.2, **kw)
    ck = torch.load(src / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(args.device).eval()
    mu, sd = (s.to(args.device) for s in ck['ystats'])
    plain, avg = [], []
    with torch.no_grad(), torch.autocast(args.device.split(':')[0], dtype=torch.bfloat16):
        for i in range(0, n, args.batch):
            p0, p8 = predict(model, sem[i:i + args.batch].to(args.device), True)
            plain.append((p0 * sd + mu).cpu()); avg.append((p8 * sd + mu).cpu())
    plain, avg = torch.cat(plain), torch.cat(avg)
    diff = np.abs(plain.numpy() - z['pred'][:n])
    diff_std = diff / sd.cpu().numpy()
    rep = dict(repro_mean_abs_diff_std=float(diff_std.mean()), repro_max_abs_diff_std=float(diff_std.max()), repro_max_abs_diff_mM=float(diff.max()),
               tol_mean=args.tol_mean, tol_max=args.tol_max)
    if not (diff_std.mean() <= args.tol_mean and diff_std.max() <= args.tol_max):
        raise RuntimeError(f'plain inference does not reproduce pred_test.npz: {rep}')
    m = {}
    if not args.limit:
        R, R0 = r2(avg, conc).numpy(), r2(plain, conc).numpy()
        S = np.array([meta['R2_el'][e] for e in ELEMENTS])
        fin = np.isfinite(S)                       # session folds with one NaHCO3 level: R2 of C and Na is -inf
        if not np.array_equal(np.isfinite(R0), fin):
            raise RuntimeError(f'plain fold R2 {R0} and the stored {S} are undefined for different elements')
        rep['repro_max_scaled_R2_diff'] = float((np.abs(R0[fin] - S[fin]) / np.maximum(1, 1 - S[fin])).max()) if fin.any() else 0.0
        m = dict(R2=float(R.mean()), R2_el={ELEMENTS[e]: float(R[e]) for e in range(7)}, R2_noTTA=float(R0.mean()),
                 R2_noTTA_el={ELEMENTS[e]: float(R0[e]) for e in range(7)}, R2_stored=meta['R2'])
    m.update(best_val=meta['best_val'], backbone=bb, seed=meta['seed'], tta=len(DIHEDRAL), size=SIZE, split=split, n=n, limit=args.limit,
             **rep, source=str(src), epoch=ck['epoch'], device=args.device, torch=torch.__version__, timm=timm.__version__)
    out = args.dst / name / f'fold{fold}'
    assert out.resolve().is_relative_to(ROOT) and not out.resolve().is_relative_to(args.src.resolve()), f'refusing to write to {out.resolve()}'
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f'pred_test_tta.{os.getpid()}.tmp.npz'
    np.savez(tmp, pred=avg.numpy(), target=conc.numpy(), sample_ids=np.array(ids[:n]))
    os.replace(tmp, out / 'pred_test_tta.npz')
    tmp = out / f'metrics_tta.{os.getpid()}.tmp.json'
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, out / 'metrics_tta.json')          # written last: marks the fold as finished
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='../../results/cv5', help='original results (read only)')
    ap.add_argument('--dst', default='results/cv5_tta', help='must lie inside the revision work directory')
    ap.add_argument('--pattern', default='base_*'); ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--shard', default='0/1', help='i/n: process every n-th job starting at i (parallel processes)')
    ap.add_argument('--root', default='data'); ap.add_argument('--eds_align', default='data/derived/eds_registration.json')
    ap.add_argument('--batch', type=int, default=16); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tol_mean', type=float, default=0.02, help='reproduction: largest allowed mean |difference| of a fold, in training-set SDs')
    ap.add_argument('--tol_max', type=float, default=0.5, help='reproduction: largest allowed single |difference|, in training-set SDs')
    ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N test droplets of each fold')
    ap.add_argument('--overwrite', type=int, default=0); ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    args.src, args.dst = Path(args.src), Path(args.dst)
    if not args.dst.resolve().is_relative_to(ROOT) or args.dst.resolve().is_relative_to(args.src.resolve()):
        ap.error(f'--dst {args.dst.resolve()} must be inside {ROOT} and outside --src')
    if args.limit and args.dst.resolve() == (ROOT / 'results/cv5_tta').resolve():
        ap.error('--limit writes partial predictions: give a separate --dst, not results/cv5_tta')
    names = sorted(d.name for d in args.src.glob(args.pattern) if d.is_dir())
    i, n = (int(x) for x in args.shard.split('/'))
    jobs = sorted(((name, k) for name in names for k in args.folds), key=lambda j: (split_of(j[0]), j[1], j[0]))[i::n]
    if not jobs:
        ap.error(f'no run matches {args.src}/{args.pattern}')
    print(f'{len(names)} runs, {len(jobs)} fold jobs in shard {args.shard}; torch {torch.__version__} timm {timm.__version__} device {args.device}', flush=True)
    cache, failed, skipped, worst, worst_mean = {}, [], 0, 0.0, 0.0
    for c, (name, k) in enumerate(jobs, 1):
        if not args.overwrite and (args.dst / name / f'fold{k}' / 'metrics_tta.json').exists():
            skipped += 1; continue
        t0 = time.time()
        try:
            m = run_fold(args, name, k, cache)
        except Exception as e:                                  # keep going; every failure is listed at the end
            failed.append(f'{name} fold{k}: {type(e).__name__}: {e}')
            print(f'[{c}/{len(jobs)}] FAIL {failed[-1]}', flush=True); continue
        worst, worst_mean = max(worst, m['repro_max_abs_diff_std']), max(worst_mean, m['repro_mean_abs_diff_std'])
        print(f"[{c}/{len(jobs)}] {name} fold{k} n={m['n']} repro mean|d|={m['repro_mean_abs_diff_std']:.5f} max|d|={m['repro_max_abs_diff_std']:.5f} SD" +
              (f" R2 plain {m['R2_noTTA']:.4f} (stored {m['R2_stored']:.4f}) tta {m['R2']:.4f}" if not args.limit else '') + f' {time.time() - t0:.0f}s', flush=True)
    print(f'done {len(jobs) - len(failed) - skipped}, skipped {skipped}, failed {len(failed)}; largest fold-mean reproduction difference {worst_mean:.5f} SD, '
          f'largest single difference {worst:.5f} SD', flush=True)
    if failed:
        print('\n'.join(failed)); sys.exit(1)


if __name__ == '__main__':
    main()
