#!/usr/bin/env python
"""Test inference of the 448 px reference C0 and the substrate-statistics candidate C2 (the protocol described in revision/README.md, 14th revision,
section 3.1). Inference only, recipe split only (no suitable 448 / C2 model exists for the day-held-out split).

Runs: dev_ours_C0_recipe_s0..s4 and dev_ours_C2_recipe_s0..s4 below results/cv5 (50 checkpoints, trained with --skip_test 1).
Before inference, for every seed and fold, the checkpoint arguments are asserted:
  C0 differs from main_recipe (same seed, same fold) only in size, init, crystal_dir (the 896 / 448 counterparts), skip_test,
  examples and out; C2 differs from C0 only in substrate_stats and out; training-set statistics (ystats) are the same.
Inference is evaluate(tta=True) of src/e2e/train.py: batch of the run, U-Net and aux head in bfloat16 autocast, _rest outside
autocast, concentrations (standardised) and element maps (inverse-transformed) averaged over the 8 dihedral transforms.
Stage 1 ("val") runs all selected checkpoints on their validation fold and compares with the stored pred_val.npz (mean
|difference| <= 0.02 and maximum <= 0.5 training SDs, protocol 0.3 item 5). Only if every one passes, stage 2 ("test")
predicts the test folds. Nothing is written into the run directories.

Writes <out>/{run}/fold{k}/ (default results/rev_extra, the layout read by eval_levels.py, map_fidelity.py and
eval_resolution.py; the run names dev_ours_* are used by no other script that writes there):
  repro.json, pred_val_recomputed.npz         reproduction check
  pred_test.npz     pred (N,7 mM, augmentation mean), pred_identity, target, sample_ids
  maps224.npz       maps (N,7,224,224) float16: augmentation-mean element maps average-pooled to 224; sample_ids
  done_test.json    written last; a finished fold is skipped

usage (cwd = revision/work):
  formal   : python scripts/rev_extra/infer_res448.py --stage both --device cuda
  self-test: CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 python scripts/rev_extra/infer_res448.py --selftest --device cpu \
                 --runs dev_ours_C0_recipe_s0 dev_ours_C2_recipe_s0 --folds 0
In the self-test the second stage predicts the validation (--part val) or training (--part train) fold instead of the test
fold; output goes below revision/cache/_selftest_extra/.
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_ring_precache'     # never read or write the shared image cache
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                              # revision/work
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from data.dataset import CoffeeRingDataset, collate  # noqa: E402
from data.splits import load_split  # noqa: E402
from baselines.tta import DIHEDRAL, dihedral  # noqa: E402
from e2e.model import E2EModel  # noqa: E402
from eval_common import sha256, write_json  # noqa: E402

SPLIT = 'data/splits/cv5_seed2026.json'
SEEDS, FOLDS = range(5), range(5)
RUNS = [f'dev_ours_{c}_recipe_s{s}' for c in ('C0', 'C2') for s in SEEDS]
MAIN = 'main_recipe_s{s}'
C0 = 'dev_ours_C0_recipe_s{s}'
ALLOWED_C0_VS_MAIN = {'size', 'init', 'crystal_dir', 'skip_test', 'examples', 'out'}
ALLOWED_C2_VS_C0 = {'substrate_stats', 'out'}
MISSING = '<missing>'


class Stop(RuntimeError):
    pass


def check(cond, msg):
    if not cond:
        raise Stop(msg)


def inside(p, d):
    return Path(p).resolve().is_relative_to(Path(d).resolve())


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


# ---------------------------------------------------------------- argument assertions
_CK_ARGS = {}


def ck_args(results, run, fold):
    key = (run, fold)
    if key not in _CK_ARGS:
        f = results / run / f'fold{fold}' / 'best.pt'
        check(f.is_file(), f'missing checkpoint {f}')
        ck = torch.load(f, map_location='cpu', weights_only=False, mmap=True)
        _CK_ARGS[key] = (dict(ck['args']), [x.clone() for x in ck['ystats']])
    return _CK_ARGS[key]


def differing(a, b):
    return {k for k in set(a) | set(b) if a.get(k, MISSING) != b.get(k, MISSING)}


def assert_common(a, run, seed, fold):
    want = dict(fold=fold, seed=seed, split=SPLIT, seeds='pred', sem_branch=1, map_stats=1, pool_region=0, tta=1, amp=1,
                no_global=0, trainval=0, out=f'results/cv5/{run}/fold{fold}')
    bad = {k: (a.get(k, MISSING), v) for k, v in want.items() if a.get(k, MISSING) != v}
    check(not bad, f'{run} fold {fold}: unexpected checkpoint arguments (found, expected): {bad}')


def assert_args(results, run, seed, fold):
    """-> dict that records what was asserted for this checkpoint."""
    cand = re.fullmatch(r'dev_ours_(C[02])_recipe_s\d+', run).group(1)
    amain, ymain = ck_args(results, MAIN.format(s=seed), fold)
    a0, y0 = ck_args(results, C0.format(s=seed), fold)
    assert_common(amain, MAIN.format(s=seed), seed, fold)
    assert_common(a0, C0.format(s=seed), seed, fold)
    check(amain['size'] == 896 and amain['substrate_stats'] == 0, f'main model of seed {seed} fold {fold} is not the 896 model without substrate statistics')
    check(a0['size'] == 448 and a0['substrate_stats'] == 0, f'C0 seed {seed} fold {fold}: not a 448 model without substrate statistics')
    d0 = differing(a0, amain)
    check(d0 <= ALLOWED_C0_VS_MAIN, f'C0 seed {seed} fold {fold} differs from the main model in other arguments: {sorted(d0 - ALLOWED_C0_VS_MAIN)}')
    for a, res, pre in ((a0, 448, 'unet_pc448_reg'), (amain, 896, 'unet_pc896_recipe')):
        check(a['init'] == f'results/cv5/{pre}/fold{fold}/best.pt' and a['crystal_dir'] == f'cache/crystal_ds3/recipe_res{res}_fold{fold}',
              f'seed {seed} fold {fold} ({res} px): pretraining {a["init"]} or seed cache {a["crystal_dir"]} is not the fold {fold} counterpart')
    check(all(torch.allclose(u, v) for u, v in zip(y0, ymain)), f'C0 and main model of seed {seed} fold {fold} have different training statistics')
    rec = dict(candidate=cand, differs_from_main=sorted(d0) if cand == 'C0' else None)
    if cand == 'C2':
        a2, y2 = ck_args(results, run, fold)
        assert_common(a2, run, seed, fold)
        d2 = differing(a2, a0)
        check(d2 <= ALLOWED_C2_VS_C0 and a2['substrate_stats'] == 1 and a2['size'] == 448,
              f'C2 seed {seed} fold {fold} differs from C0 in {sorted(d2)}')
        check(all(torch.allclose(u, v) for u, v in zip(y2, y0)), f'C2 and C0 of seed {seed} fold {fold} have different training statistics')
        rec['differs_from_C0'] = sorted(d2)
    else:
        check(run == C0.format(s=seed), f'unexpected run name {run}')
    return rec


# ---------------------------------------------------------------- data, model, inference
_DATA = {}


def sem_data(args, a, fold, part):
    """normalised SEM frames, concentrations and ids of one fold, shared by all runs of the same size."""
    key = (a['size'], fold, part, a['eds_align'], a['root'])
    if key not in _DATA:
        keys = dict(zip(('train', 'val', 'test'), load_split(ROOT / SPLIT, fold)))[part]
        ds = CoffeeRingDataset(str(ROOT / a['root']), keys, (a['size'], a['size']), augment=False, eds_align=str(ROOT / a['eds_align']))
        n = min(args.limit, len(ds)) if args.limit else len(ds)
        dl = DataLoader(Subset(ds, range(n)), batch_size=a['batch'], shuffle=False, num_workers=args.workers, collate_fn=collate)
        sem, conc, ids = [], [], []
        for b in dl:
            sem.append(b['sem']); conc.append(b['conc']); ids += b['sample_id']
        _DATA[key] = (torch.cat(sem), torch.cat(conc), ids)     # at 448 all folds together need about 2.4 GB
    return _DATA[key]


def build_model(path, a, fold, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    ph = json.loads((ROOT / a['proto'].format(fold=fold)).read_text())
    check([n.split()[0] for n in ph['names']] == ['gypsum', 'halite', 'other'], f'{a["proto"]}: unexpected cluster order {ph["names"]}')
    proto = np.log(np.array(ph['centroids_enrichment'], np.float32))
    model = E2EModel.from_args(a, proto, pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(dev).eval()
    check(model.seeds == 'pred', 'model does not predict its own seeds')
    return model, ck


def inverse(x, k, fl):
    x = torch.flip(x, (-1,)) if fl else x
    return torch.rot90(x, -k, (-2, -1))


@torch.no_grad()
def predict_tta(model, sem, ystats, dev, batch, amp):
    """-> (augmentation mean (N,7) mM, identity (N,7) mM, augmentation-mean maps (N,7,224,224) float16), as evaluate(tta=True)."""
    ym, ys = (y.cpu() for y in ystats)
    P, P0, M = [], [], []
    for i in range(0, len(sem), batch):
        x = sem[i:i + batch].to(dev)
        inst = torch.zeros((x.shape[0],) + x.shape[-2:], dtype=torch.long, device=dev)       # ignored: seeds = 'pred'
        cs, ms = [], []
        for k, fl in DIHEDRAL:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bool(amp)):
                o = model(dihedral(x, k, fl), dihedral(inst, k, fl))
            cs.append(o['conc'].float()); ms.append(inverse(o['maps'], k, fl))
        P.append(torch.stack(cs).mean(0).cpu() * ys + ym)
        P0.append(cs[0].cpu() * ys + ym)
        m = torch.stack(ms).mean(0)
        M.append(F.avg_pool2d(m, m.shape[-1] // 224).cpu().half())
    return torch.cat(P).numpy(), torch.cat(P0).numpy(), torch.cat(M).numpy()


def compare(pred, stored_file, ids, conc, sd, args):
    z = np.load(stored_file)
    where = {str(s): i for i, s in enumerate(z['sample_ids'])}
    check(set(ids) <= set(where) and (args.limit or len(where) == len(ids)), f'{stored_file}: droplets differ from the split fold')
    o = [where[s] for s in ids]
    check(np.allclose(z['target'][o], conc, atol=1e-5), f'{stored_file}: targets differ')
    diff = np.abs(pred - z['pred'][o])
    d = diff / sd[None]
    rep = dict(reference=str(stored_file), n=len(ids), mean_abs_diff_std=float(d.mean()), max_abs_diff_std=float(d.max()),
               max_abs_diff_mM=float(diff.max()), tol_mean=0.02, tol_max=0.5)
    rep['pass'] = bool(rep['mean_abs_diff_std'] <= 0.02 and rep['max_abs_diff_std'] <= 0.5)
    return rep


# ---------------------------------------------------------------- stages
def stage_val(args, dev, jobs):
    failed = []
    for n, (run, fold) in enumerate(jobs, 1):
        src, out = args.results / run / f'fold{fold}', args.out / run / f'fold{fold}'
        seed = int(run.rsplit('_s', 1)[1])
        digest = sha256(src / 'best.pt')
        mark = out / 'repro.json'
        if mark.is_file() and not args.overwrite:
            old = json.loads(mark.read_text())
            if old['pass'] and old['checkpoint_sha256'] == digest and old['limit'] == args.limit and torch.device(old['device']).type == dev.type:
                print(f'[val {n}/{len(jobs)}] {run} fold{fold}: already passed, skipped', flush=True); continue
        t0 = time.time()
        asserted = assert_args(args.results, run, seed, fold)
        a = ck_args(args.results, run, fold)[0]
        sem, conc, ids = sem_data(args, a, fold, 'val')
        model, ck = build_model(src / 'best.pt', a, fold, dev)
        pred, plain, _ = predict_tta(model, sem, ck['ystats'], dev, a['batch'], a['amp'])
        rep = compare(pred, src / 'pred_val.npz', ids, conc.numpy(), ck['ystats'][1].numpy(), args)
        atomic_npz(out / 'pred_val_recomputed.npz', pred=pred, pred_identity=plain, target=conc.numpy(), sample_ids=np.array(ids))
        write_json(mark, dict(run=run, fold=fold, limit=args.limit, checkpoint=str(src / 'best.pt'), checkpoint_sha256=digest, epoch=int(ck['epoch']),
                              args_assertions=asserted, device=str(dev), torch=torch.__version__, seconds=round(time.time() - t0, 1),
                              script_sha256=sha256(__file__), created=now(), **rep))
        print(f"[val {n}/{len(jobs)}] {run} fold{fold}: mean {rep['mean_abs_diff_std']:.5f} SD, max {rep['max_abs_diff_std']:.5f} SD, "
              f"pass={rep['pass']} {time.time() - t0:.0f}s", flush=True)
        del model
        if not rep['pass']:
            failed.append(f'{run} fold{fold}: {rep}')
            if not args.allow_repro_fail:
                break
    if failed:
        msg = 'validation reproduction failed (no test inference is run):\n  ' + '\n  '.join(failed)
        check(args.selftest and args.allow_repro_fail, msg)
        print('WARNING ' + msg, flush=True)


def stage_predict(args, dev, jobs):
    part = args.part
    for run, fold in jobs:            # every selected checkpoint must have passed before the first test prediction
        mark = args.out / run / f'fold{fold}' / 'repro.json'
        check(mark.is_file(), f'{mark} is missing: run --stage val first')
        j = json.loads(mark.read_text())
        check(j['pass'] or (args.selftest and args.allow_repro_fail), f'{mark}: the validation reproduction did not pass')
        check(j['limit'] == 0 or args.selftest, f'{mark}: made with --limit')
        check(args.selftest or torch.device(j['device']).type == dev.type,
              f'{mark}: reproduced on {j["device"]}, but the test inference would run on {dev}; run --stage val on {dev.type} first')
    for n, (run, fold) in enumerate(jobs, 1):
        src, out = args.results / run / f'fold{fold}', args.out / run / f'fold{fold}'
        seed = int(run.rsplit('_s', 1)[1])
        digest = sha256(src / 'best.pt')
        repro = json.loads((out / 'repro.json').read_text())
        check(repro['checkpoint_sha256'] == digest, f'{src}/best.pt changed after its reproduction check')
        done = out / f'done_{part}.json'
        if done.is_file() and not args.overwrite:
            check(json.loads(done.read_text())['checkpoint_sha256'] == digest, f'{done} was made from another checkpoint')
            print(f'[{part} {n}/{len(jobs)}] {run} fold{fold}: finished, skipped', flush=True); continue
        t0 = time.time()
        asserted = assert_args(args.results, run, seed, fold)
        a = ck_args(args.results, run, fold)[0]
        sem, conc, ids = sem_data(args, a, fold, part)
        model, ck = build_model(src / 'best.pt', a, fold, dev)
        pred, plain, maps = predict_tta(model, sem, ck['ystats'], dev, a['batch'], a['amp'])
        check(np.isfinite(pred).all() and np.isfinite(maps).all(), f'{run} fold{fold}: non-finite output')
        atomic_npz(out / f'pred_{part}.npz', pred=pred, pred_identity=plain, target=conc.numpy(), sample_ids=np.array(ids))
        atomic_npz(out / ('maps224.npz' if part == 'test' else f'maps224_{part}.npz'), maps=maps, sample_ids=np.array(ids))
        write_json(done, dict(run=run, fold=fold, part=part, n=len(ids), limit=args.limit, checkpoint_sha256=digest, epoch=int(ck['epoch']),
                              args_assertions=asserted, tta=len(DIHEDRAL), size=a['size'], device=str(dev), torch=torch.__version__,
                              seconds=round(time.time() - t0, 1), script_sha256=sha256(__file__), created=now()))
        print(f'[{part} {n}/{len(jobs)}] {run} fold{fold}: n={len(ids)} saved {time.time() - t0:.0f}s', flush=True)
        del model


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', default='both', choices=['val', 'test', 'both'])
    ap.add_argument('--results', default='results/cv5'); ap.add_argument('--out', default=None)
    ap.add_argument('--runs', nargs='+', default=RUNS, choices=RUNS); ap.add_argument('--folds', type=int, nargs='+', default=list(FOLDS))
    ap.add_argument('--device', default='cuda'); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('--selftest', action='store_true', help='never touches a test fold; output below revision/cache/_selftest_extra')
    ap.add_argument('--part', default='val', choices=['val', 'train'], help='self-test only: fold part predicted by the second stage')
    ap.add_argument('--limit', type=int, default=0, help='self-test only: first N droplets')
    ap.add_argument('--allow_repro_fail', action='store_true', help='self-test only: warn instead of stopping')
    args = ap.parse_args()
    if not args.selftest:
        if args.limit or args.allow_repro_fail or args.part != 'val':
            ap.error('--part, --limit and --allow_repro_fail are self-test options')
        args.part = 'test'
    args.results = (ROOT / args.results).resolve()
    args.out = (ROOT / args.out).resolve() if args.out else (SELFTEST / 'res448' if args.selftest else ROOT / 'results/rev_extra')
    if args.selftest and not inside(args.out, SELFTEST):
        ap.error(f'self-test output must lie below {SELFTEST}')
    if not args.selftest and not inside(args.out, ROOT / 'results/rev_extra'):
        ap.error(f'formal output must lie below {ROOT / "results/rev_extra"}')
    dev = torch.device(args.device)
    if dev.type == 'cpu':
        torch.set_num_threads(min(args.threads, 16))
    else:
        check(torch.cuda.is_available(), 'no GPU available')
    jobs = sorted(((r, k) for r in args.runs for k in args.folds), key=lambda j: (j[1], j[0]))
    print(f'infer_res448: {len(jobs)} run-folds, stage {args.stage}, second-stage part {args.part}, device {dev}, out {args.out}', flush=True)
    if args.stage in ('val', 'both'):
        stage_val(args, dev, jobs)
    if args.stage in ('test', 'both'):
        stage_predict(args, dev, jobs)
    print('infer_res448 done', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr, flush=True); sys.exit(1)
