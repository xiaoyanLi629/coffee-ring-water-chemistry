#!/usr/bin/env python
"""Identity forward passes for the crystal analyses of protocol section 4.1 (14th amendment).

The five main-model runs use the identity.npz written by iv_run.py. This script writes a file with the same keys (without
the reference-count and element-map radial-profile arrays, which the crystal analysis does not read) for the window-radius
and hot-spot-threshold runs abl_r6, abl_r15, abl_r20, abl_z3, abl_z5 (seeds 0-2). It can also run the main model (batch of
the training evaluation), only as the fallback described in eval_crystal_strata.py and never into the tree of iv_run.py.
The forward pass is the one of evaluate() in src/e2e/train.py for the untransformed image: model(sem, inst) under bfloat16
autocast (E2EModel.forward() switches autocast off for _rest), predicted seeds, batches of the training batch size in
dataset order.

usage (cwd = revision/work):
  python scripts/rev_extra/infer_crystal.py --part test --device cuda                      # formal run, 15 runs x 5 folds
  OMP_NUM_THREADS=16 python scripts/rev_extra/infer_crystal.py --part val --device cpu \
      --runs abl_r6_s0 --folds 0 --out ../cache/_selftest_extra/crystal/infer              # self-test
Run the formal passes on the GPU model of the formal training: the seed maps of bfloat16 inference differ slightly between
devices (CPU against the training GPU: seed counts differ by up to a few per cent), and eval_crystal_strata.py compares the
results with metrics.json.

Output <out>/<run>/fold<k>/identity.npz and done.json (written last; a finished fold with the same signature is skipped).
identity.npz (droplets sorted by sample id; per-crystal arrays concatenated, droplet i = offsets[i]:offsets[i+1]):
  sample_ids, offsets, drop_iou, n_crystals, drop_area, phase_frac,
  seeds (N,896,896) predicted seed cores, region_half (pixels with A >= 0.5), region_argmax (A largest among the seeds
  and larger than the film probability: the grown regions), droplet (predicted probability > 0.5),
  ids, pi, r, area, att, mu, comp_pred (one row per crystal).
The identity droplet IoU of a whole fold must agree with metrics.json within 0.002, otherwise the program stops.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True                       # nothing is written into src/
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

WORK = Path(__file__).resolve().parents[2]            # revision/work
REV = WORK.parent
SELFTEST = REV / 'cache' / '_selftest_extra'
sys.path.insert(0, str(WORK / 'src'))
from data.dataset import CoffeeRingDataset, _load_rgb          # noqa: E402
from data.splits import load_split                             # noqa: E402
from e2e.model import E2EModel                                 # noqa: E402

SIZE = 896
TOL_IOU = 0.002
SPLIT = 'data/splits/cv5_seed2026.json'
V2 = '../droplet_mask/e2e_targets_v2'
# run family -> window radius (448-px units) and training target directory
FAMILIES = {'main_recipe': (10, V2), 'abl_r6': (6, V2), 'abl_r15': (15, V2), 'abl_r20': (20, V2),
            'abl_z3': (10, 'cache/targets_z3'), 'abl_z5': (10, 'cache/targets_z5')}
N_SEEDS = {'main_recipe': 5}
DEFAULT_RUNS = [f'{f}_s{s}' for f in ('abl_r6', 'abl_r15', 'abl_r20', 'abl_z3', 'abl_z5') for s in range(3)]
PER_CRYSTAL = ('ids', 'pi', 'r', 'area', 'att', 'mu', 'comp_pred')
PER_DROPLET = ('seeds', 'region_half', 'region_argmax', 'droplet', 'n_crystals', 'drop_iou', 'drop_area', 'phase_frac')


def run_family(run):
    fam, _, s = run.rpartition('_s')
    if fam not in FAMILIES or not s.isdigit() or int(s) >= N_SEEDS.get(fam, 3):
        raise SystemExit(f'ABORT: {run} is not one of the recipe-split runs of protocol section 4.1')
    return fam, int(s)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def save_npz(path, **arrays):
    """atomic compressed npz (temporary file in the same directory, then rename)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def check_out_dir(out, part):
    inside = Path(out).resolve().is_relative_to(SELFTEST.resolve())
    if part == 'val' and not inside:
        sys.exit(f'ABORT: --part val is a self-test and may only write below {SELFTEST} (got {out})')
    if part == 'test' and inside:
        sys.exit('ABORT: test-set outputs do not belong into the self-test directory')


def load_checkpoint(run, fold, results):
    """checkpoint of one run and fold, with the settings that this analysis relies on asserted."""
    fam, seed = run_family(run)
    R, tdir = FAMILIES[fam]
    path = Path(results) / run / f'fold{fold}' / 'best.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    want = dict(fold=fold, seed=seed, split=SPLIT, R=R, target_dir=tdir, size=SIZE, seeds='pred', drop_key='drop_hull',
                proto=f'cache/phases/recipe_fold{fold}.json', phase_label='ref', min_lbl_area=5.0, sem_branch=1, map_stats=1,
                substrate_stats=0, pool_region=0, no_global=0, no_crystals=False, fixed_disk=0.0, amp=1)
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    if bad:
        raise SystemExit(f'ABORT: {run} fold {fold}: unexpected settings (found, expected) {bad}')
    return ck, path


def build_model(ck, device):
    a = ck['args']
    ph = json.loads((WORK / a['proto'].format(fold=a['fold'])).read_text())
    assert [n.split()[0] for n in ph['names']] == ['gypsum', 'halite', 'other'], ph['names']
    model = E2EModel.from_args(a, np.log(np.array(ph['centroids_enrichment'], np.float32)), pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(device).eval()
    assert model.seeds == 'pred' and model.scale == 2
    return model


class Droplets(torch.utils.data.Dataset):
    """SEM tensor and reference droplet (drop_hull, nearest neighbour to 896) of one split part, in dataset order, built
    with the functions the training dataset uses (CoffeeRingDataset without augmentation; EDS images are not read)."""

    def __init__(self, root, keys, target_dir, ids_filter=None):
        self.base = CoffeeRingDataset(str(root), keys, (SIZE, SIZE), augment=False)
        self.tdir = Path(target_dir)
        sid = lambda s: f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}"
        self.items = [(sid(s), s) for s in self.base.samples if ids_filter is None or sid(s) in ids_filter]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sid, s = self.items[i]
        sem = self.base._resize(_load_rgb(s['sem']))
        sem = self.base.sem_post(image=sem)['image']
        name = f"Table_{s['recipe'][0]}__Sample_{s['recipe'][1]}__{s['rep']}"
        with np.load(self.tdir / f'{name}.npz') as z:
            d = z['drop_hull'].astype(np.float32)
        assert d.shape == (448, 448)
        return sid, sem, torch.from_numpy(np.repeat(np.repeat(d, 2, 0), 2, 1))


def _collate(batch):
    return [b[0] for b in batch], torch.stack([b[1] for b in batch]), torch.stack([b[2] for b in batch])


def _label_map(ki, px, ids, npix):
    """pixel -> seed id of the first (lowest k) crystal among the (k, pixel) entries (as iv_model.identity_outputs)."""
    K = len(ids)
    k = torch.full((npix,), float(K), dtype=torch.float64, device=px.device).scatter_reduce(0, px, ki.double(), 'amin', include_self=True).long()
    lut = torch.cat([ids, ids.new_zeros(1)])
    return lut[k]


def identity_outputs(out, i, drop):
    """intermediate outputs of droplet i of a batch (same definitions as the identity.npz of iv_run.py)."""
    c = out['crystals'][i]
    seeds, dp = out['inst'][i], out['dp'][i]
    H, W = dp.shape
    npix = H * W
    inside = dp > 0.5
    g = drop > 0.5
    d_f, g_f = inside.float(), g.float()
    iou = float((d_f * g_f).sum() / ((d_f + g_f).clamp(max=1).sum() + 1e-6))      # as evaluate()
    if c is None:
        half = argm = torch.zeros(npix, dtype=torch.long, device=dp.device)
        ids = torch.zeros(0, dtype=torch.long); K = 0
        per = {k: np.zeros(sh, np.float32) for k, sh in (('pi', (0, 3)), ('r', (0,)), ('area', (0,)), ('att', (0,)), ('mu', (0, 7)), ('comp_pred', (0, 7)))}
        frac = np.zeros(3, np.float32)
    else:
        flat, A, ids = c['flat'], c['A'], c['ids']
        K = int(ids.numel())
        ki, oi = torch.nonzero(A >= 0.5, as_tuple=True)
        half = _label_map(ki, flat[ki, oi], ids, npix)
        best = torch.zeros(npix, dtype=A.dtype, device=A.device).scatter_reduce(0, flat.reshape(-1), A.reshape(-1), 'amax', include_self=True)
        ki, oi = torch.nonzero((A >= best[flat]) & (A > c['film_p'].reshape(-1)[flat]), as_tuple=True)
        argm = _label_map(ki, flat[ki, oi], ids, npix)
        per = {k: c[k].float().cpu().numpy() for k in ('pi', 'r', 'area', 'att', 'mu', 'comp_pred')}
        frac = ((c['area'][:, None] * c['pi']).sum(0) / dp.sum().clamp(min=1)).float().cpu().numpy()
    i16 = lambda x: x.reshape(H, W).cpu().numpy().astype(np.int16)
    return dict(seeds=i16(seeds), region_half=i16(half), region_argmax=i16(argm), droplet=inside.cpu().numpy(),
                ids=ids.cpu().numpy().astype(np.int32), n_crystals=K, drop_iou=iou, drop_area=float(inside.sum()), phase_frac=frac, **per)


def run_one(args, run, fold, cache, log):
    out_dir = Path(args.out) / run / f'fold{fold}'
    ck_path = Path(args.results) / run / f'fold{fold}' / 'best.pt'
    split = load_split(str(WORK / SPLIT), fold)
    keys = split[{'val': 1, 'test': 2}[args.part]]
    flt = None
    if args.ids_file:
        flt = set(l.strip() for l in Path(args.ids_file).read_text().splitlines() if l.strip())
    full = Droplets(WORK / 'data', keys, WORK / FAMILIES[run_family(run)[0]][1])
    ids = [s for s, _ in full.items if flt is None or s in flt]
    whole = len(ids) == len(full)
    if not ids:
        log(f'{run} fold{fold}: no droplet selected, skipped'); return
    if args.part == 'test':
        assert whole and len(ids) == 125, (run, fold, len(ids))
    here = Path(__file__).resolve()
    sig = dict(run=run, fold=fold, part=args.part, ids_sha=hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest(),
               checkpoint_sha256=sha256_file(ck_path),
               code={'infer_crystal.py': sha256_file(here), 'src/e2e/model.py': sha256_file(WORK / 'src/e2e/model.py'),
                     'src/data/dataset.py': sha256_file(WORK / 'src/data/dataset.py')},
               batch=args.batch, device=torch.device(args.device).type, torch=torch.__version__)
    done = out_dir / 'done.json'
    if done.is_file() and (out_dir / 'identity.npz').is_file() and not args.overwrite:
        if json.loads(done.read_text()).get('signature') == sig:
            log(f'{run} fold{fold}: finished before, skipped'); return
        sys.exit(f'ABORT: {done} was written with other code, checkpoint, droplets or device; move it away or pass --overwrite 1')

    ck, _ = load_checkpoint(run, fold, args.results)
    a = ck['args']
    tdir = WORK / a['target_dir']
    key = (fold, args.part, tuple(ids))
    if key not in cache:
        cache.clear()
        t0 = time.time()
        ds = Droplets(WORK / a['root'], keys, tdir, set(ids))
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=_collate)
        cache[key] = list(dl)                               # drop_hull is identical in the z3 / v2 / z5 target directories
        log(f'  loaded {len(ids)} droplets of fold {fold} in {time.time() - t0:.0f}s')
    dev = torch.device(args.device)
    model = build_model(ck, dev)
    t0 = time.time()
    res = {}
    with torch.no_grad():
        for b, (sids, sem, drop) in enumerate(cache[key]):
            sem = sem.to(dev)
            inst = torch.zeros((len(sids), SIZE, SIZE), dtype=torch.long, device=dev)       # unused with predicted seeds
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bool(a['amp'])):
                o = model(sem, inst)
            for i, sid in enumerate(sids):
                res[sid] = identity_outputs(o, i, drop[i].to(dev))
            del o
            if args.device == 'cpu' or (b + 1) % 5 == 0:
                log(f'  {run} fold{fold}: {len(res)}/{len(ids)} droplets, {time.time() - t0:.0f}s')
    order = sorted(res)
    rows = [res[s] for s in order]
    iou = np.array([r['drop_iou'] for r in rows])
    check = dict(identity_drop_iou=float(iou.mean()), compared=False)
    if whole:
        m = json.loads((Path(args.results) / run / f'fold{fold}' / 'metrics.json').read_text())
        ref = float((m if args.part == 'test' else m['val_selected'])['drop_iou'])
        check.update(compared=True, stored_drop_iou=ref, difference=float(abs(iou.mean() - ref)), tolerance=TOL_IOU,
                     passed=bool(abs(iou.mean() - ref) < TOL_IOU))
        if not check['passed']:
            save_json(out_dir / 'failed_check.json', check)
            sys.exit(f'ABORT: {run} fold {fold}: identity droplet IoU differs from metrics.json by {check["difference"]:.5f} (see {out_dir}/failed_check.json)')
    arrays = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in PER_DROPLET}
    arrays.update({k: np.concatenate([r[k] for r in rows]) for k in PER_CRYSTAL})
    arrays.update(sample_ids=np.array(order), offsets=np.concatenate([[0], np.cumsum([r['n_crystals'] for r in rows])]).astype(np.int64))
    save_npz(out_dir / 'identity.npz', **arrays)
    save_json(done, dict(run=run, fold=fold, part=args.part, whole_fold=whole, n_droplets=len(order), writer='infer_crystal.py',
                         R=a['R'], target_dir=a['target_dir'], epoch=int(ck['epoch']), drop_iou_check=check, signature=sig,
                         seconds=time.time() - t0, device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
                         finished=time.strftime('%Y-%m-%d %H:%M:%S')))
    log(f'{run} fold{fold}: written ({len(order)} droplets, {time.time() - t0:.0f}s); droplet IoU check '
        f"{'passed' if check.get('passed') else 'not applicable (subset)'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', required=True, choices=['test', 'val'], help='test: formal run; val: self-test on validation droplets')
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--results', default=str(WORK / 'results/cv5'))
    ap.add_argument('--out', default=str(WORK / 'results/rev_extra'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=8, help='batch size of evaluate() in the formal runs')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=16, help='CPU threads (at most 16 on the shared server)')
    ap.add_argument('--ids_file', help='self-test only: restrict the validation part to these sample ids')
    ap.add_argument('--overwrite', type=int, default=0)
    args = ap.parse_args(argv)
    check_out_dir(args.out, args.part)
    if args.part == 'test' and (args.ids_file or Path(args.results).resolve() != (WORK / 'results/cv5').resolve()):
        sys.exit('ABORT: the formal run covers whole test folds of the formal runs')
    families = [run_family(r)[0] for r in args.runs]                                    # aborts on an unknown run name
    if 'main_recipe' in families and Path(args.out).resolve() == (WORK / 'results/rev_extra').resolve():
        sys.exit('ABORT: results/rev_extra holds the identity files of iv_run.py for the main runs; give another --out')
    torch.set_num_threads(min(args.threads, 16))
    log_dir = Path(args.out) / 'logs'; log_dir.mkdir(parents=True, exist_ok=True)
    logf = open(log_dir / f'infer_crystal_{args.part}.log', 'a')

    def log(m):
        m = f'{time.strftime("%H:%M:%S")} {m}'
        print(m, flush=True); logf.write(m + '\n'); logf.flush()

    log(f'{len(args.runs)} runs x {len(args.folds)} folds, part {args.part}, device {args.device}, torch {torch.__version__}, pid {os.getpid()}')
    t0, cache = time.time(), {}
    for fold in args.folds:
        for run in args.runs:
            run_one(args, run, fold, cache, log)
    log(f'finished in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
