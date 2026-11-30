#!/usr/bin/env python
"""Protocol amendment 14, section 3.3: multi-scale fidelity of the predicted element maps (Mg and S; Ca and Cl as controls).

Two resumable steps with atomic outputs (cwd = revision/work):

  export   inference only. For every run and fold: the 224-px predicted maps averaged over the 8 dihedral transforms
           (--save maps), the identity-forward predicted droplet mask (--save dp, end-to-end runs) and the per-droplet
           sigma-4 correlations of the original evaluation against the model's own-size reference (always).
           -> results/rev_extra/mf_maps/<run>/fold<k>/<part>.npz.      GPU recommended, CPU works.
  analyse  common reference (448-px registered EDS of the dataset, average-pooled to 224) and its split-half noise
           ceiling, per-droplet metrics, the check against metrics.json, aggregation with the recipe bootstrap.  CPU.
           -> per droplet results/rev_extra/map_fidelity/, summary results/rev_eval_extra/map_fidelity.{json,md,csv}

Formal commands (in this order, after iv_run.py and infer_res448.py have written their maps224.npz):
  python scripts/rev_extra/map_fidelity.py export --runs unet_pc896_recipe --parts val --save r4 --device cuda
  python scripts/rev_extra/map_fidelity.py export --runs unet_pc896_recipe unet_pc448_reg --parts test --save maps --device cuda
  for k in 0 1 2 3 4; do python scripts/rev_extra/map_fidelity.py analyse --stage metrics --folds $k; done     (about 10 min each)
  python scripts/rev_extra/map_fidelity.py analyse                                                             (summary)
(Only if iv_run.py's maps224.npz / identity.npz files are not available: `export --runs main_recipe_s0 ... s4 --parts test
--save maps dp`; only if infer_res448.py's are not: `export --runs dev_ours_C0_recipe_s0 ... s4 --parts test --save maps`.
The identity droplet masks that mg_probes.py needs are the array 'droplet' of iv_run.py's identity.npz.)
--selftest: validation droplets only, every output below revision/cache/_selftest_extra, test files cannot be opened.
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True                                   # nothing may be written next to src/ or scripts/rev/
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'   # CoffeeRingDataset must not read or write the shared cache
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]                       # revision/work
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/rev'))
import cv2  # noqa: E402

from baselines.tta import DIHEDRAL, dihedral  # noqa: E402
from common.smooth import gblur, per_image_pearson  # noqa: E402
from data.constants import ELEMENTS  # noqa: E402
from data.dataset import CoffeeRingDataset, _load_rgb  # noqa: E402
from data.splits import load_split  # noqa: E402
from eval_common import (N_BOOT, EvalError, Meta, ci_of, fail, md_table, protocol_info, recipe_resamples, require_lock,  # noqa: E402
                         sha256, write_json)

VERSION = 'mf-1'
SELFTEST = ROOT.parent / 'cache/_selftest_extra'
SPLIT_FILE = 'data/splits/cv5_seed2026.json'
EDS_ALIGN = 'data/derived/eds_registration.json'
TARGET_DIR = '../droplet_mask/e2e_targets_v2'
DEFAULT_RESULTS = 'results/cv5'
DEFAULT_EXPORT = 'results/rev_extra/mf_maps'
DEFAULT_ROWS = 'results/rev_extra/map_fidelity'
DEFAULT_OUT = 'results/rev_eval_extra'
# augmentation-averaged 224-px maps written by other scripts of amendment 14 (test part only): iv_run.py for main_recipe,
# infer_res448.py for C0 / C2; arrays `maps` (N,7,224,224) and `sample_ids`
DEFAULT_UPSTREAM = ['results/rev_extra/{run}/fold{fold}/maps224.npz']
MAP_KEYS = ('maps_tta', 'maps224', 'maps')
PART_INDEX = {'train': 0, 'val': 1, 'test': 2}
N_FOLDS = 5
SIZE_REF = 448
GRID = 224

SIGMAS = [0, 1, 2, 4, 8, 16]                                     # px on the 224 grid
LEVELS = [f'S{s}' for s in SIGMAS] + [f'B{a}-{b}' for a, b in zip(SIGMAS[:-1], SIGMAS[1:])]    # S16 is the low-pass band
BLOCKS = [4, 2, 8]                                               # split-half checkerboard block (EDS px); 4 main, 2 / 8 sensitivity
MIN_INTERPRET = {4: 2, 2: 2, 8: 4}                               # smallest sigma at which the ceiling is interpreted
REGIONS = ['in', 'full']                                         # inside the reference droplet / whole image
REL_MIN = 0.2
CONST_SD = 1e-6                                                  # maps are in [0, 1]
OLD_TOL = 0.005

GROUPS = {
    'main': dict(label='Ours, 896', runs=[f'main_recipe_s{i}' for i in range(5)]),
    'C0': dict(label='C0, 448', runs=[f'dev_ours_C0_recipe_s{i}' for i in range(5)]),
    'pre896': dict(label='map-only pretraining, 896', runs=['unet_pc896_recipe']),
    'pre448': dict(label='map-only pretraining, 448', runs=['unet_pc448_reg']),
}
E2E_EXPECT = dict(seeds='pred', sem_branch=1, map_stats=1, substrate_stats=0, pool_region=0)


# ---------------------------------------------------------------- paths, guards, atomic output
def abs_path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def require_inside_selftest(*paths):
    root = SELFTEST.resolve()
    for p in paths:
        if not abs_path(p).resolve().is_relative_to(root):
            fail(f'--selftest writes only below {root}, not to {p}')


def block_test_reads():
    """self-test mode: this process cannot open a test prediction file or a formal summary (audit hook, permanent)."""
    bad = re.compile(r'^(pred_test.*|test\.npz|maps224\.npz|identity\.npz|primary.*\.json|secondary.*|day.*\.(json|md|csv))$')

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            raw = os.fsdecode(args[0])
            if bad.match(os.path.basename(raw)) and not os.path.realpath(raw).startswith(str(SELFTEST.resolve())):
                raise PermissionError(f'self-test: reading {raw} is not allowed')
    sys.addaudithook(hook)


def save_npz(path, compressed=False, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.stem}.{os.getpid()}.tmp.npz'
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


def write_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(text); os.replace(tmp, path)


def file_sig(path):
    st = os.stat(path)
    return f'{Path(path).resolve()}:{st.st_size}:{st.st_mtime_ns}'


# ---------------------------------------------------------------- data
def sid_of(s):
    return f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}"


def fold_dataset(fold, part, size, limit=0, split=SPLIT_FILE, root='data', align=EDS_ALIGN):
    """CoffeeRingDataset of one fold part, samples sorted by sample id -> (dataset, ids)."""
    keys = load_split(ROOT / split, fold)[PART_INDEX[part]]
    ds = CoffeeRingDataset(str(ROOT / root), keys, (size, size), augment=False, eds_align=str(ROOT / align))
    ds.samples.sort(key=sid_of)
    if limit:
        ds.samples = ds.samples[:limit]
    return ds, [sid_of(s) for s in ds.samples]


def sample_align(ds, s):
    return ds.eds_align[str(Path(s['sem']).parent.relative_to(ds.root))]


def sem_tensor(ds, i):
    return ds.sem_post(image=ds._resize(_load_rgb(ds.samples[i]['sem'])))['image']


def eds_target(ds, i):
    """(7, H, W) float tensor: the registered EDS target of the dataset (identical to ds[i]['eds'] without the disk cache)."""
    s = ds.samples[i]
    e = ds._eds_stack(s['eds'], sample_align(ds, s))
    return torch.from_numpy(np.ascontiguousarray(e)).permute(2, 0, 1).float().clamp_(0, 1)


def pool_to_grid(x):
    """(..., H, W) -> average-pooled to GRID x GRID."""
    f = x.shape[-1] // GRID
    assert x.shape[-1] == f * GRID and x.shape[-2] == f * GRID, x.shape
    if f == 1:
        return x
    shp = x.shape
    return F.avg_pool2d(x.reshape(-1, 1, shp[-2], shp[-1]), f).reshape(*shp[:-2], GRID, GRID)


def target_name(sid):
    t, s, rep = re.fullmatch(r'T(\d+)_S(\d+)_(\d+_rep)', sid).groups()
    return f'Table_{t}__Sample_{s}__{rep}'


def reference_mask(sid, target_dir=TARGET_DIR, key='drop_hull'):
    """(224, 224) bool: training droplet mask (448) average-pooled to 224, > 0.5."""
    with np.load(ROOT / target_dir / f'{target_name(sid)}.npz') as z:
        m = torch.from_numpy(z[key].astype(np.float32))
    return pool_to_grid(m) > 0.5


# ---------------------------------------------------------------- models
def check_recipe_split(path, what):
    a, b = abs_path(path), ROOT / SPLIT_FILE
    if json.loads(a.read_text())['folds'] != json.loads(b.read_text())['folds']:
        fail(f'{what}: trained on split {path}, which is not {SPLIT_FILE}')


def load_model(run, fold, results, device):
    """-> (model in eval mode, 'e2e' | 'pretrain', input size, checkpoint args, checkpoint path)."""
    path = abs_path(results) / run / f'fold{fold}' / 'best.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    if int(a['fold']) != fold:
        fail(f'{path}: trained on fold {a["fold"]}')
    check_recipe_split(a['split'], str(path))
    if 'sem_branch' in a:
        from e2e.model import E2EModel
        if run.startswith('main_') or run.startswith('dev_ours_C0_'):
            wrong = {k: a.get(k) for k, v in E2E_EXPECT.items() if a.get(k) != v}
            size_want = 896 if run.startswith('main_') else 448
            if wrong or a.get('size', 448) != size_want:
                fail(f'{path}: unexpected run settings {wrong} size {a.get("size", 448)} (expected {E2E_EXPECT}, size {size_want})')
            # the common reference and droplet mask of the analysis must be the ones this run was trained with
            if (ROOT / a['target_dir']).resolve() != (ROOT / TARGET_DIR).resolve() or a.get('drop_key') != 'drop_hull' or a.get('eds_align') != EDS_ALIGN:
                fail(f'{path}: targets {a.get("target_dir")} / {a.get("drop_key")} / {a.get("eds_align")} differ from the reference of this script')
        ph = json.loads((ROOT / a['proto'].format(fold=fold)).read_text())
        if [n.split()[0] for n in ph['names']] != ['gypsum', 'halite', 'other']:
            fail(f'{a["proto"]}: unexpected cluster order {ph["names"]}')
        proto = np.log(np.array(ph['centroids_enrichment'], np.float32))
        model = E2EModel.from_args(a, proto, pretrained=False)
        model.load_state_dict(ck['state_dict'], strict=True)
        kind, size = 'e2e', int(a.get('size', 448))
    elif ck.get('model') == 'unet':
        from baselines.models.unet_baseline import UNetBaseline
        model = UNetBaseline(pretrained=False, encoder=a['encoder'], in_channels=3)
        model.load_state_dict(ck['state_dict'], strict=True)
        kind, size = 'pretrain', int(a['image_size'])
    else:
        fail(f'{path}: unknown checkpoint type')
    return model.to(device).eval(), kind, size, a, path


def forward_maps(model, kind, x, need_dp=False):
    """-> (maps (B,7,H,H) float32, droplet probability (B,H,H) or None), at the precision of the run's own evaluation:
    end-to-end runs with U-Net and aux head under bfloat16 autocast (E2EModel.forward inside train.compute), map-only
    pretraining runs in float32 (train_step2)."""
    if kind == 'e2e':
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            feats = model.unet.encoder(x)
            dec = model.unet.decoder(feats)
            maps = torch.sigmoid(model.unet.segmentation_head(dec)).float()
            aux = model.aux(dec).float() if need_dp else None
        return maps, (torch.sigmoid(aux[:, 0]) if need_dp else None)
    return model(x)['element_maps'].float().clamp(0, 1), None


def undo_dihedral(x, k, fl):
    x = torch.flip(x, (-1,)) if fl else x
    return torch.rot90(x, -k, (-2, -1))


@torch.no_grad()
def predict_batch(model, kind, x, tta, need_dp):
    """-> (identity maps, 8-transform mean maps or None, identity droplet probability or None), model resolution."""
    plain, dp = forward_maps(model, kind, x, need_dp)
    if not tta:
        return plain, None, dp
    acc = [plain] + [undo_dihedral(forward_maps(model, kind, dihedral(x, k, fl))[0], k, fl) for k, fl in DIHEDRAL[1:]]
    return plain, torch.stack(acc).mean(0), dp


def sigma4_r(maps224, ref224):
    """per-droplet, per-element Pearson of the sigma-4 smoothed maps, whole image (train.evaluate / train_step2)."""
    return per_image_pearson(gblur(maps224.float(), 4), gblur(ref224.float(), 4))


class ExportItems(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return sem_tensor(self.ds, i), pool_to_grid(eds_target(self.ds, i))


# ---------------------------------------------------------------- export
def export_one(run, fold, part, args, device):
    out = abs_path(args.export_dir) / run / f'fold{fold}' / f'{part}.npz'
    want = set(args.save)
    if out.is_file() and not args.overwrite:
        with np.load(out) as z:
            have = set(z.files)
            info = json.loads(str(z['info']))
            n_have = len(z['sample_ids'])
        _, ids = fold_dataset(fold, part, GRID, args.limit)
        ck = abs_path(args.results) / run / f'fold{fold}' / 'best.pt'
        ok = n_have == len(ids) and info.get('version') == VERSION and info.get('checkpoint') == file_sig(ck)
        need = ({'maps_tta'} if 'maps' in want else set()) | ({'dp_id'} if 'dp' in want else set()) | {'r4_id'}
        if ok and need <= have:
            print(f'{run} fold{fold} {part}: already exported', flush=True)
            return
        if ok:                                                   # keep what the file already had
            want |= ({'maps'} if 'maps_tta' in have else set()) | ({'dp'} if 'dp_id' in have else set())
    t0 = time.time()
    model, kind, size, a, ck_path = load_model(run, fold, args.results, device)
    if kind != 'e2e':
        want.discard('dp')
    tta, need_dp = 'maps' in want, 'dp' in want
    ds, ids = fold_dataset(fold, part, size, args.limit, root=a.get('root', 'data'), align=a.get('eds_align') or EDS_ALIGN)
    loader = torch.utils.data.DataLoader(ExportItems(ds), batch_size=args.batch, shuffle=False, num_workers=args.workers)
    maps, dpm, r4_id, r4_tta = [], [], [], []
    for sem, ref in loader:
        plain, avg, dp = predict_batch(model, kind, sem.to(device), tta, need_dp)
        pid = pool_to_grid(plain).cpu()
        r4_id.append(sigma4_r(pid, ref))
        if tta:
            pt = pool_to_grid(avg).cpu()
            r4_tta.append(sigma4_r(pt, ref)); maps.append(pt.numpy().astype(np.float16))
        if need_dp:                                              # fraction of the 224 pixel inside the binary predicted droplet
            dpm.append(pool_to_grid((dp > 0.5).float()).cpu().numpy().astype(np.float16))
    arrays = dict(sample_ids=np.array(ids), r4_id=torch.cat(r4_id).numpy())
    if tta:
        arrays.update(maps_tta=np.concatenate(maps), r4_tta=torch.cat(r4_tta).numpy())
    if need_dp:
        arrays['dp_id'] = np.concatenate(dpm)
    arrays['info'] = np.array(json.dumps(dict(version=VERSION, run=run, fold=fold, part=part, kind=kind, size=size, limit=args.limit,
                                               checkpoint=file_sig(ck_path), device=str(device), torch=torch.__version__,
                                               created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'))))
    save_npz(out, **arrays)
    print(f'{run} fold{fold} {part}: {len(ids)} droplets, size {size}, tta={tta}, dp={need_dp}, {time.time() - t0:.0f}s -> {out}', flush=True)


def cmd_export(args):
    if args.limit and not args.selftest:
        fail('--limit writes partial files: only with --selftest')
    if args.selftest:
        if 'test' in args.parts: fail('--selftest never uses test droplets')
        require_inside_selftest(args.export_dir)
        block_test_reads()
    device = torch.device(args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    for part in args.parts:
        for run in args.runs:
            for fold in args.folds:
                export_one(run, fold, part, args, device)


# ---------------------------------------------------------------- loading exported / upstream maps
def find_maps(run, fold, part, export_dir, upstream):
    """the file that holds the augmentation-averaged 224 maps of a run-fold -> (path, array name, id name). Upstream files
    (written by other scripts of amendment 14, test part only) come first, then the export of this script."""
    cands = [(abs_path(t.format(run=run, fold=fold, part=part)), True) for t in (upstream if part == 'test' else [])]
    cands.append((abs_path(export_dir) / run / f'fold{fold}' / f'{part}.npz', False))
    for path, is_upstream in cands:
        if not path.is_file():
            continue
        with np.load(path) as z:
            key = next((k for k in MAP_KEYS if k in z.files), None)
            idk = next((k for k in ('sample_ids', 'ids') if k in z.files), None)
            names = z.files
        if key and idk:
            return path, key, idk
        if is_upstream:
            fail(f'{path}: no 224-px maps ({MAP_KEYS}) or no sample ids; arrays are {names}')
    fail(f'no maps for {run} fold {fold} {part}; looked at {[str(p) for p, _ in cands]}; run `map_fidelity.py export --save maps`')


def load_maps(run, fold, part, ids, export_dir, upstream):
    """augmentation-averaged 224 maps of `ids` -> (N,7,224,224) float32, path used."""
    path, key, idk = find_maps(run, fold, part, export_dir, upstream)
    with np.load(path) as z:
        zids = [str(s) for s in z[idk]]
        if sorted(zids) != sorted(ids):
            fail(f'{path}: droplets differ from fold {fold} {part} ({len(zids)} in file, {len(ids)} expected)')
        pos = {s: i for i, s in enumerate(zids)}
        m = z[key][[pos[s] for s in ids]].astype(np.float32)
    if m.shape != (len(ids), 7, GRID, GRID):
        fail(f'{path}: maps have shape {m.shape}, expected {(len(ids), 7, GRID, GRID)}')
    if not np.isfinite(m).all() or m.min() < -1e-3 or m.max() > 1 + 1e-3:
        fail(f'{path}: maps are not finite values in [0, 1]')
    return m, path


def load_export(run, fold, part, ids, export_dir, key):
    """array `key` of an export file, reordered to `ids`."""
    path = abs_path(export_dir) / run / f'fold{fold}' / f'{part}.npz'
    if not path.is_file():
        fail(f'missing {path}; run `map_fidelity.py export --runs {run} --parts {part} ...`')
    with np.load(path) as z:
        if key not in z.files:
            fail(f'{path} has no {key}; export it again with the matching --save option')
        zids = [str(s) for s in z['sample_ids']]
        if sorted(zids) != sorted(ids):
            fail(f'{path}: droplets differ from fold {fold} {part}')
        pos = {s: i for i, s in enumerate(zids)}
        return z[key][[pos[s] for s in ids]], path


# ---------------------------------------------------------------- split-half noise ceiling
def to_frame(x, align, size=SIZE_REF):
    """the geometry of CoffeeRingDataset._eds_stack (resize to the registration grid, warp, resize) for a float image."""
    if align is not None:
        x = cv2.resize(x, (1010, 758), interpolation=cv2.INTER_AREA)
        M = np.float32([[align['s'], 0, align['tx']], [0, align['s'], align['ty']]])
        x = cv2.warpAffine(x, M, (1010, 758), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)


def pool2(x):
    h, w = x.shape
    return x.reshape(h // 2, 2, w // 2, 2).mean((1, 3))


def checkerboard(shape, block):
    yy, xx = np.indices(shape)
    return (((yy // block) + (xx // block)) % 2 == 0).astype(np.float32)


def half_maps(gray, align, block, mask_cache):
    """gray (h, w) raw EDS grey image -> [(value (224,224), coverage (224,224))] of the two checkerboard halves.
    Image x half and half mask go through the same resize / registration / resize, are divided, rounded like the 8-bit
    target and thresholded (< 5 -> 0); then average-pooled to 224 weighted by the coverage."""
    out = []
    for half in (0, 1):
        key = (gray.shape, block, half)
        if key not in mask_cache:
            m = checkerboard(gray.shape, block)
            if half: m = 1 - m
            mask_cache[key] = (m, to_frame(m, align))
        m, den = mask_cache[key]
        num = to_frame(gray.astype(np.float32) * m, align)
        ok = den > 1e-6
        v = np.rint(np.where(ok, num / np.maximum(den, 1e-6), 0.0))
        v = np.clip(np.where(v < 5, 0.0, v) / 255.0, 0, 1)
        cov = np.where(ok, den, 0.0)
        c224 = pool2(cov)
        v224 = np.where(c224 > 1e-6, pool2(v * cov) / np.maximum(c224, 1e-6), 0.0)
        out.append((v224.astype(np.float32), c224.astype(np.float32)))
    return out


def droplet_halves(ds, i, blocks=BLOCKS):
    """-> {block: (A (7,224,224), covA (7,224,224), B, covB)} of one droplet."""
    s = ds.samples[i]; align = sample_align(ds, s); cache = {}
    res = {b: [[], [], [], []] for b in blocks}
    for e in ELEMENTS:
        gray = cv2.cvtColor(_load_rgb(s['eds'][e]), cv2.COLOR_RGB2GRAY)
        for b in blocks:
            (a, ca), (bb, cb) = half_maps(gray, align, b, cache)
            for lst, v in zip(res[b], (a, ca, bb, cb)):
                lst.append(v)
    return {b: tuple(torch.from_numpy(np.stack(x)) for x in v) for b, v in res.items()}


# ---------------------------------------------------------------- scales and statistics
def smooth_levels(x, w=None, eps=1e-6):
    """x (n,E,H,W); w None: plain Gaussian smoothing, else normalised convolution G(x w) / G(w) (w broadcastable to x).
    -> (values, defined): lists over LEVELS of (n,E,H,W) tensors (cumulative smoothing, then differences of neighbours)."""
    vals, oks = [], []
    for s in SIGMAS:
        if w is None:
            v = gblur(x, s); ok = torch.ones(v.shape, dtype=torch.bool)
        else:
            num = gblur(x * w, s); den = gblur(w, s).expand_as(num)
            ok = den > eps
            v = torch.where(ok, num / den.clamp(min=eps), torch.zeros_like(num))
        vals.append(v); oks.append(ok.expand_as(v))
    for i in range(len(SIGMAS) - 1):
        vals.append(vals[i] - vals[i + 1]); oks.append(oks[i] & oks[i + 1])
    return vals, oks


def region_stats(a, b, use):
    """Pearson over the pixels `use` (bool, same shape) -> r, sd_a, sd_b, all (n,E) float64.
    r is NaN where b (the reference) is constant or fewer than 2 pixels are usable, 0 where only a is constant."""
    a = a.flatten(2).double(); b = b.flatten(2).double(); w = use.flatten(2).double()
    n = w.sum(-1); d = n.clamp(min=1)
    da = (a - ((a * w).sum(-1) / d)[..., None]) * w
    db = (b - ((b * w).sum(-1) / d)[..., None]) * w
    sa = ((da * da).sum(-1) / d).sqrt(); sb = ((db * db).sum(-1) / d).sqrt()
    r = (((da * db).sum(-1) / d) / (sa * sb).clamp(min=1e-30)).clamp(-1, 1)
    r = torch.where(sa <= CONST_SD, torch.zeros_like(r), r)
    bad = (sb <= CONST_SD) | (n < 2)
    return torch.where(bad, torch.full_like(r, float('nan')), r), sa, sb


def raw_constant(x, use):
    """(n,E) bool: x takes a single value over the pixels `use`."""
    hi = torch.where(use, x, torch.full_like(x, -float('inf'))).flatten(2).max(-1).values
    lo = torch.where(use, x, torch.full_like(x, float('inf'))).flatten(2).min(-1).values
    return ~(hi > lo)


def reliability(r_half):
    """Spearman-Brown reliability of the full image from the split-half correlation: max(0, 2r / (1 + r)); NaN stays NaN."""
    r = np.asarray(r_half, np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        rel = np.where(1 + r > 1e-12, 2 * r / (1 + r), 0.0)
    return np.where(np.isnan(r), np.nan, np.maximum(rel, 0.0))


def reference_chunk(ref, mask, halves):
    """ref (n,7,224,224), mask (n,224,224) bool, halves {block: (A, covA, B, covB)} stacked over the n droplets
    -> (metrics dict of (n,7,L) arrays, smoothed reference levels per region used again for the predictions)."""
    n = len(ref)
    m = mask[:, None]
    out, keep = {}, {}
    for region in REGIONS:
        use = m.expand_as(ref) if region == 'in' else torch.ones(ref.shape, dtype=torch.bool)
        vals, _ = smooth_levels(ref, m.float() if region == 'in' else None)
        const = raw_constant(ref, use)
        sd = torch.stack([region_stats(v, v, use)[2] for v in vals], -1)
        sd = torch.where(const[..., None], torch.zeros_like(sd), sd)
        out[f'sd_ref_{region}'] = sd.numpy()
        out[f'const_{region}'] = const.numpy()
        keep[region] = (vals, use, const)
        for b, (a, ca, bb, cb) in halves.items():
            wa = ca * m.float() if region == 'in' else ca
            wb = cb * m.float() if region == 'in' else cb
            va, oa = smooth_levels(a, wa); vb, ob = smooth_levels(bb, wb)
            r = torch.stack([region_stats(va[l], vb[l], use & oa[l] & ob[l])[0] for l in range(len(LEVELS))], -1)
            r = torch.where(const[..., None], torch.full_like(r, float('nan')), r)
            out[f'rhalf{b}_{region}'] = r.numpy()
    sel = mask[:, None].expand_as(ref).double()
    out['mean_ref_in'] = ((ref.double() * sel).flatten(2).sum(-1) / sel.flatten(2).sum(-1).clamp(min=1)).numpy()
    out['mask_pixels'] = mask.flatten(1).sum(1).numpy()
    assert all(v.shape[0] == n for v in out.values())
    return out, keep


def prediction_chunk(pred, mask, keep):
    """pred (n,7,224,224) -> per-droplet r (both regions), in-droplet sd and mean of the prediction."""
    m = mask[:, None]
    out = {}
    for region in REGIONS:
        rvals, use, const = keep[region]
        pvals, _ = smooth_levels(pred, m.float() if region == 'in' else None)
        res = [region_stats(pvals[l], rvals[l], use) for l in range(len(LEVELS))]
        r = torch.stack([x[0] for x in res], -1)
        r = torch.where(const[..., None], torch.full_like(r, float('nan')), r)
        out[f'r_{region}'] = r.numpy()
        if region == 'in':
            out['sd_pred_in'] = torch.stack([x[1] for x in res], -1).numpy()
    sel = m.expand_as(pred).double()
    out['mean_pred_in'] = ((pred.double() * sel).flatten(2).sum(-1) / sel.flatten(2).sum(-1).clamp(min=1)).numpy()
    return out


def concat_dicts(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def compute_fold(fold, part, runs, args, run_group):
    """per-droplet reference and prediction metrics of one fold, cached in <rows>/ref and <rows>/metrics."""
    rows = abs_path(args.rows)
    ds, ids = fold_dataset(fold, part, SIZE_REF, args.limit)
    if not ids: fail(f'fold {fold} {part}: no droplets')
    ref_path = rows / 'ref' / f'{part}_fold{fold}.npz'
    ref_sig = f"{VERSION}:{sha256(ROOT / EDS_ALIGN)[:16]}:{SPLIT_FILE}:{len(ids)}"

    def fresh(path, sig):
        if not path.is_file() or args.overwrite: return False
        with np.load(path) as z:
            return str(z['signature']) == sig and [str(s) for s in z['sample_ids']] == ids

    todo = []
    for run in runs:
        sig = f'{VERSION}:{file_sig(find_maps(run, fold, part, args.export_dir, args.upstream)[0])}'
        out = rows / 'metrics' / run / f'{part}_fold{fold}.npz'
        if not fresh(out, sig):
            todo.append((run, sig, out))
    have_ref = fresh(ref_path, ref_sig)
    if not todo and have_ref:
        return
    t0 = time.time()
    preds = {}
    for run, _, _ in todo:
        m, path = load_maps(run, fold, part, ids, args.export_dir, args.upstream)
        preds[run] = (torch.from_numpy(m), str(path))
    ds_own = None                                                # own-size reference of the original evaluation (main runs)
    if any(run_group[r] == 'main' for r, _, _ in todo):
        ds_own, ids_own = fold_dataset(fold, part, 896, args.limit)
        assert ids_own == ids
    ref_parts, run_parts = [], {r: [] for r, _, _ in todo}
    for i0 in range(0, len(ids), args.chunk):
        idx = range(i0, min(i0 + args.chunk, len(ids)))
        ref = torch.stack([pool_to_grid(eds_target(ds, i)) for i in idx])
        mask = torch.stack([reference_mask(ids[i]) for i in idx])
        halves = {}
        if not have_ref:                                          # the split halves only enter the reference file
            h = [droplet_halves(ds, i) for i in idx]
            halves = {b: tuple(torch.stack([x[b][j] for x in h]) for j in range(4)) for b in BLOCKS}
        rp, keep = reference_chunk(ref, mask, halves)
        ref_parts.append(rp)
        tref = None if ds_own is None else torch.stack([pool_to_grid(eds_target(ds_own, i)) for i in idx])
        for run, _, _ in todo:
            p = preds[run][0][i0:i0 + len(idx)]
            res = prediction_chunk(p, mask, keep)
            if run_group[run] == 'main':                          # old algorithm: whole image, sigma 4, reference of the model's size
                res['r4_old'] = sigma4_r(p, tref).numpy()
            run_parts[run].append(res)
    if not have_ref:
        save_npz(ref_path, compressed=True, signature=np.array(ref_sig), sample_ids=np.array(ids), levels=np.array(LEVELS), **concat_dicts(ref_parts))
    for run, sig, out in todo:
        save_npz(out, compressed=True, signature=np.array(sig), sample_ids=np.array(ids), levels=np.array(LEVELS),
                 maps_file=np.array(preds[run][1]), **concat_dicts(run_parts[run]))
    print(f"fold {fold} {part}: {'cached reference' if have_ref else 'reference'} + {len(todo)} runs, {len(ids)} droplets, {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- check against the stored metrics
def old_check(group, run, folds, part, args, ids_by_fold):
    """per-fold comparison of the old sigma-4 correlation (mean over droplets) with the number stored by the training script."""
    out = []
    for k in folds:
        mfile = abs_path(args.results) / run / f'fold{k}' / 'metrics.json'
        stored = json.loads(mfile.read_text())
        if group == 'main':
            with np.load(abs_path(args.rows) / 'metrics' / run / f'{part}_fold{k}.npz') as z:
                r4 = z['r4_old']
            node = stored if part == 'test' else stored['val_selected']
            new = {e: float(r4[:, j].mean()) for j, e in enumerate(ELEMENTS)}
            old, what = {e: float(node['img_r_el'][e]) for e in ELEMENTS}, f'{part} img_r_el, 8-transform maps'
        elif group in ('pre448', 'pre896'):
            if part == 'test' and 'img_r_s4_per_element' in stored:
                r4, _ = load_export(run, k, 'test', ids_by_fold[k], args.export_dir, 'r4_id')
                new = {e: float(r4[:, j].mean()) for j, e in enumerate(ELEMENTS)}
                old, what = {e: float(stored['img_r_s4_per_element'][e]) for e in ELEMENTS}, 'test img_r_s4_per_element, identity forward'
            else:                                                # only a validation number exists for this run
                _, vids = fold_dataset(k, 'val', GRID, args.limit)
                r4, _ = load_export(run, k, 'val', vids, args.export_dir, 'r4_id')
                if 'val' in stored and 'img_r' in stored.get('val', {}):
                    v = stored['val']['img_r']
                else:
                    v = torch.load(mfile.parent / 'best.pt', map_location='cpu', weights_only=False)['val']['img_r']
                new, old, what = {'all': float(r4.mean())}, {'all': float(v)}, 'validation img_r (mean over elements), identity forward'
        else:
            continue
        diff = {e: new[e] - old[e] for e in new}
        out.append(dict(run=run, fold=k, compared=what, recomputed=new, stored=old, max_abs_diff=float(max(abs(v) for v in diff.values()))))
    return out


# ---------------------------------------------------------------- aggregation
def fold_mean(values, counts=None):
    """values: per fold (N_f, M) with NaN; mean over the droplets of a fold, then over folds -> (M,), or (B, M) for
    bootstrap counts (per fold (B, N_f))."""
    res = []
    for f, v in enumerate(values):
        fin = np.isfinite(v); x = np.where(fin, v, 0.0)
        num = x.sum(0) if counts is None else counts[f] @ x
        den = fin.sum(0) if counts is None else counts[f] @ fin.astype(np.float64)
        res.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.stack(res), 0)


def seed_mean(per_seed, counts=None):
    """per_seed: list over seeds of per-fold (N_f, M) -> mean over seeds of fold_mean."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.stack([fold_mean(v, counts) for v in per_seed]), 0)


def count_matrices(ids_by_fold, n_boot):
    res = recipe_resamples(ids_by_fold, n_boot)
    return [np.stack([np.bincount(r[f], minlength=len(ids_by_fold[f])) for r in res]).astype(np.float64) for f in range(len(ids_by_fold))]


def ci_columns(boot):
    """boot (B, M) -> (lo (M,), hi (M,)) percentile 95 %."""
    cis = [ci_of(boot[:, j])[0] for j in range(boot.shape[1])]
    return np.array([c[0] for c in cis]), np.array([c[1] for c in cis])


def table_of(values, counts, scale_names=LEVELS):
    """values per seed per fold (N_f, 7, L) -> (point (7,L), boot (B,7,L), n (7,L): droplets with a value, first seed)."""
    L = len(scale_names)
    flat = [[v.reshape(len(v), -1) for v in seed] for seed in values]
    point = seed_mean(flat).reshape(7, L)
    boot = seed_mean(flat, counts).reshape(-1, 7, L)
    n = sum(np.isfinite(v).sum(0) for v in flat[0]).reshape(7, L)
    return point, boot, n


def ratio_quantiles(ratio, k, q):
    """ratio (S,N,7), droplet indices k -> quantiles q over the finite values of those droplets per seed, mean over seeds:
    (len(q), 7)."""
    sub = ratio[:, k]
    if not sub.shape[1]:
        return np.full((len(q), ratio.shape[2]), np.nan)
    if np.isfinite(sub).all():
        return np.percentile(sub, q, axis=1).mean(1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanpercentile(sub, q, axis=1).mean(1)


def mean_ratio_tables(ratios, salts, ids_by_fold, n_boot):
    """ratio of the in-droplet means (prediction / reference) by MgSO4 and CaCl2 design level: ratios {group: (S,N,7)} and
    salts (N,3), droplets in fold order -> ({group: {salt: {level: {element: median, quartiles, interval of the median, n}}}},
    main - C0 {salt: {level: {element: difference of the medians, interval}}}). Droplets pooled over the folds; recipe
    bootstrap with the same draws as the other quantities (and as eval_resolution.py)."""
    offset = np.cumsum([0] + [len(i) for i in ids_by_fold])[:-1]
    draws = [np.concatenate([o + f for o, f in zip(offset, r)]) for r in recipe_resamples(ids_by_fold, n_boot)]
    tables, diff = {g: {} for g in ratios}, {}
    for j, salt in ((2, 'MgSO4'), (1, 'CaCl2')):
        x = np.round(salts[:, j], 4)
        for g in ratios:
            tables[g][salt] = {}
        for level in sorted(set(x)):
            at, key = x == level, f'{level:g}'
            k = np.flatnonzero(at)
            point = {g: ratio_quantiles(r, k, [25, 50, 75]) for g, r in ratios.items()}
            boot = {g: np.empty((len(draws), len(ELEMENTS))) for g in ratios}
            for b, idx in enumerate(draws):
                kb = idx[at[idx]]
                for g, r in ratios.items():
                    boot[g][b] = ratio_quantiles(r, kb, [50])[0]
            for g, r in ratios.items():
                lo, hi = ci_columns(boot[g])
                tables[g][salt][key] = {e: dict(median=point[g][1, i], q25=point[g][0, i], q75=point[g][2, i], median_ci95=[lo[i], hi[i]],
                                                n=int(np.isfinite(r[0, k, i]).sum())) for i, e in enumerate(ELEMENTS)}
            if 'main' in ratios and 'C0' in ratios:
                lo, hi = ci_columns(boot['main'] - boot['C0'])
                diff.setdefault(salt, {})[key] = {e: dict(delta=point['main'][1, i] - point['C0'][1, i], ci95=[lo[i], hi[i]])
                                                  for i, e in enumerate(ELEMENTS)}
    return tables, diff


def nest(point, boot, n):
    lo, hi = ci_columns(boot.reshape(len(boot), -1))
    lo, hi = lo.reshape(point.shape), hi.reshape(point.shape)
    return {e: {l: dict(mean=point[i, j], ci95=[lo[i, j], hi[i, j]], n=int(n[i, j])) for j, l in enumerate(LEVELS)} for i, e in enumerate(ELEMENTS)}


def summarise(args, groups, folds, part, meta):
    rows = abs_path(args.rows)
    R, ids_by_fold = {}, []
    for k in folds:
        with np.load(rows / 'ref' / f'{part}_fold{k}.npz') as z:
            R[k] = {x: z[x] for x in z.files}
        ids_by_fold.append(np.array([str(s) for s in R[k]['sample_ids']]))
    counts = count_matrices(ids_by_fold, args.n_boot)
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), version=VERSION, protocol=protocol_info(),
               part=part, folds=list(folds), n_droplets=int(sum(map(len, ids_by_fold))), n_boot=args.n_boot, limit=args.limit,
               levels=LEVELS, level_note='S<s>: cumulative Gaussian smoothing, sigma in px of the 224 grid; B<a>-<b>: S<a> minus S<b>; the low-pass band is S16',
               elements=ELEMENTS, rel_min=REL_MIN, constant_sd=CONST_SD)
    ids_all = np.concatenate(ids_by_fold)
    um = np.array([float(x) for x in meta.col(ids_all, 'sem_px_um')])
    w = np.array([float(x) for x in meta.col(ids_all, 'sem_w')]); h = np.array([float(x) for x in meta.col(ids_all, 'sem_h')])
    res['pixel_224_um'] = dict(horizontal_median=float(np.median(um * w / GRID)), vertical_median=float(np.median(um * h / GRID)),
                               source='metadata sem_px_um (nominal, per original SEM pixel) times original width or height / 224')
    # reference ceiling
    ceil_out, upper = {}, {}
    for b in BLOCKS:
        for region in REGIONS:
            rel = [[reliability(R[k][f'rhalf{b}_{region}']) for k in folds]]
            p, bt, n = table_of([[np.sqrt(x) for x in rel[0]]], counts)
            pr, btr, nr = table_of(rel, counts)
            node = nest(p, bt, n)
            for i, e in enumerate(ELEMENTS):
                for j, l in enumerate(LEVELS):
                    node[e][l]['reliability'] = pr[i, j]
                    node[e][l]['interpreted'] = int(l[1:].split('-')[0]) >= MIN_INTERPRET[b]
            ceil_out.setdefault(f'block{b}', {})[region] = node
            upper[(b, region)] = rel[0]
    res['ceiling'] = ceil_out
    res['constant_reference_excluded'] = {region: {e: int(sum(R[k][f'const_{region}'][:, i].sum() for k in folds)) for i, e in enumerate(ELEMENTS)}
                                          for region in REGIONS}
    G, boots, ratios = {}, {}, {}
    for g in groups:
        runs = GROUPS[g]['runs'] if not args.runs_override.get(g) else args.runs_override[g]
        M = []
        for run in runs:
            seed = []
            for kk, k in enumerate(folds):
                with np.load(rows / 'metrics' / run / f'{part}_fold{k}.npz') as z:
                    d = {x: z[x] for x in z.files}
                if [str(s) for s in d['sample_ids']] != list(ids_by_fold[kk]):
                    fail(f'{run} fold {k}: metrics file covers other droplets than the reference file')
                seed.append(d)
            M.append(seed)
        entry = dict(label=GROUPS[g]['label'], runs=list(runs), maps_files=[str(f['maps_file']) for s in M for f in s])
        boots[g] = {}
        for region in REGIONS:
            p, bt, n = table_of([[f[f'r_{region}'] for f in s] for s in M], counts)
            entry[f'r_{region}'] = nest(p, bt, n); boots[g][f'r_{region}'] = (p, bt)
        amp = []
        for s in M:
            per_fold = []
            for kk, k in enumerate(folds):
                rel = upper[(4, 'in')][kk]; sd_ref = R[k]['sd_ref_in']
                with np.errstate(invalid='ignore', divide='ignore'):
                    ok = (rel >= REL_MIN) & (sd_ref > CONST_SD)
                    a = np.where(ok, s[kk]['sd_pred_in'] / np.where(ok, sd_ref * np.sqrt(np.where(ok, rel, 1.0)), 1.0), np.nan)
                per_fold.append(a)
            amp.append(per_fold)
        p, bt, n = table_of(amp, counts)
        entry['amplitude_ratio_in'] = nest(p, bt, n); boots[g]['amplitude_ratio_in'] = (p, bt)
        # ratio of the in-droplet means (prediction / reference) of every droplet; tabulated by design level below
        ratio = []
        for s in M:
            per = []
            for kk, k in enumerate(folds):
                ref_mean = R[k]['mean_ref_in']
                with np.errstate(invalid='ignore', divide='ignore'):
                    per.append(np.where(ref_mean > CONST_SD, s[kk]['mean_pred_in'] / np.where(ref_mean > CONST_SD, ref_mean, 1.0), np.nan))
            ratio.append(np.concatenate(per))
        ratios[g] = np.stack(ratio)                                # (seeds, N, 7)
        G[g] = entry
    tables, ratio_diff = mean_ratio_tables(ratios, meta.salts(ids_all), ids_by_fold, args.n_boot)
    for g in G:
        G[g]['mean_ratio'] = tables[g]
    res['groups'] = G
    if ratio_diff:
        res['main_minus_C0_mean_ratio'] = ratio_diff
    if 'main' in G and 'C0' in G:
        diff = {}
        for q in ('r_in', 'r_full', 'amplitude_ratio_in'):
            p = boots['main'][q][0] - boots['C0'][q][0]; bt = boots['main'][q][1] - boots['C0'][q][1]
            lo, hi = ci_columns(bt.reshape(len(bt), -1)); lo, hi = lo.reshape(p.shape), hi.reshape(p.shape)
            diff[q] = {e: {l: dict(delta=p[i, j], ci95=[lo[i, j], hi[i, j]]) for j, l in enumerate(LEVELS)} for i, e in enumerate(ELEMENTS)}
        res['main_minus_C0'] = diff
    return res, ids_by_fold


def f3(x, sign=False):
    return '--' if x is None or not np.isfinite(x) else (f'{x:+.3f}' if sign else f'{x:.3f}')


def render(res):
    G = res['groups']; names = list(G)
    px = res['pixel_224_um']
    md = ['# Fidelity of the predicted element maps (protocol amendment 14, section 3.3)', '']
    if res['part'] != 'test':
        md += ['**Self-test on validation droplets, not for the paper.**', '']
    md += [f"{res['n_droplets']} droplets ({res['part']} part, folds {res['folds']}). Median size of a 224-px pixel: {px['horizontal_median']:.2f} um (horizontal), "
           f"{px['vertical_median']:.2f} um (vertical). Values: droplets, then folds, then seeds; intervals: recipe bootstrap, {res['n_boot']} draws.", '',
           'The ceiling is sqrt(split-half reliability) of the reference itself (checkerboard blocks of the raw EDS image). It assumes independent noise in the two '
           'halves; JPEG compression and the interpolation of the instrument make it too high, and artefacts shared by both halves are not reflected. It is '
           'interpreted only at sigma >= 2 (block 8: sigma >= 4); other values are marked with *.', '']
    if res.get('old_check'):
        md += ['## Check against the stored metrics (whole image, sigma 4, tolerance 0.005)', '',
               md_table(['run', 'fold', 'compared with', 'largest absolute difference'], [[c['run'], c['fold'], c['compared'], f"{c['max_abs_diff']:.5f}"] for c in res['old_check']])]
    show = ['Mg', 'S', 'Ca', 'Cl']
    for q, title, ceil_region in (('r_in', 'Correlation inside the reference droplet', 'in'), ('r_full', 'Correlation, whole image', 'full'),
                                  ('amplitude_ratio_in', 'Amplitude ratio inside the droplet, sd(prediction) / (sd(reference) sqrt(reliability)), only droplets with reliability >= 0.2', None)):
        md += [f'## {title}', '']
        for e in show:
            head = ['scale'] + (['ceiling'] if ceil_region else []) + [G[g]['label'] for g in names] + (['ours - C0 [95% CI]'] if 'main_minus_C0' in res else [])
            if q == 'amplitude_ratio_in': head += [f'n with value ({G[names[0]]["label"]})']
            body = []
            for l in LEVELS:
                row = [l]
                if ceil_region:
                    c = res['ceiling']['block4'][ceil_region][e][l]
                    row.append(f3(c['mean']) + ('' if c['interpreted'] else '*'))
                row += [f"{f3(G[g][q][e][l]['mean'])} [{f3(G[g][q][e][l]['ci95'][0])}, {f3(G[g][q][e][l]['ci95'][1])}]" for g in names]
                if 'main_minus_C0' in res:
                    d = res['main_minus_C0'][q][e][l]
                    row.append(f"{f3(d['delta'], True)} [{f3(d['ci95'][0], True)}, {f3(d['ci95'][1], True)}]")
                if q == 'amplitude_ratio_in': row.append(G[names[0]][q][e][l]['n'])
                body.append(row)
            md += [f'### {e}', '', md_table(head, body)]
    md += ['## Ratio of the in-droplet means (prediction / reference) by design level', '',
           'Cells: median [quartiles over the droplets]; in parentheses the 95% recipe-bootstrap interval of the median.', '']
    for salt, els in (('MgSO4', ['Mg', 'S']), ('CaCl2', ['Ca', 'Cl'])):
        levels = list(G[names[0]]['mean_ratio'][salt])
        for e in els:
            body = []
            for g in names:
                cells = [G[g]['mean_ratio'][salt][v][e] for v in levels]
                body.append([G[g]['label']] + [f"{f3(c['median'])} [{f3(c['q25'])}, {f3(c['q75'])}] ({f3(c['median_ci95'][0])}, {f3(c['median_ci95'][1])})" for c in cells])
            if 'main_minus_C0_mean_ratio' in res:
                cells = [res['main_minus_C0_mean_ratio'][salt][v][e] for v in levels]
                body.append(['ours - C0, difference of the medians [95% CI]'] + [f"{f3(c['delta'], True)} [{f3(c['ci95'][0], True)}, {f3(c['ci95'][1], True)}]" for c in cells])
            md += [f'### {e} by {salt} level (mM)', '', md_table(['model'] + levels, body)]
    md += ['## Ceiling inside the droplet by block size (sensitivity)', '',
           md_table(['element', 'block'] + LEVELS, [[e, b] + [f3(res['ceiling'][f'block{b}']['in'][e][l]['mean']) + ('' if res['ceiling'][f'block{b}']['in'][e][l]['interpreted'] else '*')
                                                                for l in LEVELS] for e in show for b in sorted(BLOCKS)])]
    md += ['## Droplet-element pairs excluded because the reference is constant', '',
           md_table(['region'] + ELEMENTS, [[r] + [res['constant_reference_excluded'][r][e] for e in ELEMENTS] for r in REGIONS])]
    return '\n'.join(md) + '\n'


def csv_rows(res):
    rows = []
    for g, node in res['groups'].items():
        for q in ('r_in', 'r_full', 'amplitude_ratio_in'):
            for e, lv in node[q].items():
                for l, v in lv.items():
                    rows.append([g, q, e, l, v['mean'], v['ci95'][0], v['ci95'][1], v['n']])
    for b, regions in res['ceiling'].items():
        for region, els in regions.items():
            for e, lv in els.items():
                for l, v in lv.items():
                    rows.append([f'ceiling_{b}', f'upper_{region}', e, l, v['mean'], v['ci95'][0], v['ci95'][1], v['n']])
    for q, els in res.get('main_minus_C0', {}).items():
        for e, lv in els.items():
            for l, v in lv.items():
                rows.append(['main_minus_C0', q, e, l, v['delta'], v['ci95'][0], v['ci95'][1], ''])
    for g, node in res['groups'].items():                            # column 'scale' holds the design level (mM) here
        for salt, cells in node['mean_ratio'].items():
            for level, els in cells.items():
                for e, v in els.items():
                    rows.append([g, f'mean_ratio_median_by_{salt}', e, level, v['median'], v['median_ci95'][0], v['median_ci95'][1], v['n']])
                    rows.append([g, f'mean_ratio_q25_by_{salt}', e, level, v['q25'], '', '', v['n']])
                    rows.append([g, f'mean_ratio_q75_by_{salt}', e, level, v['q75'], '', '', v['n']])
    for salt, cells in res.get('main_minus_C0_mean_ratio', {}).items():
        for level, els in cells.items():
            for e, v in els.items():
                rows.append(['main_minus_C0', f'mean_ratio_median_by_{salt}', e, level, v['delta'], v['ci95'][0], v['ci95'][1], ''])
    return rows


def cmd_analyse(args):
    part = 'val' if args.selftest else 'test'
    if args.selftest:
        require_inside_selftest(args.rows, args.out, args.export_dir)
        block_test_reads()
    else:
        if args.limit or args.runs_override or sorted(args.folds) != list(range(N_FOLDS)) or sorted(args.groups) != sorted(GROUPS):
            if args.stage != 'metrics':
                fail('the formal summary needs all groups and folds, no --limit and no --runs_override (those are for --selftest or --stage metrics)')
        require_lock(ROOT / 'results/rev_eval', None, None, False)
    meta = Meta(args.meta)
    run_group = {r: g for g in args.groups for r in (args.runs_override.get(g) or GROUPS[g]['runs'])}
    if args.stage in ('metrics', 'all'):
        for k in args.folds:
            compute_fold(k, part, list(run_group), args, run_group)
    if args.stage == 'metrics':
        return
    res, ids_by_fold = summarise(args, args.groups, args.folds, part, meta)
    ids_map = {k: list(ids_by_fold[i]) for i, k in enumerate(args.folds)}
    checks = []
    if args.limit:
        res['old_check_note'] = 'not run: --limit uses a subset of the droplets, the stored numbers cover whole folds'
    else:
        for g in args.groups:
            if g in ('main', 'pre896', 'pre448'):
                for run in (args.runs_override.get(g) or GROUPS[g]['runs']):
                    checks += old_check(g, run, args.folds, part, args, ids_map)
    res['old_check'] = checks
    bad = [c for c in checks if not c['max_abs_diff'] < OLD_TOL]
    res['old_check_passed'] = (not bad) if checks else None
    out = abs_path(args.out)
    if bad:
        write_json(out / 'map_fidelity_failed_check.json', dict(old_check=checks))
        fail(f'old-algorithm check failed ({len(bad)} of {len(checks)}), e.g. {bad[0]["run"]} fold {bad[0]["fold"]}: |diff| {bad[0]["max_abs_diff"]:.5f} >= {OLD_TOL}; '
             f'details in {out}/map_fidelity_failed_check.json')
    write_json(out / 'map_fidelity.json', res)
    write_text(out / 'map_fidelity.md', render(res))
    import csv
    import io
    buf = io.StringIO(); wr = csv.writer(buf)
    wr.writerow(['group', 'quantity', 'element', 'scale', 'value', 'ci_lo', 'ci_hi', 'n']); wr.writerows(csv_rows(res))
    write_text(out / 'map_fidelity.csv', buf.getvalue())
    worst = max((c['max_abs_diff'] for c in checks), default=float('nan'))
    print(f'old-algorithm check: {len(checks)} comparisons, largest difference {worst:.5f} (tolerance {OLD_TOL})')
    print(f'wrote {out}/map_fidelity.json, .md and .csv')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--folds', type=int, nargs='+', default=list(range(N_FOLDS)))
    common.add_argument('--results', default=DEFAULT_RESULTS)
    common.add_argument('--export_dir', default=DEFAULT_EXPORT)
    common.add_argument('--limit', type=int, default=0, help='self-test only: first N droplets of every fold')
    common.add_argument('--overwrite', action='store_true')
    common.add_argument('--selftest', action='store_true')
    common.add_argument('--threads', type=int, default=16)
    e = sub.add_parser('export', parents=[common])
    e.add_argument('--runs', nargs='+', required=True)
    e.add_argument('--parts', nargs='+', default=['test'], choices=list(PART_INDEX))
    e.add_argument('--save', nargs='+', default=['maps'], choices=['maps', 'dp', 'r4'],
                   help='maps: 8-transform mean 224 maps; dp: identity droplet mask; r4: only the sigma-4 correlations (always stored)')
    e.add_argument('--device', default='auto'); e.add_argument('--batch', type=int, default=8); e.add_argument('--workers', type=int, default=4)
    a = sub.add_parser('analyse', parents=[common])
    a.add_argument('--groups', nargs='+', default=list(GROUPS), choices=list(GROUPS))
    a.add_argument('--runs_override', action='append', default=[], metavar='GROUP=run1,run2', help='self-test / partial metrics runs only')
    a.add_argument('--upstream', nargs='*', default=DEFAULT_UPSTREAM, help='path templates {run} {fold} of maps written by other scripts (test part)')
    a.add_argument('--rows', default=DEFAULT_ROWS); a.add_argument('--out', default=DEFAULT_OUT)
    a.add_argument('--stage', default='all', choices=['metrics', 'summary', 'all'])
    a.add_argument('--chunk', type=int, default=25); a.add_argument('--n_boot', type=int, default=N_BOOT)
    a.add_argument('--meta')
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(args.threads, 16)))
    cv2.setNumThreads(0)
    if args.cmd == 'export':
        cmd_export(args)
    else:
        args.runs_override = {kv.split('=', 1)[0]: kv.split('=', 1)[1].split(',') for kv in args.runs_override}
        cmd_analyse(args)


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
