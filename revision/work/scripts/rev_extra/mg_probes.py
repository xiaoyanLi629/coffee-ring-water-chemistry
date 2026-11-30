#!/usr/bin/env python
"""Protocol amendment 14, section 3.4: two probes of where the Mg / S information sits. CPU only.

A. Linear (ridge) probes of the three salts from three feature sets of the element maps on the 224 grid
   (inside means + log area; inside / outside log ratios + log area; outside means only; eps = 1e-3), once from the
   reference EDS maps with the reference droplet mask and once from the predicted maps of the main model with its predicted
   droplet mask (each droplet's output as a test droplet, per seed).  Recipe 5-fold: standardisation on the training
   recipes, alpha in 10^-3 ... 10^3 chosen per salt on the validation recipes, fold-mean R^2.  Plus the within-fold
   element-wise correlation of the predicted and the reference inside / outside ratios.
B. Perturbations of the input of the first-submission reader of the true EDS maps (step3_oracle_maps, not retrained),
   with 8-fold test-time augmentation: original; Mg and S blurred (sigma 1, 2, 4, 8 px); Mg, S, or both replaced by the
   two means inside and outside the droplet (training mask mapped into the unregistered EDS grid with the inverse of the
   registration).  MgSO4 R^2 (fold mean) and its difference from the original with the recipe bootstrap.

Needs, from iv_run.py (main_recipe, test part): maps224.npz (augmentation-mean maps) and identity.npz (array 'droplet': the
identity-forward predicted droplet mask, dp > 0.5 at the model size).  Only if these are not available:
`map_fidelity.py export --runs main_recipe_s0 ... s4 --parts test --save maps dp` (the same quantities).

usage (cwd = revision/work):  python scripts/rev_extra/mg_probes.py
  -> per droplet results/rev_extra/mg_probes/, summary results/rev_eval_extra/mg_probes.{json,md,csv}
--selftest: validation droplets only (probes on a pseudo 5-fold split of them), outputs below revision/cache/_selftest_extra.
"""
import argparse
import csv
import datetime
import io
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import map_fidelity as MF  # noqa: E402  (same block; also puts src/ and scripts/rev/ on the path)
import cv2  # noqa: E402
from baselines.tta import DIHEDRAL, dihedral  # noqa: E402
from common.smooth import gblur  # noqa: E402
from data.constants import ELEMENTS  # noqa: E402
from data.dataset import CoffeeRingDataset  # noqa: E402
from data.splits import load_split  # noqa: E402
from eval_common import (N_BOOT, SALTS, EvalError, Group, Meta, bundle, ci_of, fail, md_table, protocol_info, recipe_of,  # noqa: E402
                         recipe_resamples, require_lock, sha256, write_json)

ROOT = MF.ROOT
VERSION = 'mg-1'
EPS = 1e-3
GRID = MF.GRID
ALPHAS = [10.0 ** k for k in range(-3, 4)]
FEATURE_SETS = {'inside': 'inside means (log) + log area', 'ratio': 'inside / outside log ratios + log area', 'outside': 'outside means (log) only'}
MAIN_RUNS = [f'main_recipe_s{i}' for i in range(5)]
# identity-forward predicted droplet masks written by iv_run.py (test part only): array 'droplet' (N,H,H) bool, 'sample_ids'
DEFAULT_MASKS = ['results/rev_extra/{run}/fold{fold}/identity.npz']
READER_DIR = '../../results/cv5/step3_oracle_maps'               # first submission, read only
READER_TTA = 'results/cv5_tta/step3_oracle_maps'                 # written by tta_reference.py (compared if present)
READER_SIZE = 224
MG, S = ELEMENTS.index('Mg'), ELEMENTS.index('S')
CONDITIONS = [('original', None, ()), ('blur1', 1, (MG, S)), ('blur2', 2, (MG, S)), ('blur4', 4, (MG, S)), ('blur8', 8, (MG, S)),
              ('flat_Mg', 'flat', (MG,)), ('flat_S', 'flat', (S,)), ('flat_Mg_S', 'flat', (MG, S))]
COND_TEXT = {'original': 'original maps', 'blur1': 'Mg and S blurred, sigma 1', 'blur2': 'Mg and S blurred, sigma 2', 'blur4': 'Mg and S blurred, sigma 4',
             'blur8': 'Mg and S blurred, sigma 8', 'flat_Mg': 'Mg replaced by inside / outside means', 'flat_S': 'S replaced by inside / outside means',
             'flat_Mg_S': 'Mg and S replaced by inside / outside means'}
TOL_MEAN, TOL_MAX = 0.02, 0.5                                    # protocol 0.3 item 5, in training-fold SDs
CAVEATS = ['读出器没有重训，模糊和压平后的输入偏离其训练分布，指标变化同时包含分布偏移。',
           '液滴内外比值特征假设逐图灰度拉伸只是乘性缩放，该前提未核实，核实前不写成机制解释。']


# ---------------------------------------------------------------- features
def region_means(maps, mask):
    """maps (N,7,224,224), mask (N,224,224) bool -> mean inside (N,7), mean outside (N,7), mask pixels (N,); 0 for an empty region."""
    x = torch.as_tensor(maps).double(); m = torch.as_tensor(mask)[:, None].double()
    inside = (x * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1)
    outside = (x * (1 - m)).sum((2, 3)) / (1 - m).sum((2, 3)).clamp(min=1)
    return inside.numpy(), outside.numpy(), m.sum((1, 2, 3)).numpy()


def feature_matrix(name, inside, outside, area):
    li, lo = np.log(inside + EPS), np.log(outside + EPS)
    la = np.log(np.maximum(area, 1))[:, None]
    if name == 'inside': return np.concatenate([li, la], 1)
    if name == 'ratio': return np.concatenate([li - lo, la], 1)
    if name == 'outside': return lo
    raise ValueError(name)


def cached_features(args, name, signature, ids, compute):
    """(inside, outside, area) of one source and fold, kept in <rows>/features/<name>.npz while the signature holds."""
    path = MF.abs_path(args.rows) / 'features' / f'{name}.npz'
    if path.is_file() and not args.overwrite:
        with np.load(path) as z:
            if str(z['signature']) == signature and [str(s) for s in z['sample_ids']] == ids:
                return z['inside'], z['outside'], z['area']
    inside, outside, area = compute()
    MF.save_npz(path, compressed=True, signature=np.array(signature), sample_ids=np.array(ids), inside=inside, outside=outside, area=area)
    return inside, outside, area


def reference_features(parts, args):
    """parts: list of (fold, part) -> {id: (inside, outside, area)} from the reference EDS maps and the reference droplet mask."""
    out = {}
    for fold, part in parts:
        ds, ids = MF.fold_dataset(fold, part, MF.SIZE_REF, args.limit)

        def compute():
            maps = torch.stack([MF.pool_to_grid(MF.eds_target(ds, i)) for i in range(len(ids))])
            return region_means(maps, torch.stack([MF.reference_mask(s) for s in ids]))

        sig = f'{VERSION}:{sha256(ROOT / MF.EDS_ALIGN)[:16]}:{MF.TARGET_DIR}'
        for s, a, b, c in zip(ids, *cached_features(args, f'{part}_reference_fold{fold}', sig, ids, compute)):
            out[s] = (a, b, c)
    return out


def find_mask(run, fold, part, export_dir, upstream):
    """the file that holds the identity-forward predicted droplet masks of a run-fold -> (path, array name): the files of
    iv_run.py first (test part only), then the export of map_fidelity.py."""
    cands = [(MF.abs_path(t.format(run=run, fold=fold, part=part)), 'droplet') for t in (upstream if part == 'test' else [])]
    cands.append((MF.abs_path(export_dir) / run / f'fold{fold}' / f'{part}.npz', 'dp_id'))
    for path, key in cands:
        if path.is_file():
            with np.load(path) as z:
                if key in z.files:
                    return path, key
    fail(f'no predicted droplet mask for {run} fold {fold} {part}; looked at {[str(p) for p, _ in cands]}; '
         f'run `map_fidelity.py export --runs {run} --parts {part} --save dp`')


def load_masks(path, key, ids):
    """-> (N,224,224) bool in the order of `ids`. A pixel belongs to the droplet if more than half of the model-size pixels it
    covers have dp > 0.5 (iv_run.py stores the binary mask at model size, the export its 224 average)."""
    with np.load(path) as z:
        zids = [str(s) for s in z['sample_ids']]
        if sorted(zids) != sorted(ids):
            fail(f'{path}: droplets differ from the fold ({len(zids)} in file, {len(ids)} expected)')
        pos = {s: i for i, s in enumerate(zids)}
        m = z[key][[pos[s] for s in ids]]
    if m.ndim != 3 or m.shape[1] != m.shape[2] or m.shape[1] % GRID:
        fail(f'{path}: droplet masks have shape {m.shape}')
    if m.shape[1] == GRID:
        return m.astype(np.float32) > 0.5
    return np.concatenate([(MF.pool_to_grid(torch.from_numpy(m[i:i + 25].astype(np.float32))) > 0.5).numpy() for i in range(0, len(m), 25)])


def predicted_features(run, parts, args):
    """predicted maps (8-transform mean) with the identity-forward predicted droplet mask of one run."""
    out, files = {}, []
    for fold, part in parts:
        _, ids = MF.fold_dataset(fold, part, GRID, args.limit)
        path = MF.find_maps(run, fold, part, args.export_dir, args.upstream)[0]
        dpath, dkey = find_mask(run, fold, part, args.export_dir, args.mask_upstream)

        def compute():
            maps = MF.load_maps(run, fold, part, ids, args.export_dir, args.upstream)[0]
            return region_means(maps, load_masks(dpath, dkey, ids))

        sig = f'{VERSION}:{MF.file_sig(path)}:{MF.file_sig(dpath)}'
        files += [str(path), str(dpath)]
        for s, a, b, c in zip(ids, *cached_features(args, f'{part}_{run}_fold{fold}', sig, ids, compute)):
            out[s] = (a, b, c)
    return out, sorted(set(files))


def stack_features(F, ids):
    return tuple(np.stack([F[s][j] for s in ids]) for j in range(3))


# ---------------------------------------------------------------- ridge probes
def ridge_predict(Xtr, ytr, Xte, alpha):
    """ridge with unpenalised intercept; features standardised with the training mean and SD. y (N,)."""
    mu = Xtr.mean(0); sd = Xtr.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    am = A.mean(0); ym = ytr.mean()
    A = A - am; B = B - am
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ym))
    return ym + B @ w


def probe_fold(X, Y, tr, va, te):
    """X (N,p), Y (N,3), index arrays -> per salt: chosen alpha, test R^2, test predictions."""
    alphas, r2, pred = [], [], np.empty((len(te), Y.shape[1]))
    for j in range(Y.shape[1]):
        mse = [float(((ridge_predict(X[tr], Y[tr, j], X[va], a) - Y[va, j]) ** 2).mean()) for a in ALPHAS]
        a = ALPHAS[int(np.argmin(mse))]
        p = ridge_predict(X[tr], Y[tr, j], X[te], a)
        tot = float(((Y[te, j] - Y[te, j].mean()) ** 2).sum())
        r2.append(1 - float(((p - Y[te, j]) ** 2).sum()) / tot if tot > 1e-9 else float('nan'))
        alphas.append(a); pred[:, j] = p
    return alphas, r2, pred


def probe_splits(args, meta):
    """-> list of (train ids, val ids, test ids). Formal: the recipe folds. Self-test: the validation recipes of the first
    requested fold, dealt into a pseudo 5-fold split (3 groups train, 1 val, 1 test)."""
    if not args.selftest:
        out = []
        for k in range(MF.N_FOLDS):
            out.append(tuple(MF.fold_dataset(k, p, GRID)[1] for p in ('train', 'val', 'test')))
        return out
    _, ids = MF.fold_dataset(args.folds[0], 'val', GRID, args.limit)
    rec = recipe_of(ids); u = np.unique(rec)
    group = {r: i % 5 for i, r in enumerate(u)}
    g = np.array([group[r] for r in rec]); ids = np.array(ids)
    return [(list(ids[~np.isin(g, [k, (k + 1) % 5])]), list(ids[g == (k + 1) % 5]), list(ids[g == k])) for k in range(5) if (g == k).any()]


def probes(args, meta):
    splits = probe_splits(args, meta)
    all_ids = sorted(set(i for s in splits for part in s for i in part))
    if args.selftest:
        parts = [(args.folds[0], 'val')]
    else:
        parts = [(k, 'test') for k in range(MF.N_FOLDS)]
        test_ids = [i for s in splits for i in s[2]]
        if sorted(test_ids) != all_ids or len(test_ids) != len(set(test_ids)):
            fail('the test folds of the recipe split do not cover every droplet exactly once')
    sources = [('reference', None)] + [(f'predicted, {r}', r) for r in args.runs]
    feats, files = {}, {}
    for label, run in sources:
        t0 = time.time()
        if run is None:
            feats[label] = reference_features(parts, args)
        else:
            feats[label], files[run] = predicted_features(run, parts, args)
        missing = set(all_ids) - set(feats[label])
        if missing: fail(f'{label}: no features for {len(missing)} droplets')
        print(f'features: {label}, {len(feats[label])} droplets, {time.time() - t0:.0f}s', flush=True)
    Y = meta.salts(all_ids); index = {s: i for i, s in enumerate(all_ids)}
    saved = dict(sample_ids=np.array(all_ids), salts_true=Y)
    results = {}
    for label, run in sources:
        inside, outside, area = stack_features(feats[label], all_ids)
        key = 'reference' if run is None else run
        saved.update({f'{key}__inside': inside, f'{key}__outside': outside, f'{key}__area': area})
        node = dict(n_empty_mask=int((area < 1).sum()), n_full_mask=int((area > GRID * GRID - 1).sum()))
        for name in FEATURE_SETS:
            X = feature_matrix(name, inside, outside, area)
            folds = []
            for tr, va, te in splits:
                it, iv, ie = (np.array([index[s] for s in ids]) for ids in (tr, va, te))
                alphas, r2, pred = probe_fold(X, Y, it, iv, ie)
                folds.append(dict(alpha=alphas, R2=r2, n=[len(it), len(iv), len(ie)]))
                col = saved.setdefault(f'{key}__{name}__pred', np.full((len(all_ids), 3), np.nan))
                col[ie] = pred
            node[name] = dict(R2={s: float(np.mean([f['R2'][j] for f in folds])) for j, s in enumerate(SALTS)},
                              alpha={s: [f['alpha'][j] for f in folds] for j, s in enumerate(SALTS)},
                              fold_R2={s: [f['R2'][j] for f in folds] for j, s in enumerate(SALTS)})
        results[key] = node
    # predicted maps: mean over the seeds
    summary = {}
    for name in FEATURE_SETS:
        summary[name] = dict(reference=results['reference'][name]['R2'],
                             predicted={s: float(np.mean([results[r][name]['R2'][s] for r in args.runs])) for s in SALTS},
                             predicted_seeds={r: results[r][name]['R2'] for r in args.runs})
    # element-wise correlation of the inside / outside log ratios, within each test fold
    corr = {}
    ref_in, ref_out, _ = stack_features(feats['reference'], all_ids)
    ref_ratio = np.log(ref_in + EPS) - np.log(ref_out + EPS)
    per = []
    for label, run in sources[1:]:
        i_, o_, _ = stack_features(feats[label], all_ids)
        ratio = np.log(i_ + EPS) - np.log(o_ + EPS)
        c = np.full((len(splits), 7), np.nan)
        for f, (_, _, te) in enumerate(splits):
            ie = np.array([index[s] for s in te])
            for e in range(7):
                a, b = ratio[ie, e], ref_ratio[ie, e]
                if a.std() > 1e-12 and b.std() > 1e-12: c[f, e] = np.corrcoef(a, b)[0, 1]
        per.append(c)
    per = np.stack(per)                                          # (seeds, folds, 7)
    for e, el in enumerate(ELEMENTS):
        v = per[:, :, e]
        corr[el] = dict(r=float(np.nanmean(np.nanmean(v, 1))), per_fold=[float(x) for x in np.nanmean(v, 0)], n_folds_undefined=int(np.isnan(v).sum()))
    return dict(n_droplets=len(all_ids), runs=list(args.runs), alphas=ALPHAS, feature_sets=FEATURE_SETS, eps=EPS, summary=summary,
                per_source=results, ratio_correlation=corr, map_files=files), saved


# ---------------------------------------------------------------- reader perturbations
def unregistered_maps(fold, part, limit):
    """input of the reader: raw (unregistered) EDS at 224, threshold and scaling of the dataset -> (ids, x (N,7,224,224), targets (N,7))."""
    keys = load_split(ROOT / MF.SPLIT_FILE, fold)[MF.PART_INDEX[part]]
    ds = CoffeeRingDataset(str(ROOT / 'data'), keys, (READER_SIZE, READER_SIZE), augment=False)
    ds.samples.sort(key=MF.sid_of)
    if limit: ds.samples = ds.samples[:limit]
    x = torch.stack([torch.from_numpy(np.ascontiguousarray(ds._eds_stack(s['eds'], None))).permute(2, 0, 1).float().clamp_(0, 1) for s in ds.samples])
    y = np.array([s['conc'] for s in ds.samples], np.float32)
    return [MF.sid_of(s) for s in ds.samples], x, y


def registration():
    reg = json.loads((ROOT / MF.EDS_ALIGN).read_text())
    return {r['rep']: r['use'] for r in reg['droplets']}


def inverse_registration(drop, align):
    """droplet mask in the SEM frame (448) -> float mask on the 758 x 1010 registration grid of the unregistered EDS frame.
    The registration is x_sem = s * x_eds + t on that grid, so the EDS-frame mask at x is the SEM-frame mask at s * x + t."""
    m = cv2.resize(drop.astype(np.float32), (1010, 758), interpolation=cv2.INTER_LINEAR)
    M = np.float32([[align['s'], 0, align['tx']], [0, align['s'], align['ty']]])
    return cv2.warpAffine(m, M, (1010, 758), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def mask_to_eds_grid(drop, align, size=READER_SIZE):
    """bool (size, size) droplet mask of the unregistered EDS input of the reader."""
    return cv2.resize(inverse_registration(drop, align), (size, size), interpolation=cv2.INTER_AREA) > 0.5


def eds_frame_masks(ids, reg):
    out = []
    for sid in ids:
        name = MF.target_name(sid)
        with np.load(ROOT / MF.TARGET_DIR / f'{name}.npz') as z:
            drop = z['drop_hull']
        out.append(mask_to_eds_grid(drop, reg[name.replace('__', '/')]))
    return torch.from_numpy(np.stack(out))


def perturb(x, mask, kind, channels):
    """x (N,7,224,224) reader maps, mask (N,224,224) bool."""
    if kind is None:
        return x
    y = x.clone(); ch = list(channels)
    if kind == 'flat':
        m = mask[:, None].float()
        sel = x[:, ch]
        inside = (sel * m).sum((2, 3), keepdim=True) / m.sum((2, 3), keepdim=True).clamp(min=1)
        outside = (sel * (1 - m)).sum((2, 3), keepdim=True) / (1 - m).sum((2, 3), keepdim=True).clamp(min=1)
        y[:, ch] = torch.where(mask[:, None], inside, outside)
    else:
        y[:, ch] = gblur(x[:, ch], kind)
    return y


def load_reader(fold, reader_dir):
    from cbm.model import ConceptRegressor
    path = MF.abs_path(reader_dir) / f'fold{fold}' / 'best.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['mode'] != 'oracle_maps' or ck['use_sem'] or ck['concept_channels'] != 14 or int(ck['args']['fold']) != fold:
        fail(f'{path}: not the maps-only reader of fold {fold}')
    MF.check_recipe_split(ck['args']['split'], str(path))
    model = ConceptRegressor(use_sem=False, concept_channels=14, pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    return model.eval(), ck, path


@torch.no_grad()
def reader_predict(model, maps, batch=32):
    """maps (N,7,224,224) -> (identity prediction, 8-transform mean) in mM, float32 as in the original script."""
    plain, avg = [], []
    for i in range(0, len(maps), batch):
        x = torch.cat([maps[i:i + batch], torch.zeros_like(maps[i:i + batch])], 1)
        p0 = model(None, x)
        acc = [p0] + [model(None, dihedral(x, k, fl)) for k, fl in DIHEDRAL[1:]]
        plain.append(p0); avg.append(torch.stack(acc).mean(0))
    return torch.cat(plain).numpy(), torch.cat(avg).numpy()


def train_sd(fold, meta):
    keys = load_split(ROOT / MF.SPLIT_FILE, fold)[0]
    rows = [r for r in meta.rows.values() if (int(r['table']), int(r['sample'])) in set(keys)]
    y = np.array([[float(r[f'{e}_mM']) for e in ELEMENTS] for r in rows])
    return y.std(0, ddof=1)


def reader_fold(fold, part, args, meta, reg, rows_dir):
    """predictions of every condition for one fold, cached in <rows>/reader_<part>_fold<k>.npz after the reproduction check."""
    out = rows_dir / f'reader_{part}_fold{fold}.npz'
    model, ck, ck_path = load_reader(fold, args.reader_dir)
    sig = f'{VERSION}:{MF.file_sig(ck_path)}:{part}:{args.limit}'
    if out.is_file() and not args.overwrite:
        with np.load(out) as z:
            if str(z['signature']) == sig:
                return {k: z[k] for k in z.files}
    t0 = time.time()
    ids, x, y = unregistered_maps(fold, part, args.limit)
    mask = eds_frame_masks(ids, reg)
    arrays = dict(signature=np.array(sig), sample_ids=np.array(ids), target=y,
                  mask_pixels=mask.flatten(1).sum(1).numpy())
    for name, kind, ch in CONDITIONS:
        plain, avg = reader_predict(model, perturb(x, mask, kind, ch))
        arrays[f'pred__{name}'] = avg
        if name == 'original':
            arrays['pred_identity'] = plain
    # reproduction check of the identity forward (protocol 0.3 item 5) before anything is reported
    if part == 'test':
        stored = MF.abs_path(args.reader_dir) / f'fold{fold}' / 'pred_test.npz'
        with np.load(stored) as z:
            pos = {str(s): i for i, s in enumerate(z['sample_ids'])}
            if sorted(pos) != sorted(ids): fail(f'{stored}: droplets differ from fold {fold}')
            ref = z['pred_point'][[pos[s] for s in ids]]
        d = np.abs(arrays['pred_identity'] - ref) / train_sd(fold, meta)
        rep = dict(compared='stored pred_test.npz (identity forward)', mean_abs_diff_sd=float(d.mean()), max_abs_diff_sd=float(d.max()))
        ok = rep['mean_abs_diff_sd'] <= TOL_MEAN and rep['max_abs_diff_sd'] <= TOL_MAX
    else:
        from utils.unified_metrics import step3_metrics
        m = step3_metrics(arrays['pred_identity'], y)
        keys = [f'{e}_r2' for e in ELEMENTS] + ['mean_R2']
        d = max(abs(float(m[k]) - float(ck['val'][k])) for k in keys)
        if args.limit:
            rep, ok = dict(compared='not checked: --limit'), True
        else:
            rep = dict(compared='validation R2 stored in the checkpoint', max_abs_R2_diff=float(d)); ok = d < 1e-3
    if not ok:
        fail(f'reader fold {fold} {part}: reproduction check failed: {rep}')
    arrays['reproduction'] = np.array(json.dumps(rep))
    MF.save_npz(out, compressed=True, **arrays)
    print(f'reader fold {fold} {part}: {len(ids)} droplets, {rep}, {time.time() - t0:.0f}s', flush=True)
    return arrays


def reader_study(args, meta, rows_dir):
    part = 'val' if args.selftest else 'test'
    folds = args.folds if args.selftest else list(range(MF.N_FOLDS))
    reg = registration()
    data = [reader_fold(k, part, args, meta, reg, rows_dir) for k in folds]
    groups = {}
    for name, _, _ in CONDITIONS:
        preds = [[([str(s) for s in d['sample_ids']], d[f'pred__{name}'].astype(np.float64), d['target'].astype(np.float64)) for d in data]]
        groups[name] = Group.build(name, [[(np.array(i), p, t) for i, p, t in preds[0]]], ['step3_oracle_maps'])
    g0 = groups['original']
    if np.abs(np.concatenate(g0.Y)[:, :3] - meta.salts(np.concatenate(g0.ids))).max() > 1e-4:
        fail('reader targets disagree with the recipe concentrations')
    R = recipe_resamples(g0.ids, args.n_boot)
    mg = SALTS.index('MgSO4')
    boot = {n: np.array([bundle(g, 'fold', idx)[0][:, mg].mean() for idx in R]) for n, g in groups.items()}
    out = {}
    for name, g in groups.items():
        r2 = float(bundle(g, 'fold')[0][:, mg].mean())
        node = dict(label=COND_TEXT[name], R2_MgSO4=r2)
        if name != 'original':
            node['minus_original'] = dict(delta=r2 - out['original']['R2_MgSO4'], ci95=ci_of(boot[name] - boot['original'])[0])
        out[name] = node
    tta_check = []
    if part == 'test':
        for k, d in zip(folds, data):
            f = ROOT / READER_TTA / f'fold{k}' / 'pred_test_tta.npz'
            if f.is_file():
                with np.load(f) as z:
                    pos = {str(s): i for i, s in enumerate(z['sample_ids'])}
                    other = z['pred'][[pos[str(s)] for s in d['sample_ids']]]
                tta_check.append(dict(fold=k, max_abs_diff_mM=float(np.abs(other - d['pred__original']).max())))
    mask_px = np.concatenate([d['mask_pixels'] for d in data])
    return dict(part=part, folds=folds, n_droplets=int(len(mask_px)), conditions=out, n_empty_or_full_mask=int(((mask_px < 1) | (mask_px > READER_SIZE ** 2 - 1)).sum()),
                mask_fraction_median=float(np.median(mask_px) / READER_SIZE ** 2), reproduction=[json.loads(str(d['reproduction'])) for d in data],
                agreement_with_tta_reference=tta_check or 'results/cv5_tta/step3_oracle_maps not present', caveats=CAVEATS)


# ---------------------------------------------------------------- output
def render(res):
    md = ['# Where the Mg / S information sits (protocol amendment 14, section 3.4)', '']
    if res['selftest']:
        md += ['**Self-test on validation droplets (pseudo split), not for the paper.**', '']
    if 'probes' in res:
        p = res['probes']
        md += [f"## Ridge probes of the three salts ({p['n_droplets']} droplets, recipe 5-fold, fold-mean R2)", '',
               md_table(['features', 'source'] + [f'R2 {s}' for s in SALTS],
                        [[p['feature_sets'][n], src] + [f"{p['summary'][n][key][s]:.3f}" for s in SALTS]
                         for n in p['feature_sets'] for src, key in (('reference EDS, reference mask', 'reference'), ('predicted maps, predicted mask (mean of seeds)', 'predicted'))]),
               '## Predicted against reference inside / outside log ratio: Pearson r within test folds (mean over folds and seeds)', '',
               md_table(ELEMENTS, [[f"{p['ratio_correlation'][e]['r']:.3f}" for e in ELEMENTS]])]
    if 'reader' in res:
        r = res['reader']
        md += [f"## Perturbed input of the reader of the true EDS maps ({r['n_droplets']} droplets, 8-fold augmentation, fold-mean MgSO4 R2)", '',
               md_table(['input', 'R2 MgSO4', 'difference from original [95% CI]'],
                        [[v['label'], f"{v['R2_MgSO4']:.3f}", '--' if 'minus_original' not in v else
                          f"{v['minus_original']['delta']:+.3f} [{v['minus_original']['ci95'][0]:+.3f}, {v['minus_original']['ci95'][1]:+.3f}]"] for v in r['conditions'].values()])]
        md += ['结论限定：'] + [f'- {c}' for c in r['caveats']]
    return '\n'.join(md) + '\n'


def csv_text(res):
    buf = io.StringIO(); wr = csv.writer(buf)
    wr.writerow(['analysis', 'item', 'source', 'salt_or_element', 'value', 'ci_lo', 'ci_hi'])
    p = res.get('probes')
    if p:
        for n, node in p['summary'].items():
            for s in SALTS:
                wr.writerow(['probe_R2', n, 'reference', s, node['reference'][s], '', ''])
                wr.writerow(['probe_R2', n, 'predicted_seed_mean', s, node['predicted'][s], '', ''])
                for run, v in node['predicted_seeds'].items():
                    wr.writerow(['probe_R2', n, run, s, v[s], '', ''])
        for e, v in p['ratio_correlation'].items():
            wr.writerow(['ratio_correlation', 'inside_outside_log_ratio', 'predicted_vs_reference', e, v['r'], '', ''])
    r = res.get('reader')
    if r:
        for name, v in r['conditions'].items():
            wr.writerow(['reader_R2', name, 'step3_oracle_maps', 'MgSO4', v['R2_MgSO4'], '', ''])
            if 'minus_original' in v:
                wr.writerow(['reader_R2_minus_original', name, 'step3_oracle_maps', 'MgSO4', v['minus_original']['delta'], *v['minus_original']['ci95']])
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--parts', nargs='+', default=['probes', 'reader'], choices=['probes', 'reader'])
    ap.add_argument('--runs', nargs='+', default=MAIN_RUNS, help='main-model runs for the predicted maps')
    ap.add_argument('--export_dir', default=MF.DEFAULT_EXPORT)
    ap.add_argument('--upstream', nargs='*', default=MF.DEFAULT_UPSTREAM, help='path templates {run} {fold} of maps written by other scripts')
    ap.add_argument('--mask_upstream', nargs='*', default=DEFAULT_MASKS, help='path templates of the identity droplet masks of iv_run.py (test part)')
    ap.add_argument('--reader_dir', default=READER_DIR)
    ap.add_argument('--rows', default='results/rev_extra/mg_probes'); ap.add_argument('--out', default=MF.DEFAULT_OUT)
    ap.add_argument('--folds', type=int, nargs='+', default=[0], help='self-test only')
    ap.add_argument('--limit', type=int, default=0, help='self-test only')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--meta')
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(args.threads, 16)))
    cv2.setNumThreads(0)
    if args.selftest:
        MF.require_inside_selftest(args.rows, args.out, args.export_dir)
        MF.block_test_reads()
    else:
        if args.limit or sorted(args.runs) != sorted(MAIN_RUNS):
            fail('--limit and other --runs are for --selftest only')
        require_lock(ROOT / 'results/rev_eval', None, None, False)
    meta = Meta(args.meta)
    rows_dir = MF.abs_path(args.rows); out = MF.abs_path(args.out)
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), version=VERSION, protocol=protocol_info(),
               selftest=args.selftest, n_boot=args.n_boot)
    if 'reader' in args.parts:
        res['reader'] = reader_study(args, meta, rows_dir)
    if 'probes' in args.parts:
        res['probes'], saved = probes(args, meta)
        MF.save_npz(rows_dir / 'probe_features.npz', compressed=True, **saved)
    stem = 'mg_probes' if len(args.parts) == 2 else f"mg_probes_{args.parts[0]}"
    write_json(out / f'{stem}.json', res)
    MF.write_text(out / f'{stem}.md', render(res))
    MF.write_text(out / f'{stem}.csv', csv_text(res))
    if 'reader' in res:
        for name, v in res['reader']['conditions'].items():
            d = v.get('minus_original')
            print(f"reader {name:10s} R2 MgSO4 {v['R2_MgSO4']:.4f}" + (f"  diff {d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else ''))
    if 'probes' in res:
        for n, node in res['probes']['summary'].items():
            print(f'probe {n:8s} ' + ' | '.join(f"{k} " + ' '.join(f"{node[k][s]:.3f}" for s in SALTS) for k in ('reference', 'predicted')))
    print(f'wrote {out}/{stem}.json, .md and .csv')
    return res


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
