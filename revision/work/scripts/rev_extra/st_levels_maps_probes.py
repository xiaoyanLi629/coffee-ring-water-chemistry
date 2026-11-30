#!/usr/bin/env python
"""Self-tests of eval_levels.py, map_fidelity.py and mg_probes.py (protocol amendment 14, sections 3.2 - 3.4).

Synthetic inputs, training droplets and validation folds only; no test prediction, test map or test metric is read, and
everything is written below revision/cache/_selftest_extra/levels_maps_probes/. CPU only.

usage (cwd = revision/work):
  python scripts/rev_extra/st_levels_maps_probes.py export          # validation maps of fold 0 (about 10 CPU minutes)
  python scripts/rev_extra/st_levels_maps_probes.py unit synth      # eval_levels on formulas and on a synthetic result tree
  python scripts/rev_extra/st_levels_maps_probes.py levels_val maps_unit maps_synth maps_val probes_masks probes_unit probes_synth probes_val guard
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''                           # the GPUs of this server are not used
os.environ.setdefault('OMP_NUM_THREADS', '16')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import eval_levels as LV  # noqa: E402
import map_fidelity as MF  # noqa: E402
import mg_probes as MG  # noqa: E402
from common.smooth import gblur  # noqa: E402
from data.constants import ELEMENTS  # noqa: E402
from eval_common import SALTS, Group, Meta, Split, bundle, recipe_resamples, to_salts  # noqa: E402

ROOT = MF.ROOT
S = MF.SELFTEST / 'levels_maps_probes'
PY = [sys.executable, '-W', 'ignore']
HERE = Path(__file__).resolve().parent
RESULTS = {}


def check(name, cond, detail=''):
    RESULTS[name] = dict(passed=bool(cond), detail=str(detail))
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)


def run(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, 'w') as f:
        rc = subprocess.run(PY + [str(HERE / args[0])] + [str(a) for a in args[1:]], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t0


def tail(log, n=6):
    return ' / '.join(Path(log).read_text().strip().splitlines()[-n:])


# ---------------------------------------------------------------- eval_levels: formulas
def t_unit():
    rng = np.random.default_rng(1)
    bad = 0
    for n in list(range(1, 130)) + [499, 500, 625]:
        x = rng.random(n)
        for pct in (80, 90, 95):
            k = min(math.ceil(Fraction((n + 1) * pct, 100)), n)
            bad += LV.conformal_quantile(x, pct) != np.sort(x)[k - 1]
    check('levels.conformal_quantile equals the exact order statistic', bad == 0, f'{bad} mismatches')
    # coverage on exchangeable synthetic residuals is close to nominal
    Pf, Yf = [], []
    for f in range(5):
        Y = np.array(LV.SALT_LEVELS['NaHCO3'])[rng.integers(0, 5, (4000,))]
        Y = np.stack([Y, np.array(LV.SALT_LEVELS['CaCl2'])[rng.integers(0, 5, 4000)], Y], 1)
        Pf.append((Y + rng.normal(0, 0.2, Y.shape))[None]); Yf.append(Y)
    for pct in (80, 90, 95):
        c = LV.coverage(Pf, Yf, pct)
        v = [c[s]['coverage'] for s in SALTS]
        check(f'levels.coverage close to {pct}% on exchangeable data', max(abs(a - pct / 100) for a in v) < 0.01, np.round(v, 4).tolist())
    Y = np.concatenate(Yf); P = np.concatenate(Pf, 1)
    P = np.concatenate([P, P + 0.1], 0)
    rows = LV.level_rows(P, Y)
    m = Y[:, 2] == 2.0
    e = P[:, m, 2] - 2.0
    r = rows['MgSO4']['2']
    check('levels.level_rows equals brute force', abs(r['bias'] - e.mean()) < 1e-12 and abs(r['MAE'] - np.abs(e).mean()) < 1e-12 and
          abs(r['RMSE'] - np.mean([np.sqrt((v ** 2).mean()) for v in e])) < 1e-12 and abs(r['resid_q90'] - np.mean([np.percentile(v, 90) for v in e])) < 1e-12 and r['n'] == m.sum())
    sl = LV.slopes(P, Y)['CaCl2']
    a = np.mean([np.polyfit(Y[:, 1], p[:, 1], 1)[0] for p in P]); b = np.mean([np.polyfit(p[:, 1], Y[:, 1], 1)[0] for p in P])
    check('levels.slopes equal numpy.polyfit', abs(sl['pred_on_true']['slope'] - a) < 1e-9 and abs(sl['true_on_pred']['slope'] - b) < 1e-9)
    q = LV.quintiles(P, Y)['NaHCO3']
    srt = np.sort(P[0, :, 0]); srt1 = np.sort(P[1, :, 0])
    check('levels.quintiles', abs(q['mean_pred'][0] - (srt[:4000].mean() + srt1[:4000].mean()) / 2) < 1e-9 and sum(q['n']) == len(Y) and np.all(np.diff(q['mean_pred']) > 0))
    yv = rng.choice([0.25, 0.5, 1.0, 2.0], 400); pv = 0.3 + 0.6 * yv + rng.normal(0, 1e-6, 400); pt = 0.3 + 0.6 * np.array([0.25, 2.0])
    lin = LV.recalibrate('linear', pv, yv, pt); inv = LV.recalibrate('inverse', pv, yv, pt); iso = LV.recalibrate('isotonic', pv, yv, pt)
    check('levels.recalibrate recovers an affine distortion', np.allclose(lin, [0.25, 2.0], atol=1e-4) and np.allclose(inv, [0.25, 2.0], atol=1e-4) and np.allclose(iso, [0.25, 2.0], atol=1e-3), (lin, inv, iso))
    noisy = yv + rng.normal(0, 0.5, 400)
    s_l = LV.ols(yv, LV.recalibrate('linear', noisy, yv, noisy))[1]; s_i = LV.ols(yv, LV.recalibrate('inverse', noisy, yv, noisy))[1]
    check('levels.recalibrate: inverse regression removes the shrinkage, linear calibration does not', abs(s_i - 1) < 1e-9 and s_l < 0.9, (s_l, s_i))
    ids = np.array([f'T1_S{r}_{k}_rep' for r in range(1, 401) for k in range(1, 6)])
    shared = np.repeat(rng.normal(0, 1, 400), 5)[None]; indep = rng.normal(0, 1, (1, 2000))
    a, per = LV.shared_share(ids, shared); b, _ = LV.shared_share(ids, indep)
    check('levels.shared_share: 1 for shared errors, about 1/5 for independent errors', abs(a - 1) < 1e-12 and abs(b - 0.2) < 0.03 and per == 5, (a, b))


# ---------------------------------------------------------------- eval_levels: synthetic result tree
def to_elements(s):
    na, ca, mg = s[:, 0], s[:, 1], s[:, 2]
    return np.stack([na, ca, 2 * ca + 0.5, mg + 0.25, na, 3 * na + 4 * mg, mg], 1)


def t_synth():
    base = S / 'levels_synth'
    if base.exists():
        import shutil
        shutil.rmtree(base)
    meta = Meta()
    cfg_splits = {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json'}
    splits = {t: Split(t, p, meta) for t, p in cfg_splits.items()}
    res, old, tta, cdir = base / 'results', base / 'old_results', base / 'tta_results', base / 'rev_extra'
    strong, valb = 'swin_tiny_patch4_window7_224', 'convnext_tiny'
    store = {}

    def write(root, run_, tag, fname, marker, bias, sd, seed, parts=('test',)):
        for f in range(5):
            for part in parts:
                ids = splits[tag].folds[f][part]
                y = meta.salts(ids)
                rng = np.random.default_rng([seed, f, len(part)])
                p = y + bias * (1 + y) + rng.normal(0, 1, y.shape) * sd
                d = root / run_ / f'fold{f}'; d.mkdir(parents=True, exist_ok=True)
                name = fname if part == 'test' else 'pred_val.npz'
                order = rng.permutation(len(ids))
                np.savez(d / name, pred=to_elements(p)[order], target=to_elements(y)[order], sample_ids=np.array(ids)[order])
                if marker: (d / marker).write_text('{}')
                store[(str(root), run_, f, part)] = (np.array(ids), p, y)

    c = 0
    for tag, ours, sess in (('recipe', 'main_recipe', ''), ('session', 'main_session', 'sess_')):
        for i in range(5):
            c += 1; write(res, f'{ours}_s{i}', tag, 'pred_test.npz', 'metrics.json', -0.05, 0.25, c, ('test', 'val'))
            for net in (strong, valb):
                c += 1; write(res, f'base_{sess}{net}_s{i}', tag, 'pred_test.npz', 'metrics.json', 0.03, 0.3, c, ('test', 'val'))
    for i in range(4):
        for name in ('main_recipe_tv', f'base_tv_{strong}', f'base_tv_{valb}'):
            c += 1; write(res, f'{name}_s{i}', 'recipe', 'pred_test.npz', 'metrics.json', 0.0, 0.3, c, ('test', 'val'))
    write(old, 'step3_oracle_maps', 'recipe', 'pred_test.npz', 'metrics.json', 0.0, 0.0, 900)       # perfect predictor
    write(tta, 'step3_oracle_maps', 'recipe', 'pred_test_tta.npz', 'metrics_tta.json', 0.02, 0.2, 901)
    for i, r in enumerate(LV.STAGED):
        write(tta, r, 'recipe', 'pred_test_tta.npz', 'metrics_tta.json', 0.05, 0.4, 910 + i)
    for j, (name, runs) in enumerate(LV.C_RUNS.items()):
        for i, r in enumerate(runs):
            write(cdir, r, 'recipe', 'pred_test.npz', 'done_test.json', -0.1, 0.3, 920 + 10 * j + i)
            write(res, r, 'recipe', 'pred_test.npz', 'metrics.json', -0.1, 0.3, 950 + 10 * j + i, ('val',))
    prim = base / 'primary.json'
    prim.write_text(json.dumps(dict(provisional=[], splits={t: dict(strongest=strong, val_strongest=dict(baseline=valb)) for t in splits})))
    n_boot = 200
    rc, dt = run(['eval_levels.py', '--selftest', '--part', 'test', '--results', res, '--old_results', old, '--tta_results', tta, '--c_results', cdir,
                  '--primary', prim, '--out', base / 'out', '--rows', base / 'rows', '--n_boot', n_boot], base / 'log.txt')
    check('levels.synthetic end-to-end run', rc == 0, f'{dt:.0f}s ' + ('' if rc == 0 else tail(base / 'log.txt')))
    if rc: return
    o = json.loads((base / 'out/levels.json').read_text())
    objs = o['splits']['recipe']['objects']
    want = {'ours', 'ours_ens', f'base:{strong}', f'base_ens:{strong}', f'base:{valb}', f'base_ens:{valb}', 'reader', 'reader_noTTA', 'staged', 'C0', 'C2'}
    check('levels.synthetic: all recipe objects present, nothing skipped', set(objs) == want and not o['skipped'], sorted(set(objs) ^ want))
    check('levels.synthetic: session objects', set(o['splits']['session']['objects']) == {'ours', f'base:{strong}', f'base:{valb}'} and o['splits']['session']['n_droplets'] == 379)
    check('levels.synthetic: 625 droplets pooled', o['splits']['recipe']['n_droplets'] == 625)

    def arrays(root, runs, part='test'):
        out = []
        for f in range(5):
            ids0 = np.sort(store[(str(root), runs[0], f, part)][0])
            P = []
            for r in runs:
                ids, p, y = store[(str(root), r, f, part)]; o_ = np.argsort(ids); P.append(p[o_]); Y = y[o_]
            out.append((ids0, np.stack(P), Y))
        return out

    ours = arrays(res, [f'main_recipe_s{i}' for i in range(5)])
    P = np.concatenate([a[1] for a in ours], 1); Y = np.concatenate([a[2] for a in ours])
    m = Y[:, 2] == 2.0
    got = objs['ours']['levels']['MgSO4']['2']
    check('levels.synthetic: level table of the single model equals brute force', abs(got['bias'] - (P[:, m, 2] - 2).mean()) < 1e-9 and abs(got['mean_pred'] - P[:, m, 2].mean()) < 1e-9
          and abs(got['sd_pred'] - P[:, m, 2].std(1).mean()) < 1e-9)
    # ensemble coverage by hand (recipe means, 80 %)
    ens = arrays(res, [f'main_recipe_s{i}' for i in range(3)] + [f'main_recipe_tv_s{i}' for i in range(4)])
    rm = []
    for ids, p, y in ens:
        rec = np.array(['_'.join(s.split('_')[:2]) for s in ids]); u = np.unique(rec); pm = p.mean(0)
        rm.append((np.stack([pm[rec == r].mean(0) for r in u]), np.stack([y[rec == r][0] for r in u])))
    cov, wid = [], []
    for f in range(5):
        cal = np.concatenate([np.abs(rm[g][0] - rm[g][1]) for g in range(5) if g != f]); n = len(cal)
        q = np.sort(cal, 0)[min(math.ceil(Fraction((n + 1) * 80, 100)), n) - 1]
        cov.append((np.abs(rm[f][0] - rm[f][1]) <= q).mean(0)); wid.append(2 * q)
    got = objs['ours_ens']['coverage']['recipe_mean']['80']
    check('levels.synthetic: ensemble recipe-mean coverage and width equal brute force',
          np.allclose([got[s]['coverage'] for s in SALTS], np.mean(cov, 0)) and np.allclose([got[s]['width_mM'] for s in SALTS], np.mean(wid, 0)))
    # sensitivity calibrated on the fold validation set, first fold structure
    val = arrays(res, [f'main_recipe_s{i}' for i in range(5)], 'val')
    hit = []
    for f in range(5):
        cal = np.abs(val[f][1] - val[f][2][None]); n = cal.shape[1]
        q = np.sort(cal, 1)[:, min(math.ceil(Fraction((n + 1) * 90, 100)), n) - 1]
        hit.append((np.abs(ours[f][1] - ours[f][2][None]) <= q[:, None]).mean(1))
    got = objs['ours']['coverage_calibrated_on_fold_validation']['droplet']['90']
    check('levels.synthetic: validation-calibrated coverage equals brute force', np.allclose([got[s]['coverage'] for s in SALTS], np.mean(hit, 0).mean(0)))
    perfect = objs['reader_noTTA']
    check('levels.synthetic: a perfect predictor gives R2 1, bias 0, coverage 1', all(abs(perfect['R2'][s] - 1) < 1e-12 and abs(perfect['bias_2mM'][s]) < 1e-12
          and perfect['coverage']['droplet']['90'][s]['coverage'] == 1 for s in SALTS))
    # paired difference ours - reader, by hand
    rd = arrays(tta, ['step3_oracle_maps'])
    R = recipe_resamples([a[0] for a in ours], n_boot)

    def r2bias(arr, idx):
        r2 = np.mean([1 - ((p[:, i, 2] - y[i, 2]) ** 2).sum(1) / ((y[i, 2] - y[i, 2].mean()) ** 2).sum() for (_, p, y), i in zip(arr, idx)], 0).mean()
        Pp = np.concatenate([p[:, i] for (_, p, _), i in zip(arr, idx)], 1); Yy = np.concatenate([y[i] for (_, _, y), i in zip(arr, idx)])
        k = Yy[:, 2] == 2.0
        return r2, (Pp[:, k, 2] - 2.0).mean()

    full = [np.arange(len(a[0])) for a in ours]
    point = np.subtract(r2bias(ours, full), r2bias(rd, full))
    boot = np.array([np.subtract(r2bias(ours, i), r2bias(rd, i)) for i in R])
    d = next(x for x in o['splits']['recipe']['differences'] if x['b'] == 'reader')
    lo, hi = np.percentile(boot, [2.5, 97.5], 0)
    check('levels.synthetic: ours - reader differences and bootstrap intervals equal brute force',
          np.allclose([d['R2_MgSO4']['delta'], d['bias_2mM_MgSO4']['delta']], point) and np.allclose(d['R2_MgSO4']['ci95'], [lo[0], hi[0]]) and np.allclose(d['bias_2mM_MgSO4']['ci95'], [lo[1], hi[1]]))
    # 22 August by hand
    ses = arrays(res, [f'main_session_s{i}' for i in range(5)])
    ids = np.concatenate([a[0] for a in ses]); e = np.concatenate([a[1].mean(0)[:, 2] - a[2][:, 2] for a in ses]); lv = np.concatenate([a[2][:, 2] for a in ses])
    day = meta.col(ids, 'sem_date')
    held = np.mean([e[(day == '2021-08-22') & np.isclose(lv, l)].mean() for l in (0.5, 0.75)])
    other = e[(day != '2021-08-22') & np.isin(np.round(lv, 4), (0.5, 0.75))].mean()
    ids_r = np.concatenate([a[0] for a in ours]); e_r = dict(zip(ids_r, np.concatenate([a[1].mean(0)[:, 2] - a[2][:, 2] for a in ours])))
    same = np.mean([np.mean([e_r[i] for i in ids[(day == '2021-08-22') & np.isclose(lv, l)]]) for l in (0.5, 0.75)])
    a = o['aug22']['Ours (single model)']
    check('levels.synthetic: 22 August numbers equal brute force', np.allclose([a['held_out'], a['other_held_out_days'], a['recipe_split_same_droplets']], [held, other, same]),
          f"n by level {[v['n'] for v in a['by_level'].values()]}")
    st = o['splits']['recipe']['residual_structure']
    check('levels.synthetic: residual structure written', len(st['correlation']) == 8 and len(st['shared_within_recipe']) == 5, [len(st['correlation']), len(st['shared_within_recipe'])])
    check('levels.synthetic: tables written', all((base / 'out' / f).stat().st_size > 200 for f in ('levels.md', 'levels_by_level.csv', 'levels_coverage.csv', 'levels_recalibration.csv', 'levels_grouped_bias.csv'))
          and (base / 'rows/residuals.csv').stat().st_size > 1000)


def t_levels_val():
    base = S / 'levels_val'
    rc, dt = run(['eval_levels.py', '--selftest', '--part', 'val', '--strongest', 'recipe=swin_tiny_patch4_window7_224,session=convnext_tiny',
                  '--val_strongest', 'recipe=convnext_tiny,session=swin_tiny_patch4_window7_224', '--out', base / 'out', '--rows', base / 'rows', '--n_boot', 200], base / 'log.txt')
    check('levels.validation predictions run', rc == 0, f'{dt:.0f}s ' + ('' if rc == 0 else tail(base / 'log.txt')))
    if rc: return
    o = json.loads((base / 'out/levels.json').read_text())
    r, s = o['splits']['recipe'], o['splits']['session']
    check('levels.validation: objects', set(r['objects']) >= {'ours', 'ours_ens', 'C0', 'C2'} and len(s['objects']) == 3,
          f"recipe {sorted(r['objects'])} n={r['n_droplets']}; session n={s['n_droplets']}; not available: {len(o['skipped'])}")


# ---------------------------------------------------------------- map_fidelity
def t_export():
    exp = S / 'mf_maps'
    for runs, save in ((['main_recipe_s0'], ['maps', 'dp']), (['dev_ours_C0_recipe_s0', 'unet_pc896_recipe', 'unet_pc448_reg'], ['maps'])):
        rc, dt = run(['map_fidelity.py', 'export', '--selftest', '--runs', *runs, '--folds', 0, '--parts', 'val', '--save', *save, '--export_dir', exp,
                      '--device', 'cpu', '--workers', 2], S / 'logs' / f'export_{runs[0]}.txt')
        check(f'maps.export validation fold 0 {runs}', rc == 0, f'{dt:.0f}s')


def t_maps_unit():
    torch.set_num_threads(16)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, 7, 224, 224, generator=g)
    m = torch.zeros(3, 224, 224, dtype=bool); m[:, 40:180, 50:200] = True
    vals, _ = MF.smooth_levels(x)
    L = MF.LEVELS
    recon = sum(vals[L.index(b)] for b in L if b.startswith('B')) + vals[L.index('S16')]
    check('maps.bands plus the low-pass band give back the image', float((recon - x).abs().max()) < 1e-5)
    vm, ok = MF.smooth_levels(x, m[:, None].float())
    c = torch.full_like(x, 0.37)
    vc, _ = MF.smooth_levels(c, m[:, None].float())
    check('maps.normalised convolution keeps a constant inside the mask and ignores the outside',
          float((vc[L.index('S16')][:, :, m[0]] - 0.37).abs().max()) < 1e-5 and torch.equal(vm[0][:, :, m[0]], x[:, :, m[0]]) and bool(ok[-1][:, :, m[0]].all()))
    y = 0.6 * x + 0.4 * torch.rand_like(x)
    use = m[:, None].expand_as(x)
    r, sa, sb = MF.region_stats(x, y, use)
    ref = np.corrcoef(x[1, 3][m[1]].numpy(), y[1, 3][m[1]].numpy())[0, 1]
    check('maps.region Pearson equals numpy', abs(float(r[1, 3]) - ref) < 1e-8 and abs(float(sa[1, 3]) - x[1, 3][m[1]].numpy().std()) < 1e-6, (float(r[1, 3]), ref))
    y2 = y.clone(); y2[0, 0] = 0.2
    check('maps.constant reference gives NaN, constant prediction gives 0', bool(torch.isnan(MF.region_stats(x, y2, use)[0][0, 0])) and float(MF.region_stats(y2, x, use)[0][0, 0]) == 0
          and bool(MF.raw_constant(y2, use)[0, 0]) and not bool(MF.raw_constant(y2, use)[0, 1]))
    check('maps.reliability formula', np.allclose(MF.reliability([0.5, -0.3, 1.0, np.nan]), [2 / 3, 0, 1, np.nan], equal_nan=True))
    # the common reference and the split-half geometry on training droplets
    ds, ids = MF.fold_dataset(0, 'train', 448, limit=4)
    item = ds[0]
    check('maps.reference equals the dataset target', torch.equal(MF.eds_target(ds, 0), item['eds']) and item['sample_id'] == ids[0] and torch.equal(MF.sem_tensor(ds, 0), item['sem']))
    import cv2
    from data.dataset import _load_rgb
    s = ds.samples[0]
    diffs = []
    for e in ('Mg', 'S', 'Ca'):
        gray = cv2.cvtColor(_load_rgb(s['eds'][e]), cv2.COLOR_RGB2GRAY)
        full = MF.to_frame(gray.astype(np.float32), MF.sample_align(ds, s))
        v = np.rint(full); v = np.where(v < 5, 0, v) / 255
        diffs.append(np.abs(v - item['eds'][ELEMENTS.index(e)].numpy()))
    d = np.stack(diffs)
    check('maps.float geometry of the split halves matches the dataset pipeline (full image)', d.mean() < 1.0 / 255 and np.percentile(d, 99) <= 3.01 / 255,
          f'mean {d.mean() * 255:.3f}, 99th percentile {np.percentile(d, 99) * 255:.2f} grey levels')
    h = MF.droplet_halves(ds, 0)
    a, ca, b, cb = h[4]
    check('maps.split halves: shapes and complementary coverage', tuple(a.shape) == (7, 224, 224) and float((ca + cb - 1).abs().max()) < 1e-4, float((ca + cb).mean()))
    # synthetic noise ceiling: known signal, independent pixel noise on the raw grid
    rng = np.random.default_rng(3)
    align = MF.sample_align(ds, s)
    err, err_corr = {b: [] for b in MF.BLOCKS}, {b: [] for b in MF.BLOCKS}
    level_of_truth = []
    disk = torch.zeros(224, 224, dtype=bool)
    yy, xx = np.ogrid[:224, :224]; disk[torch.from_numpy((yy - 112) ** 2 + (xx - 112) ** 2 < 80 ** 2)] = True
    for corr_sd, store in ((0.0, err), (0.5, err_corr)):                 # 0: independent pixels; 0.5: noise autocorrelation about 0.26 at lag 1
        for trial in range(8):
            z = cv2.GaussianBlur(rng.normal(0, 1, (757, 1010)).astype(np.float32), (0, 0), 14)
            lam = (110 + 5 * z / z.std()).astype(np.float32)
            noise = rng.normal(0, 1, (757, 1010)).astype(np.float32)
            if corr_sd:
                noise = cv2.GaussianBlur(noise, (0, 0), corr_sd); noise = noise / noise.std()
            obs = np.clip(np.rint(lam + 35 * noise), 0, 255).astype(np.uint8)

            def processed(im):
                v = np.rint(MF.to_frame(im.astype(np.float32), align)); v = np.where(v < 5, 0, v) / 255
                return torch.from_numpy(MF.pool2(v).astype(np.float32))[None, None]

            mk = disk[None, None]
            ov, _ = MF.smooth_levels(processed(obs), mk.float()); tv, _ = MF.smooth_levels(processed(lam), mk.float())
            truth = np.array([float(MF.region_stats(ov[l], tv[l], mk)[0]) for l in range(len(MF.LEVELS))])
            if not corr_sd: level_of_truth.append(truth)
            cache = {}
            for blk in MF.BLOCKS:
                (a, ca), (b, cb) = MF.half_maps(obs, align, blk, cache)
                a, ca, b, cb = (torch.from_numpy(v)[None, None] for v in (a, ca, b, cb))
                va, oa = MF.smooth_levels(a, ca * mk); vb, ob = MF.smooth_levels(b, cb * mk)
                rh = np.array([float(MF.region_stats(va[l], vb[l], mk & oa[l] & ob[l])[0]) for l in range(len(MF.LEVELS))])
                store[blk].append(np.sqrt(MF.reliability(rh)) - truth)
    idx = [MF.LEVELS.index(l) for l in ('S2', 'S4', 'S8', 'B2-4')]
    shown = ('S2', 'S4', 'S8', 'B2-4', 'B4-8')
    t_mean = np.mean(level_of_truth, 0)
    mean = {b: np.mean(err[b], 0) for b in MF.BLOCKS}
    check('maps.split-half ceiling estimates r(noisy reference, signal) for independent noise (sigma >= 2, blocks 2 and 4)', max(np.abs(mean[b][idx]).max() for b in (2, 4)) < 0.08,
          'true r ' + ' '.join(f'{l} {t_mean[MF.LEVELS.index(l)]:.3f}' for l in shown) + '; estimate minus truth: ' +
          '; '.join(f'block {b}: ' + ' '.join(f'{l} {mean[b][MF.LEVELS.index(l)]:+.3f}' for l in shown) for b in MF.BLOCKS))
    mc = {b: np.mean(err_corr[b], 0) for b in MF.BLOCKS}
    nz = cv2.GaussianBlur(rng.normal(0, 1, (757, 1010)).astype(np.float32), (0, 0), 0.5)
    print(f'  lag-1 autocorrelation of the correlated synthetic noise: {np.corrcoef(nz[:, :-1].ravel(), nz[:, 1:].ravel())[0, 1]:.3f}')
    check('maps.noise correlated between neighbouring raw pixels raises the ceiling, more for smaller blocks (bias of the estimator, to be stated)', mc[2][idx].mean() > mc[4][idx].mean() > mc[8][idx].mean() > mean[8][idx].mean(),
          'lag-1 noise autocorrelation about 0.26; estimate minus truth: ' + '; '.join(f'block {b}: ' + ' '.join(f'{l} {mc[b][MF.LEVELS.index(l)]:+.3f}' for l in shown) for b in MF.BLOCKS))
    # the maps-only forward equals E2EModel.forward on a training droplet
    model, kind, size, args_, _ = MF.load_model('main_recipe_s0', 0, MF.DEFAULT_RESULTS, torch.device('cpu'))
    ds9, _ = MF.fold_dataset(0, 'train', size, limit=1)
    sem = MF.sem_tensor(ds9, 0)[None]
    model.seeds = 'given'
    with torch.no_grad():
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = model(sem, torch.zeros(1, size, size, dtype=torch.long))
        maps, dp = MF.forward_maps(model, kind, sem, True)
    check('maps.maps-only forward equals E2EModel.forward (maps and droplet probability)', torch.equal(maps, out['maps']) and torch.equal(dp, out['dp']),
          (float((maps - out['maps']).abs().max()), float((dp - out['dp']).abs().max())))
    x = torch.rand(1, 7, 8, 8)
    from baselines.tta import DIHEDRAL, dihedral
    check('maps.inverse dihedral transforms', all(torch.equal(MF.undo_dihedral(dihedral(x, k, f), k, f), x) for k, f in DIHEDRAL))


def t_maps_val():
    base = S / 'mf'
    rc, dt = run(['map_fidelity.py', 'analyse', '--selftest', '--folds', 0, '--runs_override', 'main=main_recipe_s0', '--runs_override', 'C0=dev_ours_C0_recipe_s0',
                  '--export_dir', S / 'mf_maps', '--rows', base / 'rows', '--out', base / 'out', '--n_boot', 200, '--overwrite'], base / 'log.txt')
    check('maps.analyse on validation fold 0 (includes the old-algorithm check)', rc == 0, f'{dt:.0f}s ' + tail(base / 'log.txt', 4))
    if rc: return
    o = json.loads((base / 'out/map_fidelity.json').read_text())
    check('maps.old algorithm reproduces the stored validation numbers within 0.005', o['old_check_passed'] is True,
          '; '.join(f"{c['run']}: {c['max_abs_diff']:.5f}" for c in o['old_check']))
    g = o['groups']
    values = [g[n]['r_in'][e][l]['mean'] for n in g for e in ('Mg', 'S') for l in MF.LEVELS]
    check('maps.validation summary complete and finite for Mg and S', len(g) == 4 and all(v is not None and -1 <= v <= 1 for v in values) and 'main_minus_C0' in o)
    c = o['ceiling']['block4']['in']
    check('maps.ceiling in [0,1]', all(0 <= c[e][l]['mean'] <= 1 for e in ('Mg', 'S', 'Ca', 'Cl') for l in MF.LEVELS if c[e][l]['mean'] is not None),
          ' '.join(f"{e}:" + '/'.join(f"{c[e][l]['mean']:.2f}" for l in ('S2', 'S4', 'S8', 'S16')) for e in ('Mg', 'S', 'Ca', 'Cl')))
    print(f"  pixel size {o['pixel_224_um']}; constant pairs excluded (in) {o['constant_reference_excluded']['in']}")
    # resumability: a second call recomputes nothing
    rc, dt = run(['map_fidelity.py', 'analyse', '--selftest', '--folds', 0, '--runs_override', 'main=main_recipe_s0', '--runs_override', 'C0=dev_ours_C0_recipe_s0',
                  '--export_dir', S / 'mf_maps', '--rows', base / 'rows', '--out', base / 'out', '--n_boot', 200], base / 'log2.txt')
    check('maps.second run reuses the cached per-droplet metrics', rc == 0 and 'reference +' not in (base / 'log2.txt').read_text(), f'{dt:.0f}s')
    # a run added later reuses the cached reference file and gives the same per-droplet numbers
    one = base / 'rows/metrics/dev_ours_C0_recipe_s0/val_fold0.npz'
    with np.load(one) as z:
        before = {k: z[k] for k in ('r_in', 'r_full', 'sd_pred_in', 'mean_pred_in')}
    one.unlink()
    rc, dt = run(['map_fidelity.py', 'analyse', '--selftest', '--folds', 0, '--runs_override', 'main=main_recipe_s0', '--runs_override', 'C0=dev_ours_C0_recipe_s0',
                  '--export_dir', S / 'mf_maps', '--rows', base / 'rows', '--out', base / 'out', '--n_boot', 200], base / 'log3.txt')
    with np.load(one) as z:
        same = all(np.array_equal(before[k], z[k], equal_nan=True) for k in before)
    check('maps.resume with a cached reference: identical per-droplet metrics', rc == 0 and same and 'cached reference + 1 runs' in (base / 'log3.txt').read_text(), f'{dt:.0f}s')


def t_maps_synth():
    """formal-path aggregation (5 test folds, synthetic per-droplet values only), old-algorithm check and upstream map files."""
    import warnings
    from types import SimpleNamespace
    base = S / 'maps_synth'
    if base.exists():
        import shutil
        shutil.rmtree(base)
    rng = np.random.default_rng(11)
    meta = Meta()
    split = Split('recipe', MF.SPLIT_FILE, meta)
    rows, res_dir, exp = base / 'rows', base / 'results', base / 'export'
    L = len(MF.LEVELS)
    runs = {g: v['runs'] for g, v in MF.GROUPS.items()}
    vals = {}
    for k in range(5):
        ids = split.folds[k]['test']; n = len(ids)
        ref = dict(signature=np.array('synthetic'), sample_ids=np.array(ids), levels=np.array(MF.LEVELS), mask_pixels=np.full(n, 1000))
        for region in MF.REGIONS:
            for b in MF.BLOCKS:
                ref[f'rhalf{b}_{region}'] = rng.uniform(-0.2, 0.95, (n, 7, L))
                ref[f'rhalf{b}_{region}'][:3, 0] = np.nan
            ref[f'sd_ref_{region}'] = rng.uniform(0.01, 0.1, (n, 7, L))
            ref[f'const_{region}'] = np.zeros((n, 7), bool); ref[f'const_{region}'][:3, 0] = True
        ref['mean_ref_in'] = rng.uniform(0.05, 0.3, (n, 7))
        MF.save_npz(rows / 'ref' / f'test_fold{k}.npz', **ref)
        vals[('ref', k)] = ref
        for g, rr in runs.items():
            for run_ in rr:
                d = dict(signature=np.array('synthetic'), sample_ids=np.array(ids), levels=np.array(MF.LEVELS), maps_file=np.array('synthetic'),
                         r_in=rng.uniform(-1, 1, (n, 7, L)), r_full=rng.uniform(-1, 1, (n, 7, L)), sd_pred_in=rng.uniform(0, 0.1, (n, 7, L)), mean_pred_in=rng.uniform(0.05, 0.3, (n, 7)))
                d['r_in'][:3, 0] = np.nan
                if g == 'main': d['r4_old'] = rng.uniform(0, 1, (n, 7))
                MF.save_npz(rows / 'metrics' / run_ / f'test_fold{k}.npz', **d)
                vals[(run_, k)] = d
                md = res_dir / run_ / f'fold{k}'; md.mkdir(parents=True, exist_ok=True)
                if g == 'main':
                    (md / 'metrics.json').write_text(json.dumps(dict(img_r_el={e: float(d['r4_old'][:, j].mean()) + 0.001 for j, e in enumerate(ELEMENTS)})))
                if g == 'pre448':
                    r4 = rng.uniform(0, 1, (n, 7)).astype(np.float32)
                    MF.save_npz(exp / run_ / f'fold{k}' / 'test.npz', sample_ids=np.array(ids), r4_id=r4)
                    (md / 'metrics.json').write_text(json.dumps(dict(img_r_s4_per_element={e: float(r4[:, j].mean()) for j, e in enumerate(ELEMENTS)})))
                if g == 'pre896':
                    vids = split.folds[k]['val']; r4 = rng.uniform(0, 1, (len(vids), 7)).astype(np.float32)
                    MF.save_npz(exp / run_ / f'fold{k}' / 'val.npz', sample_ids=np.array(vids), r4_id=r4)
                    (md / 'metrics.json').write_text(json.dumps(dict(val=dict(img_r=float(r4.mean()) + (0.01 if k == 4 else 0)))))
    args = SimpleNamespace(rows=str(rows), results=str(res_dir), export_dir=str(exp), n_boot=100, limit=0, runs_override={})
    res, ids_by_fold = MF.summarise(args, list(MF.GROUPS), list(range(5)), 'test', meta)
    j, l = ELEMENTS.index('Mg'), MF.LEVELS.index('S4')

    def hand(run_list, key, e, lv, idx=None):
        out = []
        for run_ in run_list:
            f_ = []
            for k in range(5):
                v = vals[(run_, k)][key][:, e, lv]
                if idx is not None: v = v[idx[k]]
                f_.append(np.nanmean(v))
            out.append(np.mean(f_))
        return np.mean(out)

    got = res['groups']['main']['r_in']['Mg']['S4']['mean']
    check('maps.synthetic: droplets -> folds -> seeds average equals brute force', abs(got - hand(runs['main'], 'r_in', j, l)) < 1e-12 and
          abs(res['groups']['C0']['r_in']['C']['S1']['mean'] - hand(runs['C0'], 'r_in', 0, 1)) < 1e-12)
    R = recipe_resamples(ids_by_fold, 100)
    boot = [hand(runs['main'], 'r_in', j, l, i) - hand(runs['C0'], 'r_in', j, l, i) for i in R]
    d = res['main_minus_C0']['r_in']['Mg']['S4']
    check('maps.synthetic: main - C0 difference and recipe bootstrap interval equal brute force', np.allclose(d['ci95'], np.percentile(boot, [2.5, 97.5])) and
          abs(d['delta'] - (hand(runs['main'], 'r_in', j, l) - hand(runs['C0'], 'r_in', j, l))) < 1e-12)
    amp = []
    for run_ in runs['main']:
        f_ = []
        for k in range(5):
            rel = MF.reliability(vals[('ref', k)]['rhalf4_in'][:, j, l]); sd = vals[('ref', k)]['sd_ref_in'][:, j, l]
            a = np.where(rel >= 0.2, vals[(run_, k)]['sd_pred_in'][:, j, l] / (sd * np.sqrt(np.where(rel >= 0.2, rel, 1))), np.nan)
            f_.append(np.nanmean(a))
        amp.append(np.mean(f_))
    up = np.mean([np.nanmean(np.sqrt(MF.reliability(vals[('ref', k)]['rhalf4_in'][:, j, l]))) for k in range(5)])
    check('maps.synthetic: amplitude ratio (reliability >= 0.2 only) and ceiling equal brute force', abs(res['groups']['main']['amplitude_ratio_in']['Mg']['S4']['mean'] - np.mean(amp)) < 1e-12
          and abs(res['ceiling']['block4']['in']['Mg']['S4']['mean'] - up) < 1e-12)
    ids_all = np.concatenate(ids_by_fold); m = np.isclose(meta.salts(ids_all)[:, 2], 2.0)
    q = np.mean([np.percentile((np.concatenate([vals[(r_, k)]['mean_pred_in'][np.argsort(split.folds[k]['test'])] for k in range(5)]) /
                                np.concatenate([vals[('ref', k)]['mean_ref_in'][np.argsort(split.folds[k]['test'])] for k in range(5)]))[m, j], [25, 50, 75]) for r_ in runs['main']], 0)
    cell = res['groups']['main']['mean_ratio']['MgSO4']['2'][ 'Mg']
    check('maps.synthetic: median and quartiles of the mean ratio by MgSO4 level', np.allclose([cell['q25'], cell['median'], cell['q75']], q))
    # interval of the median ratio and difference of the medians main - C0, by hand (same recipe draws, pooled droplets)
    off = np.cumsum([0] + [len(i) for i in ids_by_fold])[:-1]
    ratio = {r_: np.concatenate([vals[(r_, k)]['mean_pred_in'] for k in range(5)]) / np.concatenate([vals[('ref', k)]['mean_ref_in'] for k in range(5)])
             for r_ in runs['main'] + runs['C0']}
    meds = []
    for rs in recipe_resamples(ids_by_fold, 100):
        idx = np.concatenate([o + f for o, f in zip(off, rs)]); kb = idx[m[idx]]
        meds.append([np.mean([np.median(ratio[r_][kb, j]) for r_ in runs[g]]) for g in ('main', 'C0')])
    meds = np.array(meds)
    dd = res['main_minus_C0_mean_ratio']['MgSO4']['2']['Mg']
    point = [np.mean([np.median(ratio[r_][m, j]) for r_ in runs[g]]) for g in ('main', 'C0')]
    check('maps.synthetic: interval of the median ratio and main - C0 difference of the medians equal brute force',
          np.allclose(cell['median_ci95'], np.percentile(meds[:, 0], [2.5, 97.5])) and abs(dd['delta'] - (point[0] - point[1])) < 1e-12 and
          np.allclose(dd['ci95'], np.percentile(meds[:, 0] - meds[:, 1], [2.5, 97.5])) and set(res['main_minus_C0_mean_ratio']) == {'MgSO4', 'CaCl2'},
          (dd['delta'], dd['ci95']))
    # missing ratios (constant reference) are left out of the quantiles, element by element
    q = rng.random((2, 9, 7)); q[:, :3, 0] = np.nan
    got = MF.ratio_quantiles(q, np.arange(9), [25, 50, 75])
    check('maps.mean-ratio quantiles skip droplets without a ratio', np.allclose(got[:, 0], np.percentile(q[:, 3:, 0], [25, 50, 75], axis=1).mean(1)) and
          np.allclose(got[:, 1], np.percentile(q[:, :, 1], [25, 50, 75], axis=1).mean(1)))
    check('maps.synthetic: excluded constant pairs counted', res['constant_reference_excluded']['in']['C'] == 15 and res['constant_reference_excluded']['in']['Mg'] == 0 and
          res['groups']['main']['r_in']['C']['S0']['n'] == 625 - 15)
    ids_map = {k: list(ids_by_fold[k]) for k in range(5)}
    c_main = MF.old_check('main', 'main_recipe_s0', range(5), 'test', args, ids_map)
    c_448 = MF.old_check('pre448', 'unet_pc448_reg', range(5), 'test', args, ids_map)
    c_896 = MF.old_check('pre896', 'unet_pc896_recipe', range(5), 'test', args, ids_map)
    check('maps.synthetic: old-algorithm check picks the right stored numbers and flags a deviation', all(abs(c['max_abs_diff'] - 0.001) < 1e-6 for c in c_main) and
          all(c['max_abs_diff'] < 1e-6 for c in c_448) and all(c['max_abs_diff'] < 1e-6 for c in c_896[:4]) and c_896[4]['max_abs_diff'] > MF.OLD_TOL
          and c_896[0]['compared'].startswith('validation'))
    res['old_check'] = c_main
    text = MF.render(res)
    rows_csv = MF.csv_rows(res)
    check('maps.synthetic: summary renders', len(text) > 5000 and 'Mg' in text and len(rows_csv) > 1000 and all(len(r_) == 8 for r_ in rows_csv)
          and 'difference of the medians' in text and any(r_[0] == 'main_minus_C0' and r_[1] == 'mean_ratio_median_by_CaCl2' for r_ in rows_csv), len(text))
    # upstream files in the format of iv_run.py / infer_res448.py: maps (N,7,224,224) float16 + sample_ids, any order
    ids = split.folds[0]['test']
    order = rng.permutation(len(ids))
    maps = rng.random((len(ids), 7, 224, 224)).astype(np.float16)
    MF.save_npz(base / 'up' / 'main_recipe_s0' / 'fold0' / 'maps224.npz', maps=maps[order], sample_ids=np.array(ids)[order])
    got, path = MF.load_maps('main_recipe_s0', 0, 'test', ids, exp, [str(base / 'up/{run}/fold{fold}/maps224.npz')])
    check('maps.upstream maps224.npz is found and reordered', np.array_equal(got, maps.astype(np.float32)) and path.name == 'maps224.npz')


def t_probes_synth():
    """formal code path of the probes (all 625 droplets, real recipe folds) with synthetic features."""
    from types import SimpleNamespace
    meta = Meta()
    rng = np.random.default_rng(7)
    Y = {i: v for i, v in zip(sorted(meta.rows), meta.salts(sorted(meta.rows)))}
    W = rng.normal(0, 1, (3, 7))

    def fake(noise):
        out = {}
        for i, y in Y.items():
            logs = y @ W * 0.3 - 3 + rng.normal(0, noise, 7)
            ins = np.exp(logs); outs = np.full(7, 0.02) * np.exp(rng.normal(0, 0.01, 7))
            out[i] = (ins, outs, 20000.0 + rng.integers(-100, 100))
        return out

    ref, seeds = fake(0.001), {r: fake(0.3) for r in MG.MAIN_RUNS}
    keep = MG.reference_features, MG.predicted_features
    MG.reference_features = lambda parts, args: {i: ref[i] for k, p in parts for i in Split_[k][p]}
    MG.predicted_features = lambda run_, parts, args: ({i: seeds[run_][i] for k, p in parts for i in Split_[k][p]}, ['synthetic'])
    Split_ = {k: Split('recipe', MF.SPLIT_FILE, meta).folds[k] for k in range(5)}
    try:
        res, saved = MG.probes(SimpleNamespace(selftest=False, runs=MG.MAIN_RUNS, limit=0, folds=[0], export_dir='', upstream=[]), meta)
    finally:
        MG.reference_features, MG.predicted_features = keep
    s_ = res['summary']
    check('probes.synthetic formal path: 625 droplets, exact features give R2 near 1, noisy features lower', res['n_droplets'] == 625 and
          min(s_['inside']['reference'].values()) > 0.99 and all(s_['inside']['predicted'][k] < s_['inside']['reference'][k] - 0.05 for k in SALTS)
          and max(s_['outside']['reference'].values()) < 0.1, {k: {a: np.round(list(b.values()), 3).tolist() for a, b in v.items() if a != 'predicted_seeds'} for k, v in s_.items()})
    ids = list(saved['sample_ids'])
    te = [ids.index(i) for i in Split_[2]['test']]
    a = np.log(saved['main_recipe_s1__inside'][te, 3] + 1e-3) - np.log(saved['main_recipe_s1__outside'][te, 3] + 1e-3)
    b = np.log(saved['reference__inside'][te, 3] + 1e-3) - np.log(saved['reference__outside'][te, 3] + 1e-3)
    per = np.mean([np.corrcoef(np.log(saved[f'{r}__inside'][te, 3] + 1e-3) - np.log(saved[f'{r}__outside'][te, 3] + 1e-3), b)[0, 1] for r in MG.MAIN_RUNS])
    check('probes.synthetic: ratio correlation per fold equals brute force', abs(res['ratio_correlation']['Mg']['per_fold'][2] - per) < 1e-12, per)
    check('probes.synthetic: every droplet has a test prediction', np.isfinite(saved['reference__ratio__pred']).all())


def t_probes_masks():
    """formal-path inputs of the predicted features: synthetic files in the format of iv_run.py (maps224.npz, identity.npz
    with the binary droplet mask at 896) and of the export; sample ids of a test fold, synthetic arrays only."""
    from types import SimpleNamespace
    import shutil
    base = S / 'mg_masks'
    if base.exists():
        shutil.rmtree(base)
    rng = np.random.default_rng(13)
    _, ids = MF.fold_dataset(0, 'test', 224)
    n = len(ids)
    yy, xx = np.ogrid[:896, :896]
    full = np.stack([((yy - rng.integers(300, 600)) / rng.uniform(150, 300)) ** 2 + ((xx - rng.integers(300, 600)) / rng.uniform(150, 300)) ** 2 < 1 for _ in range(n)])
    want = full.reshape(n, 224, 4, 224, 4).mean((2, 4)) > 0.5
    maps = rng.random((n, 7, 224, 224)).astype(np.float16)
    order = rng.permutation(n)
    run_ = 'main_recipe_s0'
    MF.save_npz(base / 'up' / run_ / 'fold0' / 'identity.npz', compressed=True, sample_ids=np.array(ids)[order], droplet=full[order])
    MF.save_npz(base / 'up' / run_ / 'fold0' / 'maps224.npz', sample_ids=np.array(ids)[order], maps=maps[order])
    MF.save_npz(base / 'export' / run_ / 'fold0' / 'test.npz', sample_ids=np.array(ids),
                dp_id=(full.reshape(n, 224, 4, 224, 4).mean((2, 4))).astype(np.float16))
    up = [str(base / 'up/{run}/fold{fold}/identity.npz')]
    path, key = MG.find_mask(run_, 0, 'test', str(base / 'export'), up)
    a = MG.load_masks(path, key, ids)
    path2, key2 = MG.find_mask(run_, 0, 'test', str(base / 'export'), [])
    b = MG.load_masks(path2, key2, ids)
    check('probes.masks: iv_run identity.npz is preferred, reordered and pooled; same mask as from the export', key == 'droplet' and key2 == 'dp_id'
          and path.name == 'identity.npz' and np.array_equal(a, want) and np.array_equal(b, want))
    args = SimpleNamespace(limit=0, export_dir=str(base / 'export'), upstream=[str(base / 'up/{run}/fold{fold}/maps224.npz')], mask_upstream=up,
                           rows=str(base / 'rows'), overwrite=False)
    got, files = MG.predicted_features(run_, [(0, 'test')], args)
    i_, o_, area = MG.stack_features(got, ids)
    m64 = maps.astype(np.float64)
    brute_in = np.stack([m64[k][:, want[k]].mean(1) for k in range(n)]); brute_out = np.stack([m64[k][:, ~want[k]].mean(1) for k in range(n)])
    check('probes.masks: predicted features from the iv_run files equal brute force', np.allclose(i_, brute_in) and np.allclose(o_, brute_out)
          and np.array_equal(area, want.sum((1, 2))) and sorted(Path(f).name for f in files) == ['identity.npz', 'maps224.npz'])
    again, _ = MG.predicted_features(run_, [(0, 'test')], args)                     # cached
    check('probes.masks: cached features are reused', all(np.array_equal(again[k][0], got[k][0]) for k in ids))
    try:
        MG.find_mask('main_recipe_s1', 0, 'test', str(base / 'export'), up); ok = False
    except MG.EvalError:
        ok = True
    check('probes.masks: a missing mask stops the program', ok)


# ---------------------------------------------------------------- mg_probes
def t_probes_unit():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (200, 8)) * np.array([1, 5, 0.1, 1, 1, 2, 1, 3]) + 4
    y = X @ rng.normal(0, 1, 8) + rng.normal(0, 0.1, 200)
    d = []
    for a in MG.ALPHAS:
        mu, sd = X[:120].mean(0), X[:120].std(0)
        m = Ridge(alpha=a).fit((X[:120] - mu) / sd, y[:120])
        d.append(np.abs(m.predict((X[120:] - mu) / sd) - MG.ridge_predict(X[:120], y[:120], X[120:], a)).max())
    check('probes.ridge equals sklearn on standardised features', max(d) < 1e-8, max(d))
    Y = np.stack([y, y, rng.normal(0, 1, 200)], 1)
    al, r2, _ = MG.probe_fold(X, Y, np.arange(120), np.arange(120, 160), np.arange(160, 200))
    brute = []
    for j in range(3):
        mu, sd = X[:120].mean(0), X[:120].std(0)
        mse = [((Ridge(alpha=a).fit((X[:120] - mu) / sd, Y[:120, j]).predict((X[120:160] - mu) / sd) - Y[120:160, j]) ** 2).mean() for a in MG.ALPHAS]
        brute.append(MG.ALPHAS[int(np.argmin(mse))])
    check('probes.alpha chosen per target by validation error (same as sklearn); informative target fits, noise target does not', al == brute and r2[0] > 0.99 and r2[2] < 0.1 and al[2] > al[0],
          (al, brute, np.round(r2, 3).tolist()))
    maps = rng.random((2, 7, 224, 224)).astype(np.float32); mask = np.zeros((2, 224, 224), bool); mask[:, 30:100, 40:200] = True
    i, o, area = MG.region_means(maps, mask)
    check('probes.region means', abs(i[1, 3] - maps[1, 3][mask[1]].mean()) < 1e-6 and abs(o[1, 3] - maps[1, 3][~mask[1]].mean()) < 1e-6 and area[0] == mask[0].sum())
    check('probes.feature sets', MG.feature_matrix('inside', i, o, area).shape == (2, 8) and MG.feature_matrix('ratio', i, o, area).shape == (2, 8) and MG.feature_matrix('outside', i, o, area).shape == (2, 7))
    x = torch.rand(2, 7, 224, 224); tm = torch.from_numpy(mask)
    ok = True
    for name, kind, ch in MG.CONDITIONS:
        z = MG.perturb(x, tm, kind, ch)
        other = [c for c in range(7) if c not in ch]
        ok &= torch.equal(z[:, other], x[:, other])
        if kind == 'flat':
            for c in ch:
                ok &= len(torch.unique(z[0, c])) == 2 and abs(float(z[0, c][tm[0]].mean() - x[0, c][tm[0]].mean())) < 1e-5 and abs(float(z[0, c][~tm[0]].mean() - x[0, c][~tm[0]].mean())) < 1e-5
        elif kind is not None:
            ok &= torch.equal(z[:, list(ch)], gblur(x[:, list(ch)], kind)) and float((z[:, ch[0]] - x[:, ch[0]]).abs().mean()) > 0.05
    check('probes.perturbations change only the named channels; flattening keeps the two means', ok)
    # inverse registration of the training mask into the unregistered EDS grid, on training droplets
    import cv2
    reg = MG.registration()
    rows = []
    round_trip = []
    for fold in (0, 1):
        ds, ids = MF.fold_dataset(fold, 'train', 224, limit=80)
        for smp_, sid in zip(ds.samples, ids):
            name = MF.target_name(sid); al = reg[name.replace('__', '/')]
            with np.load(ROOT / MF.TARGET_DIR / f'{name}.npz') as z:
                drop = z['drop_hull']
            M = np.float32([[al['s'], 0, al['tx']], [0, al['s'], al['ty']]])
            want = cv2.resize(drop.astype(np.float32), (1010, 758), interpolation=cv2.INTER_LINEAR)
            inv = MG.inverse_registration(drop, al)
            back = cv2.warpAffine(inv, M, (1010, 758), flags=cv2.INTER_LINEAR) > 0.5      # then the forward warp of the pipeline
            inner = cv2.erode(np.ones((758, 1010), np.uint8), np.ones((61, 61), np.uint8)) > 0
            round_trip.append((back & (want > 0.5) & inner).sum() / max(((back | (want > 0.5)) & inner).sum(), 1))
            tot = 0
            for e in ELEMENTS:                                                              # unregistered EDS total signal
                g = cv2.resize(cv2.imread(str(smp_['eds'][e]), 0), (1010, 758), interpolation=cv2.INTER_AREA).astype(np.float32)
                tot = tot + g / (g.mean() + 1e-6)
            tot = cv2.GaussianBlur(tot, (0, 0), 3)
            wrong = cv2.warpAffine(want, M, (1010, 758), flags=cv2.INTER_LINEAR)
            rows.append([np.corrcoef(x.ravel(), tot.ravel())[0, 1] for x in (inv, want, wrong)])
    r = np.array(rows)
    check('probes.inverse mapping then forward registration returns the SEM-frame mask (training droplets)', min(round_trip) > 0.99, f'{len(round_trip)} droplets, min IoU {min(round_trip):.4f}')
    check('probes.the inverse-mapped mask fits the unregistered EDS signal better than the unmapped or forward-mapped one',
          (r[:, 0] > r[:, 1]).mean() > 0.9 and (r[:, 0] > r[:, 2]).mean() > 0.9,
          f'mean r inverse {r[:, 0].mean():.4f}, unmapped {r[:, 1].mean():.4f}, forward {r[:, 2].mean():.4f}; inverse better than unmapped on {int((r[:, 0] > r[:, 1]).sum())} of {len(r)}')
    px = MG.eds_frame_masks(ids[:3], reg)
    check('probes.EDS-frame masks have the reader input size', tuple(px.shape) == (3, 224, 224) and px.dtype == torch.bool and 0.1 < px.float().mean() < 0.9, float(px.float().mean()))


def t_probes_val():
    base = S / 'mg'
    rc, dt = run(['mg_probes.py', '--selftest', '--folds', 0, '--runs', 'main_recipe_s0', '--export_dir', S / 'mf_maps', '--rows', base / 'rows', '--out', base / 'out',
                  '--n_boot', 200, '--overwrite'], base / 'log.txt')
    check('probes.run on validation fold 0 (reader reproduction, perturbations, pseudo-split probes)', rc == 0, f'{dt:.0f}s ' + tail(base / 'log.txt', 3))
    if rc: return
    o = json.loads((base / 'out/mg_probes.json').read_text())
    rep = o['reader']['reproduction'][0]
    check('probes.reader identity prediction reproduces the validation R2 stored in its checkpoint', rep.get('max_abs_R2_diff', 1) < 1e-3, rep)
    c = o['reader']['conditions']
    check('probes.reader: 8 conditions with intervals', len(c) == 8 and all('minus_original' in v for k, v in c.items() if k != 'original'),
          ' '.join(f"{k}={v['R2_MgSO4']:.3f}" for k, v in c.items()))
    p = o['probes']
    check('probes.summary complete', set(p['summary']) == set(MG.FEATURE_SETS) and all(v['r'] is not None for v in p['ratio_correlation'].values()),
          'ratio r ' + ' '.join(f"{e}={v['r']:.2f}" for e, v in p['ratio_correlation'].items()))


def t_guard():
    code = ("import sys; sys.dont_write_bytecode=True; sys.path.insert(0, r'%s'); import map_fidelity as MF; MF.block_test_reads()\n"
            "try:\n    open(MF.ROOT / 'results/cv5/_no_such_run/fold0/pred_test.npz')\nexcept PermissionError:\n    sys.exit(0)\nexcept OSError:\n    sys.exit(2)\nsys.exit(3)") % HERE
    rc = subprocess.run(PY + ['-c', code], cwd=ROOT).returncode
    check('guard: a self-test process cannot open test prediction files', rc == 0, rc)
    for name, cmd in (('eval_levels without --selftest on validation data', ['eval_levels.py', '--part', 'val']),
                      ('eval_levels --selftest writing into results/', ['eval_levels.py', '--selftest', '--part', 'val', '--out', 'results/rev_eval_extra']),
                      ('map_fidelity --selftest with test part', ['map_fidelity.py', 'export', '--selftest', '--runs', 'main_recipe_s0', '--parts', 'test', '--export_dir', S / 'x']),
                      ('map_fidelity --limit without --selftest', ['map_fidelity.py', 'export', '--runs', 'main_recipe_s0', '--limit', 1]),
                      ('mg_probes --limit without --selftest', ['mg_probes.py', '--limit', 1])):
        log = S / 'logs' / 'guard.txt'
        rc, _ = run(cmd, log)
        check(f'guard: {name} is refused', rc == 1 and 'ERROR' in log.read_text(), tail(log, 1)[:160])


TESTS = dict(export=t_export, unit=t_unit, synth=t_synth, levels_val=t_levels_val, maps_unit=t_maps_unit, maps_synth=t_maps_synth,
             maps_val=t_maps_val, probes_masks=t_probes_masks, probes_unit=t_probes_unit, probes_synth=t_probes_synth, probes_val=t_probes_val, guard=t_guard)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('tests', nargs='+', choices=list(TESTS))
    a = ap.parse_args()
    MF.block_test_reads()
    S.mkdir(parents=True, exist_ok=True)
    for t in a.tests:
        t0 = time.time()
        try:
            TESTS[t]()
        except Exception as e:                                    # report and go on with the other tests
            import traceback
            traceback.print_exc()
            check(f'{t}: crashed', False, f'{type(e).__name__}: {e}')
        print(f'-- {t} done in {time.time() - t0:.0f}s', flush=True)
    summary = S / f"summary_{'_'.join(a.tests)}.json"
    summary.write_text(json.dumps(RESULTS, indent=1))
    n_fail = sum(not v['passed'] for v in RESULTS.values())
    print(f'{len(RESULTS) - n_fail} passed, {n_fail} failed -> {summary}')
    sys.exit(1 if n_fail else 0)
