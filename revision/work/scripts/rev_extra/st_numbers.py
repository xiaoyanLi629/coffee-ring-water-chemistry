#!/usr/bin/env python
"""Self-test of manuscript_numbers.py, old_new_table.py, thesis_metrics.py and data_disclosure.py (protocol 4.5-4.7).
No test-set result is read: step 'synth' uses synthetic predictions on the real split structure (targets from the
metadata) and synthetic droplet masks; step 'val' copies validation predictions and the validation block of metrics.json
into a tree of its own (nothing from the test blocks is kept or printed); step 'disclosure' uses synthetic files with
planted duplicates and leaks. Every output lies below revision/cache/_selftest_extra/numbers.

usage (cwd = revision/work):  OMP_NUM_THREADS=8 python scripts/rev_extra/st_numbers.py [--steps synth val disclosure formal]
(step formal uses the tree of step synth)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = (ROOT.parent / 'cache/_selftest_extra/numbers').resolve()
SEL = BASE.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (ELEMENTS, SALTS, Meta, Split, boot_values, difference, evaluate, load_group, recipe_resamples, to_salts, write_json)  # noqa: E402
from eval_config import LR, load_config  # noqa: E402

N_BOOT = 200
REUSE = False
CHECKS = []
CFG = load_config()
OLD = load_config(None, 'old')
NETS = list(CFG['formal']['baselines'])
CTRL = {v['recipe'][4:]: v for v in CFG['formal']['controls'].values() if v.get('recipe', '').startswith('abl_') and v['recipe'] != 'abl_896'}
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', COFFEE_PRECACHE='/nonexistent/coffee_precache')
ENV.setdefault('OMP_NUM_THREADS', '8')


def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok), str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''), flush=True)


def safely(fn, *args):
    try:
        fn(*args)
    except Exception as e:
        import traceback
        traceback.print_exc()
        check(f'{fn.__name__} ran', False, f'{type(e).__name__}: {e}')


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def run(args, log, expect=0, cwd=ROOT):
    log.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(log, 'w') as f:
        r = subprocess.run([sys.executable] + [str(a) for a in args], cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text()
    ok = r.returncode == expect
    check(f'exit {r.returncode} (expected {expect}): {Path(str(args[0])).name} -> {log.name}', ok, f'{time.time() - t:.0f}s' + ('' if ok else ' | ' + ' / '.join(text.splitlines()[-6:])))
    return text


def save_pred(path, ids, pred, target, rng, extra=None):
    o = rng.permutation(len(ids))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, pred=pred[o].astype(np.float32), target=target[o].astype(np.float32), sample_ids=np.array(ids)[o], **({} if extra is None else {k: v[o] for k, v in extra.items()}))


def truth_of(meta, ids):
    return np.array([[float(meta.rows[i][f'{e}_mM']) for e in ELEMENTS] for i in ids], np.float64)


def fake_pred(meta, ids, run, fold, part):
    rng = np.random.default_rng(abs(hash_str(f'{run}|{fold}|{part}')))
    base = np.random.default_rng(abs(hash_str(re.sub(r'_s\d+$', '', run))))
    y = truth_of(meta, ids)
    sigma = base.uniform(0.15, 0.45, 7); shrink = base.uniform(0.7, 0.95)
    p = y.mean(0) + shrink * (y - y.mean(0)) + rng.normal(0, sigma, y.shape)
    return p.astype(np.float32), y, rng


def hash_str(s):
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def fake_metrics(run, fold):
    rng = np.random.default_rng(hash_str(f'm|{run}|{fold}'))
    u = lambda: float(rng.uniform(0.2, 0.9))
    m = dict(drop_iou=u(), img_r=dict(s0=u(), s2=u(), s4=u()), img_r_in4_mean=u(), seed_precision=u(), seed_recall=u(), n_seeds=float(rng.uniform(50, 200)),
             region_iou=dict(grown=u(), disk_same_area=u()), region_comp_r={'grown': u(), 'disk2.5': u(), 'area_r': u() - 0.5}, phase_bacc=u(), phase_bacc_nearest_proto=u())
    if 'nocrystal' in run:
        m.update(region_iou=None, region_comp_r=None, phase_bacc=float('nan'))
    return m


def new_runs():
    f = CFG['formal']
    runs = {('recipe', f"main_recipe_s{i}") for i in range(5)} | {('recipe', f'main_recipe_tv_s{i}') for i in range(4)} | {('session', f'main_session_s{i}') for i in range(5)}
    for n, v in f['baselines'].items():
        runs |= {(t, f'{v[t]}_s{i}') for t in ('recipe', 'session') for i in range(5)}
    for n in ('convnext_tiny', 'tf_efficientnetv2_s', 'swin_tiny_patch4_window7_224', 'vit_small_patch14_dinov2'):
        runs |= {('recipe', f'base_tv_{LR.get(n, n)}_s{i}') for i in range(5)}
    for cid, v in CTRL.items():
        runs |= {('recipe', f'abl_{cid}_s{i}') for i in range(3)}
    for cid in ('nocrystal', 'noinit', 'conconly', 'conconly_init', 'nosem', 'noglobal', 'noglobal_detach'):
        runs |= {('session', f'sess_{cid}_s{i}') for i in range(5 if cid == 'conconly_init' else 3)}
    return sorted(runs)


def old_runs():
    f = OLD['formal']
    runs = {('recipe', r) for r in f['ensembles']['Ours, 7-run ensemble']['recipe']} | {('recipe', f'e2e_v10_s{i}') for i in (3, 4)}
    runs |= {('session', f'sess_v10_s{i}') for i in range(5)}
    for n, v in f['baselines'].items():
        runs |= {('recipe', f"{v['recipe']}_s{i}") for i in range(3)} | {('session', f"{v['session']}_s{i}") for i in range(2)}
    for lab, v in f['controls'].items():
        runs |= {('recipe', v['recipe']), ('recipe', v['recipe'] + '_s1'), ('recipe', v['recipe'] + '_s2')} | {('session', f"{v['session']}_s{i}") for i in range(3)}
    return sorted(runs)


def make_splits(dst, real, test_from='test'):
    dst.mkdir(parents=True, exist_ok=True)
    out = {}
    for tag, name in (('recipe', 'cv5_seed2026.json'), ('session', 'session5.json'), ('sessiondev', 'session_dev5.json')):
        d = json.loads((ROOT / real[tag]).read_text())
        if test_from == 'val':                                       # the validation droplets play the test part
            for f in d['folds']: f['test'], f['val'] = list(f['val']), []
        (dst / name).write_text(json.dumps(d)); out[tag] = dst / name
    return out


def split_args(sp):
    return [x for t in ('recipe', 'session') for x in ('--split', f'{t}={sp[t]}')]


def make_targets(dst, meta, seed):
    """synthetic droplet masks and salt maps with a known number of instances -> (instances total, round droplets)."""
    import cv2
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    total, n_round = 0, 0
    for sid, r in sorted(meta.rows.items()):
        drop = np.zeros((448, 448), np.uint8)
        round_ = rng.random() < 0.4
        if round_: cv2.circle(drop, (224, 224), 150, 1, -1)
        else: cv2.ellipse(drop, (224, 224), (180, 100), 0, 0, 360, 1, -1)
        salt = np.zeros((448, 448), np.uint8)
        k = int(rng.integers(0, 6))
        for j in range(k):                                           # k separated 3 x 3 spots inside the droplet
            salt[200 + 12 * j:203 + 12 * j, 220:223] = 255
        salt[150, 220:222] = 255                                     # 2 px: below the minimum area
        salt[5:9, 5:9] = 255                                         # outside the droplet
        salt[250:253, 180:183] = 127                                 # below the threshold
        np.savez_compressed(dst / (r['path'].replace('/', '__') + '.npz'), drop=drop, drop_hull=drop, salt=salt, phase=np.zeros((448, 448), np.int8))
        total += k; n_round += round_
    return total, n_round


# ---------------------------------------------------------------- synthetic trees
def build_new(work, splits, meta):
    res = work / 'results/cv5'
    for tag, name in new_runs():
        for k in range(5):
            d = res / name / f'fold{k}'
            for part in ('test', 'val'):
                ids = splits[tag].folds[k][part]
                p, y, rng = fake_pred(meta, ids, name, k, part)
                save_pred(d / f'pred_{part}.npz', ids, p, y, rng)
            (d / 'metrics.json').write_text(json.dumps(fake_metrics(name, k)))
    for r in ['step3_oracle_maps', 'step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2']:
        for k in range(5):
            ids = splits['recipe'].folds[k]['test']
            p, y, rng = fake_pred(meta, ids, r + 'tta', k, 'test')
            d = work / 'results/cv5_tta' / r / f'fold{k}'
            save_pred(d / 'pred_test_tta.npz', ids, p, y, rng)
            (d / 'metrics_tta.json').write_text('{}')
    for c in ('C0', 'C2'):
        for i in range(5):
            name = f'dev_ours_{c}_recipe_s{i}'
            for k in range(5):
                for part, d, fn, marker in (('val', res / name / f'fold{k}', 'pred_val.npz', 'metrics.json'), ('test', work / 'results/rev_extra_c' / name / f'fold{k}', 'pred_test.npz', 'done_test.json')):
                    ids = splits['recipe'].folds[k][part]
                    p, y, rng = fake_pred(meta, ids, name, k, part)
                    save_pred(d / fn, ids, p, y, rng); (d / marker).write_text('{}')


def build_old(old, splits, meta, split_files):
    import torch
    res = old / 'results/cv5'
    for tag, name in old_runs():
        for k in range(5):
            ids = splits[tag].folds[k]['test']
            p, y, rng = fake_pred(meta, ids, 'old_' + name, k, 'test')
            d = res / name / f'fold{k}'
            save_pred(d / 'pred_test.npz', ids, p, y, rng)
            (d / 'metrics.json').write_text(json.dumps(fake_metrics('old_' + name, k)))
            if name.startswith(('sess_v10', 'sess10_')):
                init = 'none' if re.search(r'(noinit|conconly)(_s\d+)?$', name) else 'results/cv5/unet_pc448_reg/fold{fold}/best.pt'
                torch.save(dict(args=dict(split='data/splits/session5.json', fold=k, init=init, seed=0), epoch=1), d / 'best.pt')
    for k in range(5):
        d = res / 'unet_pc448_reg' / f'fold{k}'; d.mkdir(parents=True, exist_ok=True)
        torch.save(dict(args=dict(split='data/splits/cv5_seed2026.json', fold=k, image_size=448), epoch=1), d / 'best.pt')
    (old / 'data/splits').mkdir(parents=True, exist_ok=True)
    for tag, f in (('recipe', 'cv5_seed2026.json'), ('session', 'session5.json')):
        shutil.copy(split_files[tag], old / 'data/splits' / f)
    summ = dict(intervention_R2_salt={c: np.random.default_rng(i).uniform(0.2, 0.9, 3).tolist() for i, c in enumerate(['conc', 'conc_true_MgS', 'conc_true_maps', 'conc_swap_maps'])})
    write_json(old / 'results/analysis/infer_summary.json', summ)


def fake_interventions(path):
    stat = lambda v: dict(value=v, ci95=[v - 0.1, v + 0.1])
    rows = [dict(condition=c, set=s, donor_table=t, n_pairs=100, runs=['main_recipe_s0'],
                 salts={salt: dict(tau=stat(0.1 * (j + 1)), rho=stat(0.2), dMAE=stat(0.01), abs_change=stat(0.05)) for j, salt in enumerate(SALTS)})
            for c, s, t in (('X_M', 'R5', 'all'), ('X_M', 'R5', 'other'), ('X_M', 'SR', 'all'), ('X_M_unaligned', 'R5', 'all'), ('X_full', 'R5', 'all'))]
    write_json(path, dict(part='test', provisional=[], swap=dict(main_recipe=dict(rows=rows, leakage=dict(G_CaMg=stat(0.3))), main_session=dict(rows=rows[:1])),
                          original_swap_pairs=dict(total=dict(n=625, same_recipe=440, same_NaHCO3=560, same_table=560, self_donor=0)), nahco3_xm=[]))


def fake_identity(work, splits, runs, seed=7, grid=24):
    """identity outputs of random soft regions on a small grid; returns the per-pixel truth for the oracle."""
    truth = {}
    yy, xx = np.mgrid[0:grid, 0:grid]
    for s, run_name in enumerate(runs):
        rng = np.random.default_rng(seed + s)
        recs = []
        for k in range(5):
            ids = splits['recipe'].folds[k]['test']
            Z = {x: [] for x in ('n_crystals', 'phase_frac', 'prof_pred', 'prof_ref', 'pi', 'r', 'area', 'att')}
            for i, sid in enumerate(ids):
                K = 0 if (i % 41 == 0) else int(rng.integers(1, 9))
                rad = np.hypot(yy - grid / 2 + rng.normal(), xx - grid / 2 + rng.normal()) / (grid / 3)
                dp = 1 / (1 + np.exp(6 * (rad - 1)))
                A = rng.random((K, grid * grid)) ** 6
                A = A / np.maximum(A.sum(0, keepdims=True) + rng.random(grid * grid) * 2, 1)
                pi = rng.dirichlet([1.0, 1.0, 0.5], K) if K else np.zeros((0, 3))
                area = A.sum(1); r = (A * rad.ravel()).sum(1) / np.maximum(area, 1e-4)
                att = rng.dirichlet(np.ones(K)) if K else np.zeros(0)
                prof_ref = rng.uniform(0.01, 0.3, (7, 10)); prof_pred = prof_ref * rng.uniform(0.5, 1.5) + rng.normal(0, 0.05, (7, 10)).clip(-0.009, None)
                if i % 37 == 0: prof_ref[0] = 0.0                      # constant profile: excluded from the median
                frac = (area[:, None] * pi).sum(0) / max(dp.sum(), 1) if K else np.zeros(3)
                for key, v in (('n_crystals', K), ('phase_frac', frac), ('prof_pred', prof_pred), ('prof_ref', prof_ref), ('pi', pi), ('r', r), ('area', area), ('att', att)):
                    Z[key].append(v)
                recs.append(dict(sid=sid, K=K, A=A, pi=pi, att=att, rad=rad.ravel(), dp=dp.sum(), prof_pred=prof_pred.astype(np.float32), prof_ref=prof_ref.astype(np.float32)))
            d = work / 'results/rev_extra' / run_name / f'fold{k}'; d.mkdir(parents=True, exist_ok=True)
            off = np.concatenate([[0], np.cumsum(Z['n_crystals'])]).astype(np.int64)
            np.savez(d / 'identity.npz', sample_ids=np.array(ids), offsets=off, n_crystals=np.array(Z['n_crystals'], np.int64), phase_frac=np.array(Z['phase_frac'], np.float32),
                     prof_pred=np.array(Z['prof_pred'], np.float32), prof_ref=np.array(Z['prof_ref'], np.float32), pi=np.concatenate(Z['pi']).astype(np.float32),
                     r=np.concatenate(Z['r']).astype(np.float32), area=np.concatenate(Z['area']).astype(np.float32), att=np.concatenate(Z['att']).astype(np.float32))
            (d / 'done.json').write_text(json.dumps(dict(part='test', whole_fold=True, repro=dict(passed=True))))
        truth[run_name] = recs
    return truth


def fake_fidelity(path, part='test'):
    rng = np.random.default_rng(5)
    node = lambda: {e: {'S4': dict(mean=float(rng.uniform(0.4, 0.9)), ci95=[0, 1], n=625)} for e in ELEMENTS}
    write_json(path, dict(part=part, limit=0, folds=[0, 1, 2, 3, 4], old_check_passed=True, groups={g: dict(r_full=node(), r_in=node()) for g in ('main', 'C0', 'pre896', 'pre448')}))


def fake_cost(path):
    rng = np.random.default_rng(6)
    row = lambda key: dict(key=key, params=dict(total=int(rng.integers(2e7, 5e7)), unet=24_400_000, sem_backbone=23_500_000), ms=dict(median=float(rng.uniform(3, 90))), settings=dict(gpu='synthetic'))
    keys = ['main_single', 'main_tta8', 'ensemble7_single', 'ensemble7_tta8', 'staged_single', 'staged_tta8'] + [f'base_{n}_{t}' for n in NETS for t in ('single', 'tta8')]
    q = lambda v: dict(median=v, q25=v - 1, q75=v + 1)
    write_json(path, dict(selftest=False, timing=[row(k) for k in keys], training=dict(table=[dict(group='本模型，按配方', n_fold_runs=25, train_minutes_per_fold=q(83.0), seconds_per_epoch=q(81.0), jobs_on_card=q(2.0))])))


def make_reference(work, splits, meta, out):
    """reference.json in the layout of eval_reference.py, from the synthetic predictions."""
    res, tta = work / 'results/cv5', work / 'results/cv5_tta'
    ours = load_group('ours', res, [f'main_recipe_s{i}' for i in range(5)], splits['recipe'], 'test', meta)
    R = recipe_resamples(ours.ids, N_BOOT)
    eo, bo = evaluate(ours, 'fold'), boot_values(ours, 'fold', R)
    groups, diffs = {}, {}
    for label, runs in (('读真实 EDS 图的读出器', ['step3_oracle_maps']), ('分阶段流程', ['step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2'])):
        for tail in ('，无增强', '，8 倍增强'):
            g = load_group(label + tail, tta, runs, splits['recipe'], 'test', meta, fname='pred_test_tta.npz')
            e = evaluate(g, 'fold'); e['mean']['hardness_acc'] = 0.5
            groups[label + tail] = e
            diffs[label + tail] = {m: difference(eo, bo, e, boot_values(g, 'fold', R), m) for m in ('R2_mean3', 'R2_el7')}
    write_json(out, dict(part='test', groups=groups, ours_minus_reference=diffs))


def evaluate_tree(work, results, out, sp, logs):
    for script in ('eval_primary.py', 'eval_secondary.py', 'eval_day.py'):
        run([ROOT / 'scripts/rev' / script, '--results', results, '--out', out, '--allow_provisional', '--n_boot', N_BOOT] + split_args(sp), logs / f'{script[:-3]}.log')


# ---------------------------------------------------------------- oracles
def exec_script(path, replacements, namespace_name):
    """the source of a first-submission script with the given text replacements, executed into a fresh namespace."""
    src = Path(path).read_text()
    for a, b in replacements:
        assert a in src, (path, a)
        src = src.replace(a, b)
    ns = dict(__name__=namespace_name, __file__=str(path))
    exec(compile(src, str(path), 'exec'), ns)
    return ns


def oracle_e2e_analysis(work, N, ens_runs):
    ns = exec_script(ROOT / 'scripts/e2e_analysis.py', [("ROOT = Path(__file__).resolve().parents[1]", f"ROOT = Path({str(work)!r})")], 'oracle_e2e')
    argv, sys.argv = sys.argv, ['e2e_analysis.py'] + ens_runs
    stdout, sys.stdout = sys.stdout, open(os.devnull, 'w')
    try:
        ns['main']()
    finally:
        sys.stdout.close(); sys.stdout, sys.argv = stdout, argv
    E = json.loads((work / 'results/analysis/e2e_analysis.json').read_text())
    M = N['macros']; v = lambda n: M[n]['value']
    pairs = [('RensAll', E['A1']['R2_mean']), ('RensNa', E['A1']['R2_salt']['NaHCO3']), ('RensCa', E['A1']['R2_salt']['CaCl2']), ('RensMg', E['A1']['R2_salt']['MgSO4']),
             ('RensO', E['A1']['R2_el']['O']), ('RfoldA', E['A1']['R2_per_fold'][0]), ('RfoldE', E['A1']['R2_per_fold'][4]), ('RensRecipe', E['A3']['R2_recipe']),
             ('RensRecipeMg', E['A3']['R2_recipe_salt']['MgSO4']), ('RrecipeOne', E['A3']['R2_vs_n_droplets']['1']), ('RrecipeTwo', E['A3']['R2_vs_n_droplets']['2']),
             ('RrecipeThree', E['A3']['R2_vs_n_droplets']['3']), ('RrecipeFive', E['A3']['R2_vs_n_droplets']['5']), ('ReplicateICCMg', E['A4']['MgSO4']['icc']),
             ('ReplicateSDNa', E['A4']['NaHCO3']['within_sd_mM']), ('SpreadRhoCa', E['A5']['CaCl2']['spearman_spread_err']), ('SpreadCovMg', E['A5']['MgSO4']['coverage_member_range']),
             ('HardAcc', E['A7']['accuracy']), ('HardWithinOne', E['A7']['within_one_class']), ('HardMAE', E['A7']['MAE_mgL']),
             ('SpearAugSixteen', E['A6']['two_table_days']['2021-08-16']['spearman_NaHCO3']), ('ModeSEImg', E['A6']['by_mode']['SEI']['R2_salt']['MgSO4']),
             ('ModeBECna', E['A6']['by_mode']['BEC']['R2_salt']['NaHCO3'])]
    # the original loads float32 predictions without converting them: its sums differ in the 7th digit
    worst = max((abs(v(n) - x), n) for n, x in pairs)
    check(f'oracle scripts/e2e_analysis.py: {len(pairs)} ensemble numbers (A1, A3-A7)', worst[0] < 1e-4, f'largest difference {worst[0]:.2e} ({worst[1]})')


def oracle_compare_runs(work, N):
    ns = exec_script(ROOT / 'scripts/compare_runs.py', [("ROOT = Path(__file__).resolve().parents[1]", f"ROOT = Path({str(work)!r})")], 'oracle_compare')
    ours = [ns['load'](f'main_recipe_s{i}') for i in range(5)]
    for name, prefix in (('DResNet', 'base_resnet50'), ('DConvNeXt', 'base_convnext_tiny')):
        ns['B_'] = None
        d = ns['boot']([ns['load'](f'{prefix}_s{i}') for i in range(5)], ours, 'fold', B_=N_BOOT)
        lo, hi = [float(x) for x in re.findall(r'-?\d+\.\d+', N['macros'][name]['tex'].replace('$-$', '-').replace('$', ''))][1:]
        check(f'oracle scripts/compare_runs.py boot: {name}', close(d['delta'], N['macros'][name]['value'], 1e-3) and close(d['ci95'][0], lo, 1.5e-3) and close(d['ci95'][1], hi, 1.5e-3),
              f"{d} vs {N['macros'][name]['tex']}")


def oracle_diag_aug22(work, N):
    seeds = ', '.join(f"'main_recipe_s{i}'" for i in range(5))
    src = (ROOT / 'scripts/diag_aug22.py').read_text()
    for a, b in (("META = '/root", "META = '/root"), ("'sess_v10_s{s}'", "'main_session_s{s}'"), ("'e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2'", seeds),
                 ("range(3)]", "range(5)]"), ("load('sess_v10_s0', f)", "load('main_session_s0', f)")):
        src = src.replace(a, b)
    src = src.replace("(R / f'sess_v10_s{s}' / 'fold4'", "(R / f'main_session_s{s}' / 'fold4'")
    # the two printing sections on SEM settings and image statistics use a column the metadata no longer has; they feed no macro
    src = src[:src.index("print('== SEM settings per session")] + src[src.index('# Residual (pred - true) MgSO4 at equal true level'):]
    d = work / 'oracle'; (d / 'manuscript/e2e').mkdir(parents=True, exist_ok=True); (d / 'diag.py').write_text(src)
    for link, target in (('results', work / 'results'), ('data', work / 'data')):
        if not (d / link).exists(): os.symlink(target, d / link)
    run([d / 'diag.py'], d / 'diag.log', cwd=d)
    old = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}', (d / 'manuscript/e2e/numbers_aug22.tex').read_text()))
    num = lambda t: float(t.replace('$-$', '-').replace('+-', '-').split('--')[0])
    bad = []
    for name, tex in old.items():
        mine = N['macros'].get(name)
        if mine is None: bad.append(f'{name} missing'); continue
        tol = 0.011 if name.startswith('AugResid') else 1e-9
        if abs(num(tex) - num(mine['tex'])) > tol: bad.append(f'{name}: {tex} vs {mine["tex"]}')
    check(f'oracle scripts/diag_aug22.py: {len(old)} macros', not bad, bad or 'identical')


def oracle_identity(N, truth, meta):
    from scipy.stats import rankdata
    stats, mg_lv = [], []
    for run_name, recs in truth.items():
        ids = [r['sid'] for r in recs]; Y = meta.salts(ids)
        frac, att, pos = [], [], []
        for r in recs:
            if r['K'] == 0:
                frac.append(np.zeros(3)); att.append([np.nan] * 3); pos.append([np.nan] * 3); continue
            pm = r['A'].T @ r['pi']                                      # (pixels, 3) rasterised soft phase maps
            frac.append(pm.sum(0) / max(r['dp'], 1)); att.append([sum(r['att'][c] * r['pi'][c, j] for c in range(r['K'])) for j in range(3)])
            pos.append((pm * r['rad'][:, None]).sum(0) / pm.sum(0))
        frac, att, pos = np.array(frac), np.array(att), np.array(pos)
        rad = []
        for e in range(7):
            v = [np.corrcoef(r['prof_pred'][e], r['prof_ref'][e])[0, 1] for r in recs if r['prof_pred'][e].std() > 0 and r['prof_ref'][e].std() > 0]
            rad.append(np.median(v))
        sp = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
        K = np.array([r['K'] for r in recs])
        have = K > 0
        ca = np.isclose(Y[:, 1], 2.0); mg_lv.append([K[np.isclose(Y[:, 2], l)].mean() for l in (0.25, 0.5, 0.75, 1.0, 2.0)])
        stats.append(dict(RadCa=rad[1], RadC=rad[0], PhaseGypCa=sp(Y[:, 1], frac[:, 0]), PhaseHalNa=sp(Y[:, 0], frac[:, 1]), AttGyp=att[have, 0].mean(), AttOther=att[have, 2].mean(),
                          ZoomRgyp=np.nanmedian(pos[:, 0]), ZoomRhal=np.nanmedian(pos[:, 1]), SeedsMean=K.mean(), ZoomSeedCaHi=K[ca].mean(), ZoomAttCaHi=att[ca & have, 0].mean(),
                          ZoomGypCaHi=100 * frac[ca, 0].mean()))
    mean = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    mean['ZoomSeedMgLo'] = float(np.min(np.mean(mg_lv, 0)))          # smallest of the seed-averaged level means
    worst = max((abs(N['macros'][k]['value'] - v), k) for k, v in mean.items())
    check(f'oracle identity outputs (brute force from per-pixel soft regions): {len(mean)} numbers', worst[0] < 2e-4, f'largest difference {worst[0]:.2e} ({worst[1]})')


def oracle_steps(N, work):
    def mean(prefix, n, get):
        return float(np.mean([np.nanmean([get(json.loads((work / 'results/cv5' / f'{prefix}_s{s}' / f'fold{k}/metrics.json').read_text())) for k in range(5)]) for s in range(n)]))
    M = N['macros']
    pairs = [('DropIoU', mean('main_recipe', 5, lambda m: m['drop_iou'])), ('IoUdisk', mean('main_recipe', 5, lambda m: m['region_iou']['disk_same_area'])),
             ('IoUfixed', mean('abl_fixeddisk', 3, lambda m: m['region_iou']['grown'])), ('CellP', mean('abl_cellpose', 3, lambda m: m['seed_precision'])),
             ('AblConcArea', mean('abl_conconly', 3, lambda m: m['region_comp_r']['area_r'])), ('AblNoMapR', mean('abl_nomap', 3, lambda m: m['img_r']['s4']))]
    check('oracle intermediate metrics from metrics.json', all(close(M[n]['value'], v) for n, v in pairs))

    def r2(runs, key):
        out = []
        for r in runs:
            per = []
            for k in range(5):
                z = np.load(work / 'results/cv5' / r / f'fold{k}/pred_test.npz')
                p, y = z['pred'].astype(float), z['target'].astype(float)
                if key == 'salt': p, y = to_salts(p), to_salts(y)
                per.append(np.mean(1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)))
            out.append(np.mean(per))
        return float(np.mean(out))
    full = r2([f'main_recipe_s{i}' for i in range(5)], 'el')
    conc = r2([f'abl_conconly_s{i}' for i in range(3)], 'el')
    check('oracle ablation R2 and sign (X minus full)', close(M['AblFull']['value'], full) and close(M['AblConc']['value'], conc) and close(M['AblConcD']['value'], conc - full)
          and close(M['AblDropConc']['value'], full - conc) and close(M['RsingleThree']['value'], r2([f'main_recipe_s{i}' for i in range(5)], 'salt')))


def oracle_zoom_mg(work, N):
    factor, top = [], []
    for s in range(5):
        P, Y = [], []
        for k in range(5):
            z = np.load(work / 'results/cv5' / f'main_recipe_s{s}' / f'fold{k}/pred_test.npz'); P.append(z['pred'].astype(float)); Y.append(z['target'].astype(float))
        p, y = to_salts(np.concatenate(P))[:, 2], to_salts(np.concatenate(Y))[:, 2]
        lo, hi = p[np.abs(y - 0.25) < 1e-4].mean(), p[np.abs(y - 2.0) < 1e-4].mean()
        factor.append(hi / lo); top.append(hi / 2)
    check('oracle ZoomMgPred / ZoomMgTop (per seed, pooled over the folds)', close(N['macros']['ZoomMgPred']['value'], np.mean(factor), 1e-6) and close(N['macros']['ZoomMgTop']['value'], np.mean(top), 1e-6),
          f"{N['macros']['ZoomMgPred']['value']:.6f} vs {np.mean(factor):.6f}")


def oracle_session(N, work):
    def pooled(runs, salt=False):
        out = []
        for r in runs:
            P, Y = [], []
            for k in range(5):
                z = np.load(work / 'results/cv5' / r / f'fold{k}/pred_test.npz'); P.append(z['pred'].astype(float)); Y.append(z['target'].astype(float))
            p, y = np.concatenate(P), np.concatenate(Y)
            if salt: p, y = to_salts(p), to_salts(y)
            out.append((1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)))
        return np.mean(out, 0)
    full = pooled([f'main_session_s{i}' for i in range(5)]).mean()
    base = {n: pooled([f"{CFG['formal']['baselines'][n]['session']}_s{i}" for i in range(5)]).mean() for n in NETS}
    M = N['macros']; order = sorted(base.values(), reverse=True)
    check('oracle session split (pooled): full, baselines, differences, range',
          close(M['SessFull']['value'], full) and close(M['SessN']['value'], 379) and close(M['SessResNet']['value'], base['resnet50']) and close(M['SessBaseLo']['value'], order[-1])
          and close(M['SessBaseHi']['value'], order[1]) and close(M['SessDResNet']['value'], full - base['resnet50']) and close(M['SessDRange']['value'][1], full - order[-1])
          and close(M['SessGainBest']['value'], full - order[0]) and close(M['SessFullMg']['value'], pooled([f'main_session_s{i}' for i in range(5)], True)[2]))


def oracle_thesis(path, work, splits, meta):
    from sklearn.metrics import r2_score
    T = json.loads(path.read_text())
    ens = CFG['formal']['ensembles']['Ours, 7-run ensemble']['recipe']
    vals = {k: [] for k in ('r2_element_mean', 'r2_flat', 'r2_recipe_flat', 'null_flat', 'hardness_droplet')}
    P_all, Y_all, N_all = [], [], []
    for k in range(5):
        P = []
        for r in ens:
            z = np.load(work / 'results/cv5' / r / f'fold{k}/pred_test.npz'); o = np.argsort(z['sample_ids']); P.append(z['pred'][o].astype(float)); y = z['target'][o].astype(float); ids = z['sample_ids'][o]
        p = np.mean(P, 0)
        null = np.tile(truth_of(meta, splits['recipe'].folds[k]['train']).mean(0), (len(ids), 1))
        rec = np.array(['_'.join(str(i).split('_')[:2]) for i in ids])
        pr = np.array([p[rec == r].mean(0) for r in sorted(set(rec))]); yr = np.array([y[rec == r].mean(0) for r in sorted(set(rec))])
        vals['r2_element_mean'].append(r2_score(y, p)); vals['r2_flat'].append(r2_score(y.ravel(), p.ravel())); vals['r2_recipe_flat'].append(r2_score(yr.ravel(), pr.ravel()))
        vals['null_flat'].append(r2_score(y.ravel(), null.ravel()))
        h = lambda e: np.digitize(100.09 * (e[:, 1] + e[:, 3]), [60, 120, 180])
        vals['hardness_droplet'].append(np.mean(h(p) == h(y)))
        P_all.append(p); Y_all.append(y); N_all.append(null)
    p, y, nl = map(np.concatenate, (P_all, Y_all, N_all))
    ok = all(close(T['ensemble']['fold'][k]['mean'], np.mean(v), 1e-6) for k, v in vals.items()) and close(T['ensemble']['pooled']['r2_flat']['mean'], r2_score(y.ravel(), p.ravel()), 1e-6) \
        and close(T['ensemble']['pooled']['null_flat']['mean'], r2_score(y.ravel(), nl.ravel()), 1e-6) and len(T['single']['fold']['r2_flat']['seeds']) == 5
    check('oracle thesis_metrics (sklearn r2_score, own recipe means and null predictor)', ok,
          f"synthetic data: element mean {T['ensemble']['fold']['r2_element_mean']['mean']:.3f}, flattened {T['ensemble']['fold']['r2_flat']['mean']:.3f}, no-image flattened {T['ensemble']['fold']['null_flat']['mean']:.3f}")


def oracle_old_new(path, work, old, splits, meta, n_old, n_new):
    D = json.loads(path.read_text())
    rec = splits['recipe']
    for key in ('seen', 'never'):
        for version, res, prefix in (('old', old / 'results/cv5', 'sess_v10'), ('new', work / 'results/cv5', 'main_session')):
            r2 = []
            for s in range(5):
                P, Y = [], []
                for k in range(5):
                    z = np.load(res / f'{prefix}_s{s}' / f'fold{k}/pred_test.npz')
                    keepset = set(rec.folds[k]['test']) if key == 'never' else set(rec.folds[k]['train']) | set(rec.folds[k]['val'])
                    m = np.array([str(i) in keepset for i in z['sample_ids']])
                    P.append(z['pred'][m].astype(float)); Y.append(z['target'][m].astype(float))
                p, y = to_salts(np.concatenate(P)), to_salts(np.concatenate(Y))
                r2.append(1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0))
            row = next(r for r in D['day_subsets']['rows'] if r['subset'] == key and r['label'] == 'Ours (single model)')
            got = [row[version]['mean'][f'R2_{s}'] for s in SALTS]
            check(f'oracle old_new subsets: {key}, {version} predictions', np.allclose(got, np.mean(r2, 0), atol=1e-9) and row[version]['n'] == D['day_subsets']['n'][key])
    check('old_new subsets add up to 379 droplets', sum(D['day_subsets']['n'].values()) == 379, D['day_subsets']['n'])
    check('old_new reference crystal totals equal the planted numbers', D['reference_crystals']['old']['total'] == n_old and D['reference_crystals']['new']['total'] == n_new,
          f"{D['reference_crystals']['old']['total']} / {D['reference_crystals']['new']['total']} vs {n_old} / {n_new}")
    iou = np.mean([np.mean([json.loads((old / 'results/cv5' / r / f'fold{k}/metrics.json').read_text())['drop_iou'] for k in range(5)]) for r in ['e2e_v10'] + [f'e2e_v10_s{i}' for i in range(1, 5)]])
    check('oracle old droplet IoU', close(D['droplet_iou']['按配方划分']['old']['mean'], iou))
    notes = {(r['label'], r['kind']): r['old_note'] for r in D['metrics']['session'] if r['old']}
    ok = '受预训练重叠影响' in notes[('Ours (single model)', 'ours')] and '不受预训练重叠影响' in notes[('No EDS-pretrained init', 'control')] \
        and '没有测试增强' in notes[('ConvNeXt-T', 'baseline')] and all(r['old_note'] for r in D['metrics']['session'] if r['old'] and r['kind'] != 'ensemble')
    check('old_new: every old session row carries its caveat', ok)


# ---------------------------------------------------------------- steps
def step_synth(meta):
    top = BASE / 'synth'
    work, old, logs = top / 'work', top / 'old', top / 'logs'
    built = REUSE and (work / 'results/rev_eval/day.json').is_file()
    if top.exists() and not built: shutil.rmtree(top)
    sp = make_splits(work / 'data/splits', CFG['splits'])
    splits = {t: Split(t, str(sp[t]), meta) for t in ('recipe', 'session')}
    print('reusing the synthetic trees and evaluation outputs' if built else 'building the synthetic trees ...', flush=True)
    if not built:
        build_new(work, splits, meta)
        build_old(old, splits, meta, sp)
    n_new, round_new = make_targets(top / 'targets_new', meta, 1)
    n_old, _ = make_targets(top / 'targets_old', meta, 2)
    runs = [f'main_recipe_s{i}' for i in range(5)]
    truth = fake_identity(work, splits, runs)
    ev, ex = work / 'results/rev_eval', work / 'results/rev_eval_extra'
    ex.mkdir(parents=True, exist_ok=True)
    if not built: evaluate_tree(work, work / 'results/cv5', ev, sp, logs)
    p = json.loads((ev / 'primary_provisional.json').read_text()); p['provisional'] = []   # synthetic: passes as a formal file
    write_json(ev / 'primary.json', p)
    for stale in ('rows', 'out', 'rows_old_new', 'old_eval', 'rows_levels', 'revised', 'eval_bad'):
        if (top / stale).exists(): shutil.rmtree(top / stale)
    make_reference(work, splits, meta, ex / 'reference.json')
    fake_fidelity(ex / 'map_fidelity.json'); fake_cost(ex / 'cost_rev.json'); fake_interventions(ex / 'interventions.json')
    levels_for(work, ev, ex, sp, logs)
    extra = top / 'extra_macros.json'
    extra.write_text(json.dumps([dict(name='IvGCaMg', file=str(ex / 'interventions.json'), path=['swap', 'main_recipe', 'leakage', 'G_CaMg'], format='ci3', definition='G of CaCl2 and MgSO4'),
                                 dict(name='XmTauNaOther', file=str(ex / 'interventions.json'), path=['swap', 'main_recipe', 'rows', {'condition': 'X_M', 'set': 'R5', 'donor_table': 'other'}, 'salts', 'NaHCO3', 'tau', 'value'],
                                      format='f2', definition='X-M tau of NaHCO3, donors of other tables'),
                                 # a deleted inline macro brought back from another analysis (the value is a stand-in)
                                 dict(name='ZoomRecallBig', file=str(ex / 'interventions.json'), path=['swap', 'main_recipe', 'rows', 0, 'salts', 'NaHCO3', 'rho', 'value'], format='pct0', definition='stand-in')]))
    common = ['--selftest', '--results', work / 'results/cv5', '--tta', work / 'results/cv5_tta', '--iv', work / 'results/rev_extra', '--eval', ev, '--extra', ex, '--targets', top / 'targets_new',
              '--out', top / 'out', '--rows', top / 'rows', '--n_boot', N_BOOT, '--extra_macros', extra] + split_args(sp)
    run([HERE / 'manuscript_numbers.py'] + common, logs / 'manuscript_numbers.log')
    out = top / 'out'
    if (out / 'numbers_rev.json').is_file():
        N = json.loads((out / 'numbers_rev.json').read_text())
        inv = {s: [r['macro'] for r in N['inventory'] if r['status'] == s] for s in ('new', 'deleted', 'format', 'UNRESOLVED')}
        check('manuscript_numbers: no section missing, no old macro unresolved', N['provisional'] == ['self-test'] and not inv['UNRESOLVED'], dict(macros=N['n_macros'], **{k: len(v) for k, v in inv.items()}, provisional=N['provisional']))
        three = [r for r in N['inventory'] if not r['file'].startswith('main.tex')]
        check('inventory covers every macro of the three number files', len(three) == len(re.findall(r'\\(?:new|provide)command\{', ''.join((ROOT / '../../manuscript/first_submission' / f).read_text() for f in ('numbers.tex', 'numbers_auto.tex', 'numbers_aug22.tex')))), len(three))
        check('every macro has a definition and numbers_rev.tex is generated from the json', all(m['source']['definition'] for m in N['macros'].values())
              and len(re.findall(r'\\newcommand\{', (out / 'numbers_rev.tex').read_text())) == len(N['macros']))
        check('cross-check with secondary.json compared values', N['cross_check'].get('n_values_compared', 0) > 100, N['cross_check'])
        safely(oracle_e2e_analysis, work, N, CFG['formal']['ensembles']['Ours, 7-run ensemble']['recipe'])
        safely(oracle_compare_runs, work, N)
        safely(oracle_diag_aug22, work, N)
        safely(oracle_identity, N, truth, meta)
        safely(oracle_steps, N, work)
        safely(oracle_session, N, work)
        check('NRound equals the planted number of round droplets', N['macros']['NRound']['value'] == round_new, f"{N['macros']['NRound']['value']} vs {round_new}")
        check('extra macros resolved', close(N['macros']['IvGCaMg']['value']['value'], 0.3) and N['macros']['XmTauNaOther']['tex'] == '0.10', N['macros']['IvGCaMg']['tex'])
        check('an extra macro brings a deleted strata macro back', 'ZoomRecallBig' in inv['new'] and 'ZoomRecallBig' not in inv['deleted'] and N['macros']['ZoomRecallBig']['tex'] == '20\\%', N['macros']['ZoomRecallBig']['tex'])
        revive = top / 'extra_bad.json'
        revive.write_text(json.dumps([dict(name='IntNa', file=str(ex / 'interventions.json'), path=['swap', 'main_recipe', 'rows', 0, 'salts', 'NaHCO3', 'tau', 'value'], format='f2', definition='withdrawn')]))
        t = run([HERE / 'manuscript_numbers.py'] + [revive if a == extra else a for a in common] + ['--rows', top / 'rows_bad', '--out', top / 'out_bad'], logs / 'manuscript_numbers_revive.log', expect=1)
        check('a withdrawn macro cannot be brought back', 'listed as deleted' in t and 'IntNa' in t)
        safely(oracle_zoom_mg, work, N)
        safely(check_tables, out, N)
        safely(check_revised, top, common, N, logs)
        before = (out / 'numbers_rev.tex').read_text().splitlines()[2:]
        t = run([HERE / 'manuscript_numbers.py'] + common, logs / 'manuscript_numbers_rerun.log')
        check('rerun reuses all cached sections and gives the same macros', t.count(': reused ') == 12 and (out / 'numbers_rev.tex').read_text().splitlines()[2:] == before, f"{t.count(': reused ')} sections reused")
        os.utime(ex / 'cost_rev.json')
        t = run([HERE / 'manuscript_numbers.py'] + common, logs / 'manuscript_numbers_touch.log')
        check('a changed input recomputes only its section', t.count(': reused ') == 11 and 'section cost:' in t and 'cost: reused' not in t)
        (ex / 'map_fidelity.json').rename(ex / 'map_fidelity.keep')
        t = run([HERE / 'manuscript_numbers.py'] + common, logs / 'manuscript_numbers_missing.log', expect=1)
        check('a missing source stops the run and is named', 'fidelity' in t and 'map_fidelity.json' in t)
        (ex / 'map_fidelity.keep').rename(ex / 'map_fidelity.json')
        s = json.loads((ev / 'secondary.json').read_text()); s['splits']['recipe']['Ours (single model)']['mean']['R2_mean3'] += 1e-3
        bad = top / 'eval_bad'; shutil.copytree(ev, bad); write_json(bad / 'secondary.json', s)
        t = run([HERE / 'manuscript_numbers.py'] + [bad if a == ev else a for a in common], logs / 'manuscript_numbers_crosscheck.log', expect=1)
        check('a disagreement with secondary.json stops the run', 'differ from secondary.json' in t)
        run([HERE / 'manuscript_numbers.py'] + common, logs / 'manuscript_numbers_final.log')
    run([HERE / 'thesis_metrics.py', '--selftest', '--results', work / 'results/cv5', '--out', top / 'out'] + split_args(sp), logs / 'thesis_metrics.log')
    if (top / 'out/thesis_metrics.json').is_file(): safely(oracle_thesis, top / 'out/thesis_metrics.json', work, splits, meta)
    on = [HERE / 'old_new_table.py', '--selftest', '--results', work / 'results/cv5', '--old_results', old / 'results/cv5', '--new_eval', ev, '--old_eval', top / 'old_eval',
          '--interventions', ex / 'interventions.json', '--swap_pairs', ex / 'none.json', '--old_swap', old / 'results/analysis/infer_summary.json', '--old_targets', top / 'targets_old',
          '--new_targets', top / 'targets_new', '--old_recipe_split', ROOT / CFG['splits']['recipe'], '--out', top / 'out', '--rows', top / 'rows_old_new', '--n_boot', N_BOOT] + split_args(sp)
    run(on, logs / 'old_new_table.log')
    if (top / 'out/old_new.json').is_file():
        safely(oracle_old_new, top / 'out/old_new.json', work, old, splits, meta, n_old, n_new)
        t = run(on, logs / 'old_new_table_rerun.log')
        check('old_new_table rerun does not run the old evaluation again', t.count('not run again') == 3)
    run([HERE / 'manuscript_numbers.py', '--results', work / 'results/cv5', '--selftest', '--out', ROOT / 'results/rev_eval_extra'], logs / 'guard.log', expect=2)


def levels_for(work, ev, ex, sp, logs):
    """levels.json from the synthetic predictions through eval_levels.py (the script that writes the real one)."""
    old = work / 'results/old_for_levels'
    src = work / 'results/cv5_tta/step3_oracle_maps'
    for k in range(5):
        d = old / 'step3_oracle_maps' / f'fold{k}'; d.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / f'fold{k}/pred_test_tta.npz', d / 'pred_test.npz'); (d / 'metrics.json').write_text('{}')
    cfg = ex.parent / 'levels_cfg.json'
    cfg.write_text(json.dumps(dict(splits={t: str(sp[t]) for t in ('recipe', 'session')})))
    run([HERE / 'eval_levels.py', '--selftest', '--part', 'test', '--config', cfg, '--results', work / 'results/cv5', '--old_results', old, '--tta_results', work / 'results/cv5_tta',
         '--c_results', work / 'results/rev_extra_c', '--primary', ev / 'primary.json', '--out', ex, '--rows', work / 'results/rows_levels', '--n_boot', N_BOOT, '--allow_missing'], logs / 'eval_levels.log')


def check_tables(out, N):
    bad = []
    for f in ('tab_main_rev.tex', 'tab_session_rev.tex', 'tab_steps_rev.tex', 'tab_ablation_rev.tex'):
        t = (out / f).read_text()
        spec = re.search(r'\\begin\{tabular\}\{([^\n]*)\}\n', t).group(1)
        ncol = len(re.findall(r'[lcr]', spec.replace('@{}', '')))
        for line in t.split('\\midrule', 1)[1].split('\\bottomrule')[0].splitlines():
            if line.endswith('\\\\') and '\\multicolumn' not in line:
                cells = len(re.findall(r'(?<!\\)&', line)) + 1
                if cells != ncol: bad.append(f'{f}: {cells} cells, {ncol} columns: {line[:50]}')
        if '$$' in t: bad.append(f'{f}: broken minus signs')
    n_abl = len([l for l in (out / 'tab_ablation_rev.tex').read_text().splitlines() if l.endswith('\\\\') and '\\multicolumn' not in l and '&' in l]) - 1
    check('LaTeX tables: column counts consistent, ablation table has the full model and 21 settings', not bad and n_abl == 22, bad[:3] or f'{n_abl} rows')


def check_revised(top, common, N, logs):
    d = top / 'revised'; d.mkdir(exist_ok=True)
    shutil.copy(top / 'out/numbers_rev.tex', d / 'numbers_rev.tex')
    good = ('\\documentclass{article}\n\\input{numbers_rev}\n\\newcommand{\\Rsq}{$R^2$}\n\\newcommand{\\mgso}{\\ensuremath{\\mathrm{MgSO_4}}}\n\\begin{document}\n'
            '\\section{R} \\Rsq{} of \\mgso{} is \\RensMg{} and \\RsingleMg{}. \\textbf{bold} $\\pm$ \\ConfMg{}~mM. % \\IntNa in a comment\n\\end{document}\n')
    (d / 'good.tex').write_text(good)
    (d / 'old.tex').write_text('\\newcommand{\\x}{1}\n')
    for f in ('numbers',): (d / f'{f}.tex').write_text('\\newcommand{\\IntNa}{0.90}\n')
    bad = good.replace('\\input{numbers_rev}', '\\input{numbers_rev}\n\\input{numbers}\n\\newcommand{\\ZoomGypS}{5.6}\n\\newcommand{\\MyNumber}{\\textbf{0.73}}\n\\newcommand{\\NRound}{120}') \
        .replace('\\section{R}', '\\section{R} \\IntNa{} \\RbDinoHighLR{} \\NotDefinedMacro{} \\ZoomGypS{} \\MyNumber{}')
    (d / 'bad.tex').write_text(bad)
    t = run([HERE / 'manuscript_numbers.py', '--check_only', '--revised', d / 'good.tex'] + common, logs / 'check_good.log')
    check('revised-manuscript check accepts a clean text', '0 errors' in t)
    t = run([HERE / 'manuscript_numbers.py', '--check_only', '--revised', d / 'bad.tex'] + common, logs / 'check_bad.log', expect=1)
    want = ['inputs numbers:', '\\IntNa ', '\\RbDinoHighLR ', '\\NotDefinedMacro ', '\\ZoomGypS', '\\MyNumber', '\\NRound is defined locally']
    missing = [w for w in want if w not in t]
    check('revised-manuscript check reports old inputs, deleted, unknown, hand-typed and doubly defined macros', not missing, missing or re.findall(r'(\d+) errors', t))
    # ways round the check: redefinitions, \def with a typed number, an old table, a generated macro without a value
    shutil.copy(ROOT / '../../manuscript/first_submission/tab_main.tex', d / 'tab_main.tex')
    sneaky = good.replace('\\input{numbers_rev}', '\\input{numbers_rev}\n\\renewcommand{\\RensAll}{0.999}\n\\def\\MyDef{0.55}\n\\def\\NRound{120}\n\\let\\ConfNa\\ConfCa\n\\renewcommand*{\\IntNa}{0.90}') \
        .replace('\\section{R}', '\\section{R} \\RensAll{} \\MyDef{} \\input{tab_main}')
    (d / 'sneaky.tex').write_text(sneaky)
    t = run([HERE / 'manuscript_numbers.py', '--check_only', '--revised', d / 'sneaky.tex'] + common, logs / 'check_sneaky.log', expect=1)
    want = ['\\RensAll is redefined', '\\MyDef = {0.55} is a number', '\\NRound is redefined', '\\ConfNa is redefined', '\\IntNa is redefined', 'inputs tab_main.tex: a table or number file of the first submission']
    missing = [w for w in want if w not in t]
    check('revised-manuscript check catches renewcommand / def / let of numbers and the old tables', not missing and re.search(r'^7 errors', t, re.M), missing or re.findall(r'(\d+) errors', t))
    layout = good.replace('\\input{numbers_rev}', '\\input{numbers_rev}\n\\renewcommand{\\topfraction}{0.95}\\renewcommand{\\arraystretch}{1.22}\n\\def\\refpic#1{Fig.~\\ref{#1}}') \
        .replace('\\section{R}', '\\section{R} \\refpic{fig:a} \\input{tab_main_rev}')
    (d / 'layout.tex').write_text(layout); shutil.copy(top / 'out/tab_main_rev.tex', d / 'tab_main_rev.tex')
    t = run([HERE / 'manuscript_numbers.py', '--check_only', '--revised', d / 'layout.tex'] + common, logs / 'check_layout.log')
    check('revised-manuscript check accepts layout redefinitions, a text macro with parameters and the generated table', re.search(r'^0 errors', t, re.M))
    num = json.loads((top / 'out/numbers_rev.json').read_text())
    num['macros']['RensMg']['tex'] = '--'
    write_json(top / 'out_novalue/numbers_rev.json', num)
    t = run([HERE / 'manuscript_numbers.py', '--check_only', '--revised', d / 'good.tex'] + [top / 'out_novalue' if a == top / 'out' else a for a in common], logs / 'check_novalue.log', expect=1)
    check('revised-manuscript check reports a used macro without a value', 'has a source but no value' in t and re.search(r'^1 errors', t, re.M))
    # the first-submission text itself, with its number files replaced: only first-submission numbers may be reported
    src = (ROOT / '../../manuscript/first_submission/main.tex').read_text()
    src = src.replace('\\input{numbers}', '\\input{numbers_rev}').replace('\\input{numbers_auto}', '').replace('\\input{numbers_aug22}', '')
    src = '\n'.join(l for l in src.splitlines() if not l.startswith('\\newcommand{\\Zoom'))
    for t_ in ('tab_main', 'tab_session', 'tab_ablation'):
        src = src.replace('\\input{%s}' % t_, '\\input{%s_rev}' % t_)
        shutil.copy(top / f'out/{t_}_rev.tex', d / f'{t_}_rev.tex')
    (d / 'converted.tex').write_text(src)
    log = logs / 'check_converted.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'w') as f:
        r = subprocess.run([sys.executable, str(HERE / 'manuscript_numbers.py'), '--check_only', '--revised', str(d / 'converted.tex')] + [str(a) for a in common], cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    errs = [l for l in log.read_text().splitlines() if l.startswith('ERROR:')]
    gone = {x['macro'] for x in num['inventory'] if x['status'] == 'deleted'} - set(num['macros'])
    other = [l for l in errs if not any(re.search(r'\\' + g + r'(?![A-Za-z])', l) for g in gone)]
    check('first-submission main.tex converted to numbers_rev: no error except its deleted macros', r.returncode == (1 if errs else 0) and not other,
          dict(errors=len(errs), other=other[:4]))


def step_val(meta):
    """real file formats: validation predictions presented as the test part of a validation split."""
    top = BASE / 'val'
    if top.exists(): shutil.rmtree(top)
    work, old, logs = top / 'work', top / 'old', top / 'logs'
    sp = make_splits(work / 'data/splits', CFG['splits'], test_from='val')
    splits = {t: Split(t, str(sp[t]), meta) for t in ('recipe', 'session')}
    real = ROOT / 'results/cv5'
    n = 0
    for tag, name in new_runs():
        for k in range(5):
            src = real / name / f'fold{k}'
            if not (src / 'pred_val.npz').is_file(): continue
            d = work / 'results/cv5' / name / f'fold{k}'; d.mkdir(parents=True, exist_ok=True)
            shutil.copy(src / 'pred_val.npz', d / 'pred_test.npz')
            m = json.loads((src / 'metrics.json').read_text()).get('val_selected', {})        # nothing else of the file is used
            (d / 'metrics.json').write_text(json.dumps(m)); n += 1
    check('validation tree built from pred_val.npz and val_selected', n > 0, f'{n} run folds')
    tta_src = SEL / 'cv5_tta_val'
    for r in ['step3_oracle_maps', 'step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2']:
        for k in range(5):
            d = work / 'results/cv5_tta' / r / f'fold{k}'; d.mkdir(parents=True, exist_ok=True)
            shutil.copy(tta_src / r / f'fold{k}/pred_val_tta.npz', d / 'pred_test_tta.npz'); (d / 'metrics_tta.json').write_text('{}')
    build_old(old, splits, meta, sp)
    ev, ex = work / 'results/rev_eval', work / 'results/rev_eval_extra'
    ex.mkdir(parents=True, exist_ok=True)
    evaluate_tree(work, work / 'results/cv5', ev, sp, logs)
    # outputs of the other scripts' own validation self-tests, if present: their real layouts
    found = {}
    for name, srcs in (('reference.json', [SEL / 'rev_eval_extra/reference.json']), ('map_fidelity.json', [SEL / 'levels_maps_probes/mf/out/map_fidelity.json', SEL / 'blockA_mf_out2/map_fidelity.json']),
                       ('levels.json', [SEL / 'levels_maps_probes/levels_val/out/levels.json']), ('cost_rev.json', [SEL / 'rev_eval_extra/cost_rev.json'])):
        for s in srcs:
            if s.is_file(): shutil.copy(s, ex / name); found[name] = str(s); break
    iv_run_dir = SEL / 'iv/run'
    iv_eval = SEL / 'iv/eval/interventions.json'
    if iv_eval.is_file(): shutil.copy(iv_eval, ex / 'interventions.json'); found['interventions.json'] = str(iv_eval)
    for k in range(5):
        src = iv_run_dir / 'main_recipe_s0' / f'fold{k}'
        if (src / 'identity.npz').is_file():
            d = work / 'results/rev_extra/main_recipe_s0' / f'fold{k}'; d.mkdir(parents=True, exist_ok=True)
            for f in ('identity.npz', 'done.json'): shutil.copy(src / f, d / f)
            found['identity'] = str(src)
    print('outputs of other self-tests used:', json.dumps(found, indent=1))
    args = ['--selftest', '--allow_missing', '--results', work / 'results/cv5', '--tta', work / 'results/cv5_tta', '--iv', work / 'results/rev_extra', '--eval', ev, '--extra', ex,
            '--targets', BASE / 'synth/targets_new', '--out', top / 'out', '--rows', top / 'rows', '--n_boot', N_BOOT, '--identity_runs', 'main_recipe_s0'] + split_args(sp)
    run([HERE / 'manuscript_numbers.py'] + args, logs / 'manuscript_numbers.log')
    if (top / 'out/numbers_rev.json').is_file():
        N = json.loads((top / 'out/numbers_rev.json').read_text())
        present = {m['source']['section'] for m in N['macros'].values()}
        check('manuscript_numbers reads the real file layouts of all sections', {'recipe', 'session', 'reference', 'steps', 'identity', 'fidelity', 'levels', 'cost', 'primary', 'shape'} <= present,
              dict(macros=len(N['macros']), sections=sorted(present), provisional=N['provisional'], warnings=N['warnings'][:8], cross_check=N['cross_check']))
    run([HERE / 'thesis_metrics.py', '--selftest', '--results', work / 'results/cv5', '--out', top / 'out'] + split_args(sp), logs / 'thesis_metrics.log')
    on = [HERE / 'old_new_table.py', '--selftest', '--allow_missing', '--results', work / 'results/cv5', '--old_results', old / 'results/cv5', '--new_eval', ev, '--old_eval', top / 'old_eval',
          '--interventions', ex / 'interventions.json', '--swap_pairs', ex / 'none.json', '--old_swap', old / 'results/analysis/infer_summary.json', '--old_targets', BASE / 'synth/targets_old',
          '--new_targets', BASE / 'synth/targets_new', '--old_recipe_split', ROOT / CFG['splits']['recipe'], '--out', top / 'out', '--rows', top / 'rows_old_new', '--n_boot', N_BOOT] + split_args(sp)
    run(on, logs / 'old_new_table.log')
    if (top / 'out/old_new.json').is_file():
        D = json.loads((top / 'out/old_new.json').read_text())
        check('old_new_table reads the real metrics.json / secondary / interventions layouts', D['droplet_iou'] and D['swap']['new']['rows'],
              dict(subsets=D['day_subsets']['n'], xm_rows=len(D['swap']['new']['rows']), missing=D['missing'][:5]))


def step_disclosure(meta):
    """planted duplicates and a planted leak on synthetic files; registration and splits are read from the real data files."""
    import torch
    from PIL import Image
    top = BASE / 'disclosure'
    if top.exists(): shutil.rmtree(top)
    logs = top / 'logs'
    data = top / 'data'
    rng = np.random.default_rng(3)
    for sid, r in meta.rows.items():
        d = data / r['path']; d.mkdir(parents=True, exist_ok=True)
        for name in ['sem.jpg'] + [f'{e}.jpeg' for e in ELEMENTS]:
            Image.fromarray(rng.integers(0, 256, (8, 10), np.uint8)).save(d / name, quality=95)
    splits = {t: Split(t, CFG['splits'][t], meta) for t in ('recipe', 'session')}
    f0, f1 = splits['recipe'].folds[0]['test'][0], splits['recipe'].folds[1]['test'][0]
    path = lambda sid, name: data / meta.rows[sid]['path'] / name
    shutil.copy(path(f0, 'Mg.jpeg'), path(f1, 'Mg.jpeg'))                      # across droplets of two recipe test folds
    shutil.copy(path(f0, 'C.jpeg'), path(f0, 'O.jpeg'))                        # two files of one droplet
    a, b = splits['recipe'].folds[2]['test'][:2]
    shutil.copy(path(a, 'sem.jpg'), path(b, 'sem.jpg'))                        # two droplets of one recipe
    # runs: a correct one, one without initialisation, and one whose pretraining belongs to another split (leak)
    new = top / 'work'
    (new / 'splits').mkdir(parents=True, exist_ok=True)
    for tag, n in (('recipe', 'cv5_seed2026.json'), ('session', 'session5.json')):
        shutil.copy(ROOT / CFG['splits'][tag], new / 'splits' / n)

    def ck(run_name, k, args):
        d = new / 'results/cv5' / run_name / f'fold{k}'; d.mkdir(parents=True, exist_ok=True)
        torch.save(dict(args=args, epoch=1) if args is not None else dict(epoch=1), d / 'best.pt')
    for k in range(5):
        for tag, n in (('recipe', 'cv5_seed2026.json'), ('session', 'session5.json')):
            ck(f'unet_pc896_{tag}', k, dict(split=f'splits/{n}', fold=k, image_size=896))
            for s in range(5):
                ck(f'main_{tag}_s{s}', k, dict(split=f'splits/{n}', fold=k, init=f'results/cv5/unet_pc896_{tag}/fold{{fold}}/best.pt', size=896, trainval=0, seed=s))
        for s in range(4):
            ck(f'main_recipe_tv_s{s}', k, dict(split='splits/cv5_seed2026.json', fold=k, init='results/cv5/unet_pc896_recipe/fold{fold}/best.pt', size=896, trainval=1, seed=s))
        ck('abl_noinit_s0', k, dict(split='splits/cv5_seed2026.json', fold=k, init='none', size=896))
        ck('sess_leak_s0', k, dict(split='splits/session5.json', fold=k, init='results/cv5/unet_pc896_recipe/fold{fold}/best.pt', size=896))
        ck('base_resnet50_s0', k, None)
    old = top / 'old'
    build_old(old, {t: Split(t, CFG['splits'][t], meta) for t in ('recipe', 'session')}, meta, {t: ROOT / CFG['splits'][t] for t in ('recipe', 'session')})
    base = [HERE / 'data_disclosure.py', '--selftest', '--out', top / 'out', '--rows', top / 'rows', '--workers', '8', '--data', data, '--raw', 'none',
            '--results', new / 'results/cv5', '--init_root', new, '--old_results', old / 'results/cv5', '--old_session_split', old / 'data/splits/session5.json',
            '--old_recipe_split', old / 'data/splits/cv5_seed2026.json', '--parts', 'md5', 'sizes', 'overlap']
    run(base, logs / 'disclosure.log')
    f = top / 'out/disclosure_md5_sizes_overlap.json'
    if f.is_file():
        D = json.loads(f.read_text())
        s = D['md5']['data']['summary']; G = D['md5']['data']['groups']
        check('planted duplicate files are found and classified', s['n_groups'] == 3 and s['groups_across_droplets'] == 2 and s['groups_within_one_droplet'] == 1
              and s['groups_spanning_recipe_test_folds'] == 1 and sum(g['recipe_spans_test_folds'] for g in G if g['file_names'] == ['Mg.jpeg']) == 1, s)
        r = D['overlap']['revision']['runs']
        leak = r['sess_leak_s0']
        independent = 0
        for k in range(5):
            tr = set(splits['recipe'].folds[k]['train']) | set(splits['recipe'].folds[k]['val'])
            independent += len(tr & set(splits['session'].folds[k]['test']))
        check('planted leak (pretraining of another split) is detected; correct runs show zero', leak['test_in_pretraining_train'] + leak['test_in_pretraining_val'] == independent and leak['split_or_fold_mismatch'] == 5
              and all(v['test_in_pretraining_train'] + v['test_in_pretraining_val'] == 0 for k, v in r.items() if k != 'sess_leak_s0') and not D['overlap']['revision']['summary']['all_overlaps_zero'],
              f"leaking droplets {independent}")
        o = D['overlap']['first_submission']
        check('old overlap counts equal an independent count; runs without initialisation are separated', o['total']['in_pretraining_train'] + o['total']['in_pretraining_val'] == independent
              and o['total']['test'] == 379 and any('noinit' in x for x in o['runs_without_pretraining']) and any(x.startswith('sess_v10') for x in o['runs_with_pretraining']), o['total'])
        t = run(base, logs / 'disclosure_rerun.log')
        check('data_disclosure rerun uses its per-file caches', '0 to read' in t)
    run([HERE / 'data_disclosure.py', '--selftest', '--out', ROOT / 'results/rev_eval_extra'], logs / 'disclosure_guard.log', expect=2)


FORMAL_DRIVER = """
import argparse, json, sys
sys.path.insert(0, sys.argv[1])
import manuscript_numbers as MN
cfg = json.loads(open(sys.argv[2]).read())
MN.guard_selftest()                                   # the real result directories cannot be opened
ctx = MN.Ctx(argparse.Namespace(**cfg))               # selftest=False: the checks of a formal run
S = {}
for name, inputs, compute in MN.SECTIONS:
    inputs(ctx)
    try:
        S[name] = json.loads(json.dumps(MN.clean(compute(ctx))))
    except (MN.Missing, MN.EvalError) as e:
        print(f'STOP {name}: {e}'); sys.exit(1)
macros = {}
for r in S.values():
    assert not set(macros) & set(r['macros']); macros.update(r['macros'])
try:
    check = MN.cross_check(S, ctx, macros)
except (MN.Missing, MN.EvalError) as e:
    print(f'STOP cross_check: {e}'); sys.exit(1)
inv, unresolved = MN.inventory(ctx, macros)
MN.tables(S, macros)
MN.inventory_md(inv)
json.dump(dict(macros={k: v['tex'] for k, v in macros.items()}, unresolved=unresolved, compared=check['n_values_compared'],
               warnings=[w for r in S.values() for w in r['warnings']]), open(sys.argv[3], 'w'))
print(f"formal branches: {len(macros)} macros, {len(unresolved)} unresolved, {check['n_values_compared']} values cross-checked")
"""


def step_formal(meta):
    """the formal-mode branches of manuscript_numbers.py (seed counts, status flags of the other blocks' files, 22 August
    macros) on the synthetic tree of step synth; needs that tree, writes below numbers/formal."""
    syn, top = BASE / 'synth', BASE / 'formal'
    work, logs = syn / 'work', top / 'logs'
    if not (syn / 'out/numbers_rev.json').is_file():
        check('step formal: the tree of step synth exists', False, str(syn)); return
    if top.exists(): shutil.rmtree(top)
    shutil.copytree(work / 'results/rev_eval', top / 'eval')
    (top / 'extra').mkdir(parents=True)
    for f in ('reference.json', 'map_fidelity.json', 'levels.json', 'cost_rev.json', 'interventions.json'):
        shutil.copy(work / 'results/rev_eval_extra' / f, top / 'extra' / f)

    def patch(path, **kv):
        d = json.loads(path.read_text()); old = {k: d.get(k) for k in kv}; d.update(kv); write_json(path, d); return old
    patch(top / 'eval/secondary.json', provisional=[])
    patch(top / 'extra/levels.json', selftest=False, n_boot=1000)
    # the synthetic reference / extra-macro files name the synthetic extra directory: the formal copy is used instead
    extra = top / 'extra_macros.json'
    extra.write_text((syn / 'extra_macros.json').read_text().replace(str(work / 'results/rev_eval_extra'), str(top / 'extra')))
    sp = {t: syn / 'work/data/splits' / n for t, n in (('recipe', 'cv5_seed2026.json'), ('session', 'session5.json'))}
    cfg = dict(results=str(work / 'results/cv5'), tta=str(work / 'results/cv5_tta'), iv=str(work / 'results/rev_extra'), eval=str(top / 'eval'), extra=str(top / 'extra'),
               targets=str(syn / 'targets_new'), manuscript='../../manuscript/first_submission', config=None, meta=None, split=[f'{t}={p}' for t, p in sp.items()], n_boot=N_BOOT,
               selftest=False, identity_runs=None, extra_macros=str(extra), allow_missing=False)
    (top / 'cfg.json').write_text(json.dumps(cfg)); (top / 'driver.py').write_text(FORMAL_DRIVER)
    drv = [top / 'driver.py', HERE, top / 'cfg.json', top / 'result.json']
    run(drv, logs / 'formal.log')
    if (top / 'result.json').is_file():
        R = json.loads((top / 'result.json').read_text())
        N = json.loads((syn / 'out/numbers_rev.json').read_text())
        ref = {k: v['tex'] for k, v in N['macros'].items()}
        diff = sorted(k for k in set(ref) | set(R['macros']) if ref.get(k) != R['macros'].get(k))
        check('formal branches give the macros of the self-test run, nothing unresolved', not diff and not R['unresolved'] and R['compared'] > 100 and {'AugFullMAE', 'AugResidOther', 'ZoomSeedCaLo'} <= set(R['macros']),
              dict(macros=len(R['macros']), different=diff[:5], unresolved=R['unresolved'][:3], warnings=R['warnings'][:4]))
    refusals = [('secondary.json provisional', top / 'eval/secondary.json', dict(provisional=['x']), 'secondary.json is provisional'),
                ('levels.json of a self-test', top / 'extra/levels.json', dict(selftest=True), 'not the formal test result'),
                ('reference.json on validation', top / 'extra/reference.json', dict(part='val'), "'val' output"),
                ('map_fidelity.json with a failed check', top / 'extra/map_fidelity.json', dict(old_check_passed=False), 'not the complete test result'),
                ('cost_rev.json of a self-test', top / 'extra/cost_rev.json', dict(selftest=True), 'self-test output'),
                ('primary.json provisional', top / 'eval/primary.json', dict(provisional=['x']), 'is provisional')]
    for name, path, change, expect in refusals:
        old = patch(path, **change)
        t = run(drv, logs / f'refuse_{path.stem}.log', expect=1)
        check(f'a formal run refuses {name}', expect in t, t.strip().splitlines()[-1][:160] if t.strip() else '')
        patch(path, **old)
    done = work / 'results/rev_extra/main_recipe_s3/fold2/done.json'
    keep = done.read_text(); patch(done, repro=dict(passed=False))
    t = run(drv, logs / 'refuse_identity.log', expect=1)
    check('a formal run refuses an identity output that did not reproduce', 'reproduced test output' in t)
    done.write_text(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--steps', nargs='+', default=['synth', 'val', 'disclosure', 'formal'], choices=['synth', 'val', 'disclosure', 'formal'])
    ap.add_argument('--reuse', action='store_true', help='synth: keep the synthetic predictions and evaluation outputs of an earlier call')
    a = ap.parse_args()
    global REUSE
    REUSE = a.reuse
    BASE.mkdir(parents=True, exist_ok=True)
    meta = Meta()
    for s in a.steps:
        print(f'===== step {s}', flush=True)
        dict(synth=step_synth, val=step_val, disclosure=step_disclosure, formal=step_formal)[s](meta)
    n_fail = sum(not ok for _, ok, _ in CHECKS)
    write_json(BASE / f"summary_{'_'.join(a.steps)}.json", dict(n_checks=len(CHECKS), n_failed=n_fail, checks=[dict(name=n, passed=ok, detail=d) for n, ok, d in CHECKS]))
    print(f'{len(CHECKS) - n_fail} of {len(CHECKS)} checks passed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
