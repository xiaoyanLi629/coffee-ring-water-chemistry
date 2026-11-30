#!/usr/bin/env python
"""Checks of the evaluation scripts (CPU only; reads old results read-only, writes only below --work, removed at the end).

usage: OMP_NUM_THREADS=4 python scripts/rev/eval_selftest.py [--keep]

A. selection rule on hand-made score tables
B. eval_select.py end to end on synthetic development runs (noise added to the true concentrations), including the refusal
   to read recipe pred_test.npz, wrong-split runs, missing seeds and the lock of selection.json
C. numbers of the first submission reproduced from ../../results (single model, ensemble, session, bootstrap intervals,
   within-day R2, detector mode, reference predictors, two-table-day AUC of the planning analysis)
D. eval_primary.py / eval_secondary.py / eval_day.py run through on the old runs
E. eval_check_runs.py on synthetic logs, real smoke outputs of the revised training scripts (if present), and agreement
   of the run names and arguments of the job lists of scripts/rev/jobs.py (if present) with the evaluation scripts
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from eval_check_runs import DEFAULTS as CHECK_DEFAULTS, check_args, parse_args_line
from eval_common import (ROOT, SALTS, Meta, Split, boot_values, difference, discover, evaluate, load_group, load_pred, recipe_resamples, run_entry,
                         run_seed, to_salts)
from eval_config import apply_final_meta, load_config
from eval_select import decide, decide_fold, lock_changes

HERE = Path(__file__).resolve().parent
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''), flush=True)


def near(a, b, tol):
    return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol))


def run(script, *args):
    p = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    return p.returncode, p.stdout + p.stderr


# ---------------------------------------------------------------- A
def test_rule():
    S = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
    sc = lambda **kw: {k: dict(R=v[0], S=v[1]) for k, v in kw.items()}
    d = decide(sc(C0=(0.60, 0.50), C1=(0.61, 0.51), C2=(0.6119, 0.5119)), S)
    check('rule: dP 0.010 and 0.0119 are not eligible -> C0', d['final'] == 'C0' and d['eligible'] == [])
    d = decide(sc(C0=(0.60, 0.50), C1=(0.612, 0.512)), S)
    check('rule: dP exactly 0.012 is eligible', d['final'] == 'C1')
    d = decide(sc(C0=(0.60, 0.50), C1=(0.70, 0.489), C2=(0.589, 0.60)), S)
    check('rule: a drop above 0.01 on either dev set disqualifies', d['final'] == 'C0' and d['eligible'] == [])
    d = decide(sc(C0=(0.60, 0.50), C1=(0.70, 0.49)), S)
    check('rule: a drop of exactly 0.01 is allowed', d['final'] == 'C1')
    base = dict(C0=(0.60, 0.50), C1=(0.63, 0.53), C5=(0.65, 0.55))
    d = decide(sc(**base), S)
    check('rule: two eligible without combination -> combo_required', d['status'] == 'combo_required' and d['combo']['name'] == 'C1C5' and d['final'] is None)
    check('rule: combination with P equal to the best single is used', decide(sc(**base, C1C5=(0.65, 0.55)), S)['final'] == 'C1C5')
    check('rule: combination below the best single -> best single', decide(sc(**base, C1C5=(0.649, 0.549)), S)['final'] == 'C5')
    v = dict(C0=0.60, C1=0.605, C2=0.64, C3=0.62)
    check('nested: two eligible, combination not trained -> best single, listed', decide_fold(v, S) == dict(eligible=['C2', 'C3'], combo_missing='C2C3', choice='C2'))
    check('nested: trained combination of the fold eligible set is compared', decide_fold(dict(v, C2C3=0.66), S)['choice'] == 'C2C3' and decide_fold(dict(v, C2C3=0.63), S)['choice'] == 'C2')
    check('nested: nothing eligible -> C0', decide_fold(dict(C0=0.6, C1=0.611), S)['choice'] == 'C0')
    L = lambda final, folds, miss: dict(families=dict(ours=dict(final=final, nested=dict(per_fold=folds, combos_missing=miss))))
    a = L('C2', ['C0', 'C2', 'C0', 'C0', 'C0'], {'1': 'C2C3'})
    c = lock_changes(a, L('C2', ['C0', 'C2C3', 'C0', 'C0', 'C0'], {}))
    check('lock: a nested change is accepted only for a fold whose combination was missing',
          c['nested'] and not c['finals'] and not c['nested_not_explained'] and lock_changes(a, L('C2', ['C1', 'C2', 'C0', 'C0', 'C0'], {}))['nested_not_explained']
          and lock_changes(a, L('C3', a['families']['ours']['nested']['per_fold'], {}))['finals'])


# ---------------------------------------------------------------- B
def salts_to_elements_np(s):
    na, ca, mg = s[:, 0], s[:, 1], s[:, 2]
    return np.stack([na, ca, 0.5 + 2 * ca, 0.25 + mg, na, 3 * na + 4 * mg, mg], 1)


def fake_runs(res, meta, splits, family, cand, sig_recipe, sig_dev, seeds=range(5)):
    """predictions = truth + sigma * noise; the noise depends on (split, fold, seed) only, so smaller sigma is better."""
    for tag, sigma, part in (('recipe', sig_recipe, 'val'), ('sessiondev', sig_dev, 'test')):
        for s in seeds:
            for f in range(5):
                ids = np.array(splits[tag].folds[f][part]); t = meta.salts(ids)
                z = np.random.default_rng([s, f, len(tag)]).standard_normal(t.shape)
                sg = np.broadcast_to(np.asarray(sigma, float), (5,))[f]
                d = res / f'dev_{family}_{cand}_{tag}_s{s}' / f'fold{f}'; d.mkdir(parents=True, exist_ok=True)
                o = np.random.default_rng(f).permutation(len(ids))               # file order must not matter
                np.savez(d / f'pred_{part}.npz', pred=salts_to_elements_np(t + sg * z)[o].astype(np.float32),
                         target=salts_to_elements_np(t)[o].astype(np.float32), sample_ids=ids[o])
                (d / 'metrics.json').write_text('NOT JSON - must never be read')
                if tag == 'recipe':
                    (d / 'pred_test.npz').write_bytes(b'trap: formal test file, must never be opened')
                    (d / 'train.log').write_text('trap')


def make_dev_split(path, meta):
    """stand-in for cache/splits/session_dev5.json when it does not exist yet (protocol 2.2)."""
    import random
    keys = {i: (int(r['table']), int(r['sample']), int(r['replicate'])) for i, r in meta.rows.items()}
    folds = []
    for k, day in enumerate(['2021-08-15', '2021-08-16', '2021-08-19', '2021-08-23', '2021-08-24']):
        test = [keys[i] for i, r in meta.rows.items() if r['sem_date'] == day]; trec = {t[:2] for t in test}
        rest = [keys[i] for i, r in meta.rows.items() if r['sem_date'] != day and keys[i][:2] not in trec]
        recs = sorted({t[:2] for t in rest}); random.Random(7 + k).shuffle(recs); vrec = set(recs[:len(recs) // 10])
        folds.append(dict(test_days=[day], train=[t for t in rest if t[:2] not in vrec], val=[t for t in rest if t[:2] in vrec], test=test))
    path.write_text(json.dumps(dict(kind='session', folds=folds)))


def test_select(work, meta):
    t0 = time.time()
    cfg = load_config()
    real = ROOT / cfg['splits']['sessiondev']
    dev_path = real if real.is_file() else work / 'session_dev5_standin.json'
    if not real.is_file(): make_dev_split(dev_path, meta)
    print(f'session dev split used: {dev_path}')
    splits = {'recipe': Split('recipe', cfg['splits']['recipe'], meta), 'sessiondev': Split('sessiondev', dev_path, meta)}
    fams = ['swin_tiny_patch4_window7_224', 'convnext_tiny', 'vit_small_patch14_dinov2']

    pool = work / 'pool' / 'cv5'                        # baseline runs, shared by the scenarios through symlinks
    for fam in fams:
        for cand in ('C0', 'C3', 'C5'):
            fake_runs(pool, meta, splits, fam, cand, 0.30, 0.30)
    small = work / 'small.json'                         # 2 seeds and one baseline family keep the other scenarios fast
    small.write_text(json.dumps(dict(dev=dict(seeds=2, families=dict(ours=cfg['dev']['families']['ours'], convnext_tiny=['C0', 'C3', 'C5'])))))

    def scenario(name, spec, extra=(), n=2, short=None):
        res = work / name / 'cv5'; out = work / name / 'out'; res.mkdir(parents=True, exist_ok=True)
        for cand, (a, b) in spec.items(): fake_runs(res, meta, splits, 'ours', cand, a, b, range(n - 1) if cand == short else range(n))
        for d in pool.iterdir():
            fam = d.name[4:d.name.index('_C')]
            if (n == 5 or (fam == 'convnext_tiny' and int(d.name.rsplit('_s', 1)[1]) < n)) and not (res / d.name).exists(): os.symlink(d, res / d.name)
        args = ('--results', res, '--out', out, '--split', f'sessiondev={dev_path}') + (() if n == 5 else ('--config', small)) + tuple(extra)
        code, text = run('eval_select.py', *args)
        print(f'  ({name}: exit {code}, {time.time() - t0:.0f}s)', flush=True)
        j = None
        for fn in ('selection.json', 'selection_combo_required.json', 'selection_provisional.json'):
            if (out / fn).exists(): j = json.loads((out / fn).read_text()); break
        return code, text, j, res, out

    base = {c: (0.30, 0.30) for c in ('C0', 'C1', 'C2', 'C3', 'C4', 'C5')}
    code, text, j, res, out = scenario('s_none', dict(base, C1=(0.299, 0.299)), n=5)       # default configuration
    ok = code == 0 and j and j['families']['ours']['final'] == 'C0' and len(j['families']) == 4
    check('select: default configuration, no eligible candidate -> C0, exit 0, traps untouched', ok, '' if ok else text[-1500:])
    if j:
        check('select: warns that recipe dev runs contain pred_test.npz (not read)', any('--skip_test 1' in w for w in j['warnings']))
        check('select: only pred_val of recipe runs and pred_test of session dev runs were read', all(('_recipe_' in p and p.endswith('pred_val.npz')) or ('_sessiondev_' in p and p.endswith('pred_test.npz')) for p in j['inputs']), f"{len(j['inputs'])} files")
        # independent recomputation of one dev metric
        c = j['families']['ours']['candidates']['C0']; R, Sv = [], []                       # 5 seeds (default configuration)
        for s in range(5):
            r = []
            for f in range(5):
                z = np.load(res / f'dev_ours_C0_recipe_s{s}' / f'fold{f}' / 'pred_val.npz'); P, T = to_salts(z['pred']), to_salts(z['target'])
                r.append(np.mean(1 - ((P - T) ** 2).sum(0) / ((T - T.mean(0)) ** 2).sum(0)))
            R.append(np.mean(r))
            zs = [np.load(res / f'dev_ours_C0_sessiondev_s{s}' / f'fold{f}' / 'pred_test.npz') for f in range(5)]
            P, T = to_salts(np.concatenate([z['pred'] for z in zs])), to_salts(np.concatenate([z['target'] for z in zs]))
            Sv.append(np.mean(1 - ((P - T) ** 2).sum(0) / ((T - T.mean(0)) ** 2).sum(0)))
        check('select: R, S and P agree with an independent recomputation', near([c['R'], c['S'], c['P']], [np.mean(R), np.mean(Sv), (np.mean(R) + np.mean(Sv)) / 2], 1e-9), f"R {c['R']:.4f} S {c['S']:.4f}")
    if j and (HERE / 'jobs.py').is_file():                 # hand-over of the locked selection to the final-stage job list
        c = run('jobs.py', '--config_from_selection', out / 'selection.json', '--config_out', work / 'handover.json')
        d = run('jobs.py', '--stage', 'final', '--config', work / 'handover.json', '--out', work / 'handover.jsonl') if c[0] == 0 else (1, '')
        check('jobs.py accepts the locked selection.json for the final stage', c[0] == 0 and d[0] == 0, (c[1] + d[1])[-500:])

    code, text, j, res, out = scenario('s_lock', dict(base))
    code2, text2 = run('eval_select.py', '--results', res, '--out', out, '--split', f'sessiondev={dev_path}', '--config', small)
    check('select: rerun with the same decision keeps the lock', code == 0 and code2 == 0 and (out / 'selection_rerun.json').exists(), text2[-600:])
    fake_runs(res, meta, splits, 'ours', 'C1', 0.20, 0.20, range(2))
    code3, text3 = run('eval_select.py', '--results', res, '--out', out, '--split', f'sessiondev={dev_path}', '--config', small)
    check('select: a different decision does not overwrite the locked selection', code3 == 1 and 'locked' in text3 and json.loads((out / 'selection.json').read_text())['families']['ours']['final'] == 'C0', text3[-600:])

    code, text, j, *_ = scenario('s_one', dict(base, C3=(0.25, 0.25), C4=(0.15, 0.36)))
    ok = code == 0 and j and j['families']['ours']['final'] == 'C3' and j['families']['ours']['eligible'] == ['C3']
    check('select: one eligible candidate (a candidate failing one dev set is excluded)', ok, '' if ok else text[-1500:])
    if j:
        m = j['families']['ours']['candidates']['C4']
        check('select: C4 has dP >= 0.012 but dS < -0.01', m['dP'] >= 0.012 and m['dS'] < -0.01, f"dP {m['dP']:.4f} dS {m['dS']:.4f}")

    code, text, j, res, out = scenario('s_combo', dict(base, C1=(0.26, 0.26), C5=(0.25, 0.25)))
    check('select: two eligible, combination missing -> exit 2, nothing locked', code == 2 and j and j['families']['ours']['combo']['name'] == 'C1C5' and not (out / 'selection.json').exists(), '' if code == 2 else text[-1500:])
    code, text, j, *_ = scenario('s_combo', dict(base, C1=(0.26, 0.26), C5=(0.25, 0.25), C1C5=(0.22, 0.22)))
    check('select: better combination is chosen', code == 0 and j['families']['ours']['final'] == 'C1C5', '' if code == 0 else text[-1500:])
    code, text, j, *_ = scenario('s_combo2', dict(base, C1=(0.26, 0.26), C5=(0.25, 0.25), C1C5=(0.27, 0.27)))
    check('select: worse combination -> best single', code == 0 and j['families']['ours']['final'] == 'C5', '' if code == 0 else text[-1500:])

    # nested differs from global: C3 helps strongly on folds 0 and 1 of the recipe split only
    code, text, j, *_ = scenario('s_nested', dict(base, C3=([0.15, 0.15, 0.30, 0.30, 0.30], 0.30)))
    n = j and j['families']['ours']['nested']
    check('select: nested per-fold choice uses the fold validation score only', code == 0 and n['per_fold'] == ['C3', 'C3', 'C0', 'C0', 'C0'], str(n and n['per_fold']))
    if j:
        need = j['nested_formal_needed']; final = j['families']['ours']['final']
        check('select: lists the formal runs needed for nested choices', need == ({'C0': [2, 3, 4]} if final == 'C3' else {'C3': [0, 1]}), f'final {final}, needed {need}')

    code, text, j, res, out = scenario('s_seed', base, short='C2')
    check('select: a missing seed is an error', code == 1 and 'ours/C2' in text and not out.joinpath('selection.json').exists(), text[-400:])
    code, text = run('eval_select.py', '--results', res, '--out', out, '--split', f'sessiondev={dev_path}', '--config', small, '--allow_incomplete')
    check('select: --allow_incomplete gives a provisional report only (exit 3)', code == 3 and (out / 'selection_provisional.json').exists() and not (out / 'selection.json').exists(), text[-600:])

    # a recipe run passed off as a session dev run
    over = work / 'override.json'
    over.write_text(json.dumps(dict(dev=dict(json.loads(small.read_text())['dev'], overrides={'ours/C1/sessiondev': 'dev_ours_C1_recipe'}))))
    code, text = run('eval_select.py', '--results', work / 's_one' / 'cv5', '--out', work / 's_trap_out', '--split', f'sessiondev={dev_path}', '--config', over)
    check('select: a recipe run listed as session dev run is rejected', code == 1 and 'recipe and as session dev' in text, text[-400:])
    # session dev run trained on the wrong split (recipe test droplets in its pred_test)
    ids = np.array(splits['recipe'].folds[0]['test']); t = salts_to_elements_np(meta.salts(ids)).astype(np.float32)
    np.savez(work / 's_combo2' / 'cv5' / 'dev_ours_C1_sessiondev_s0' / 'fold0' / 'pred_test.npz', pred=t, target=t, sample_ids=ids)
    code, text = run('eval_select.py', '--results', work / 's_combo2' / 'cv5', '--out', work / 's_wrong_out', '--split', f'sessiondev={dev_path}', '--config', small)
    check('select: session dev predictions on other droplets are rejected', code == 1 and 'wrong split or wrong run' in text, text[-400:])

    # the guard itself, in a fresh process
    trap = work / 's_one' / 'cv5' / 'dev_ours_C0_recipe_s0' / 'fold0'
    code_ = ('import sys; sys.path.insert(0, sys.argv[1]); import numpy as np; from eval_common import install_read_guard\n'
             'install_read_guard([sys.argv[2] + "/pred_val.npz"], [sys.argv[3]])\n'
             'np.load(sys.argv[2] + "/pred_val.npz")["pred"]; n = 0\n'
             'for f in ("pred_test.npz", "metrics.json", "train.log"):\n'
             '    try: open(sys.argv[2] + "/" + f, "rb")\n'
             '    except PermissionError: n += 1\n'
             'try: np.load(sys.argv[4])\n'
             'except PermissionError: n += 1\n'
             'print("blocked", n)')
    old = ROOT.parents[1] / 'results/cv5/e2e_v10/fold0/pred_test.npz'
    p = subprocess.run([sys.executable, '-c', code_, str(HERE), str(trap), str(trap.parents[1]), str(old)], capture_output=True, text=True)
    check('guard: recipe pred_test, metrics, log (also outside the results directory) raise PermissionError', 'blocked 4' in p.stdout, (p.stdout + p.stderr)[-300:])
    return dev_path


# ---------------------------------------------------------------- C
def test_old(meta):
    old = (ROOT / '../../results').resolve()
    if not old.is_dir(): print('old results not found, part C skipped'); return
    res = old / 'cv5'
    cv, ses = Split('recipe', 'data/splits/cv5_seed2026.json', meta), Split('session', 'data/splits/session5.json', meta)
    G = lambda name, sp, spec: load_group(name, res, [n for _, n in discover(res, spec, 'pred_test.npz')[0]], sp, 'test', meta)
    full, sess = G('full', cv, 'e2e_v10'), G('sess', ses, 'sess_v10')
    ens = G('ens', cv, load_config(preset='old')['formal']['ensembles']['Ours, 7-run ensemble']['recipe']).ensemble()
    check('old: 5 seeds of the single model on both protocols', full.n_seeds == 5 and sess.n_seeds == 5, str(full.runs))
    pick = lambda e, m: [e['mean'][f'{m}_{s}'] for s in SALTS]
    for label, g, mode, r2, mae in [('single model fold-mean', full, 'fold', [0.9043, 0.7135, 0.5767], [0.1210, 0.2026, 0.2798]),
                                    ('single model pooled', full, 'pooled', [0.9043, 0.7342, 0.5757], [0.1210, 0.2026, 0.2798]),
                                    ('7-run ensemble fold-mean', ens, 'fold', [0.9284, 0.7291, 0.6155], [0.1065, 0.1969, 0.2647]),
                                    ('7-run ensemble pooled', ens, 'pooled', [0.9284, 0.7462, 0.6159], [0.1065, 0.1969, 0.2647]),
                                    ('session pooled', sess, 'pooled', [0.7602, 0.7269, 0.4926], [0.2327, 0.2015, 0.3052])]:
        e = evaluate(g, mode)
        check(f'old: per-salt R2 and MAE, {label}', near(pick(e, 'R2'), r2, 6e-5) and near(pick(e, 'MAE'), mae, 6e-5),
              'R2 ' + ' '.join(f'{x:.4f}' for x in pick(e, 'R2')) + ' MAE ' + ' '.join(f'{x:.4f}' for x in pick(e, 'MAE')))
    cmp = json.loads((old / 'analysis/compare.json').read_text())
    for tag, g, sp, mode, nets in [('cv5', full, cv, 'fold', load_config(preset='old')['formal']['baselines']), ('session', sess, ses, 'pooled', load_config(preset='old')['formal']['baselines'])]:
        R = recipe_resamples(g.ids); eg, bg = evaluate(g, mode), boot_values(g, mode, R)
        bad, n = [], 0
        for net, spec in nets.items():
            key = cmp['cv5'].get(f'SEM-only {net}', {}).get('full_minus_this') if tag == 'cv5' else cmp['session'].get(f'full_minus_{net}_pooled')
            if key is None: continue
            b = G(net, sp, spec['recipe' if tag == 'cv5' else 'session'])
            d = difference(eg, bg, evaluate(b, mode), boot_values(b, mode, R), 'R2_el7'); n += 1
            if not (near(d['delta'], key['delta'], 6e-5) and near(d['ci95'], key['ci95'], 1.5e-4)): bad.append((net, d, key))
        check(f'old: bootstrap differences and intervals equal results/analysis/compare.json ({tag}, {n} baselines)', n == 11 and not bad, str(bad[:2]))
    A = json.loads((old / 'analysis/e2e_analysis.json').read_text())
    from eval_day import detector, reference_predictors, two_table_auc, within_day
    wd = within_day({'ens': ('ensemble', ens)}, meta)['ens']
    check('old: within-day R2 of the ensemble (A6)', near([wd['CaCl2'], wd['MgSO4']], [A['A6']['within_day_R2_CaCl2'], A['A6']['within_day_R2_MgSO4']], 1e-5), f"{wd['CaCl2']:.4f} {wd['MgSO4']:.4f}")
    det = detector({'ens': ('ensemble', ens)}, meta, 10)['by_mode']['ens']
    check('old: R2 by detector mode of the ensemble (A6)', all(near([det[m]['R2'][s] for s in SALTS], [A['A6']['by_mode'][m]['R2_salt'][s] for s in SALTS], 1e-5) for m in ('BEC', 'SEI')))
    rc = reference_predictors(cv, meta); rs = reference_predictors(ses, meta)
    a = rc['imaging day (train+val)']['fold']; b = rc['detector mode (train+val)']['fold']; c = rs['detector mode (train)']['pooled']
    check('old: day-only / detector-only reference predictors of the planning analysis (recipe train+val, session train)',
          near([a['R2'][s] for s in SALTS], [0.829, -0.221, 0.081], 6e-4) and near(a['MAE']['NaHCO3'], 0.083, 6e-4) and near([b['R2'][s] for s in SALTS], [0.512, -0.030, -0.010], 6e-4)
          and near([c['R2'][s] for s in SALTS], [0.438, -0.003, -0.053], 6e-4), f"day {a['R2']['NaHCO3']:.3f}, detector {b['R2']['NaHCO3']:.3f} / session {c['R2']['NaHCO3']:.3f}")
    au = two_table_auc({'Ours (single model)': ('ours', full), 'ens': ('ensemble', ens), 'cnx': ('baseline', G('cnx', cv, 'base_convnext_tiny'))}, meta, 200)
    got = {k: [au[d]['models'][k]['auc'] for d in sorted(au)] for k in ('Ours (single model)', 'ens', 'cnx')}
    check('old: AUC on the two-table days 16, 19 and 23 August (single, ensemble, ConvNeXt-T)', sorted(au) == ['2021-08-16', '2021-08-19', '2021-08-23'] and
          near(got['Ours (single model)'], [0.948, 1.0, 0.690], 6e-4) and near(got['ens'], [0.987, 1.0, 0.746], 6e-4) and near(got['cnx'], [0.975, 1.0, 0.907], 6e-4), str({k: np.round(v, 3).tolist() for k, v in got.items()}))


# ---------------------------------------------------------------- D
def test_scripts(work, meta):
    if not (ROOT / '../../results/cv5').is_dir(): return
    out = work / 'old_out'
    code, text = run('eval_primary.py', '--preset', 'old', '--out', out)
    check('primary: refuses to run without a locked selection', code == 1 and 'no locked selection' in text)
    sha = lambda p: __import__('hashlib').sha256((ROOT / p).read_bytes()).hexdigest()
    sel = dict(status='final', splits={'recipe': dict(sha256=sha('data/splits/cv5_seed2026.json')), 'session': dict(sha256=sha('data/splits/session5.json'))},
               families=dict(ours=dict(final='C0', nested=dict(per_fold=['C0'] * 5))))
    sp = work / 'sel_c0.json'; sp.write_text(json.dumps(sel))
    code, text = run('eval_primary.py', '--preset', 'old', '--out', out, '--selection', sp)
    check('primary: runs on the old runs with a stand-in selection', code == 0, text[-1200:])
    print(text.strip())
    if code == 0:
        j = json.loads((out / 'primary.json').read_text())
        s = j['splits']['session']; r = j['splits']['recipe']
        best_s = max(s['baselines'], key=lambda n: s['baselines'][n]['mean']['R2_mean3'])
        check('primary: strongest baseline has the highest 3-salt R2 on each split; nested equals global when all folds choose the final candidate',
              s['strongest'] == best_s and r['nested']['identical_to_global'] and abs(r['nested']['nested_minus_global']['delta']) < 1e-12 and not j['provisional'])
        check('primary: single-model 3-salt R2 equals the mean of the verified per-salt values', near(r['ours']['mean']['R2_mean3'], np.mean([0.9043, 0.7135, 0.5767]), 6e-5)
              and near(s['ours']['mean']['R2_mean3'], np.mean([0.7602, 0.7269, 0.4926]), 6e-5))
    # nested path with a different candidate: old 3-seed controls play the main model (C0) and the nested candidate (C1)
    cfg = work / 'nested.json'
    cfg.write_text(json.dumps(dict(formal=dict(ours=dict(recipe='abl10_conconly_init', session='sess10_conconly_init'), nested='abl10_nocrystal', nested_file='pred_test.npz'))))
    sel['families']['ours']['nested']['per_fold'] = ['C1', 'C0', 'C0', 'C1', 'C0']; sp2 = work / 'sel_nested.json'; sp2.write_text(json.dumps(sel))
    code, text = run('eval_primary.py', '--preset', 'old', '--config', cfg, '--out', work / 'nested_out', '--selection', sp2, '--n_boot', 100)
    ok = code == 0
    if ok:
        r = json.loads((work / 'nested_out' / 'primary.json').read_text())['splits']['recipe']
        res = (ROOT / '../../results/cv5').resolve()
        want = []
        for s, suf in enumerate(['', '_s1', '_s2']):
            v = []
            for f, c in enumerate(sel['families']['ours']['nested']['per_fold']):
                z = np.load(res / (('abl10_nocrystal' if c == 'C1' else 'abl10_conconly_init') + suf) / f'fold{f}' / 'pred_test.npz')
                P, T = to_salts(z['pred']), to_salts(z['target']); v.append(np.mean(1 - ((P - T) ** 2).sum(0) / ((T - T.mean(0)) ** 2).sum(0)))
            want.append(np.mean(v))
        ok = near(r['nested']['ours']['mean']['R2_mean3'], np.mean(want), 1e-5) and not r['nested']['identical_to_global'] and r['reported']['source'] == ('nested' if r['nested']['claim_differs'] else 'global')
    check('primary: nested composite takes fold k from the runs of the fold-k choice', ok, text[-900:])
    sel['families']['ours']['nested']['per_fold'] = ['C1', 'C0', 'C0', 'C0', 'C0']; sp2.write_text(json.dumps(sel))
    code, text = run('eval_secondary.py', '--out', work / 'nolock', '--n_boot', 10)
    code2, text2 = run('eval_day.py', '--out', work / 'nolock', '--n_boot', 10)
    check('secondary / day: refuse formal results without a locked selection', code == 1 and code2 == 1 and 'no locked selection' in text and 'no locked selection' in text2, text[-200:] + text2[-200:])
    cfg2 = work / 'nested_missing.json'; cfg2.write_text(json.dumps(dict(formal=dict(nested='does_not_exist_{cand}'))))
    code, text = run('eval_primary.py', '--preset', 'old', '--out', work / 'nested_out3', '--config', cfg2, '--selection', sp2, '--n_boot', 50)
    check('primary: missing nested test predictions are an error', code == 1 and 'nested sensitivity' in text, text[-400:])
    code, text = run('eval_secondary.py', '--preset', 'old', '--out', out)
    check('secondary: runs on the old runs', code == 0, text[-1500:])
    print(text.strip()[-3500:])
    over = work / 'entry.json'                                   # the same baseline given as a run entry with its own directory
    over.write_text(json.dumps(dict(formal=dict(baselines=dict(resnet50=dict(recipe=dict(runs='base_resnet50', results='../../results/cv5', file='pred_test.npz', marker='metrics.json')))))))
    code2, text2 = run('eval_secondary.py', '--preset', 'old', '--config', over, '--out', work / 'entry_out', '--n_boot', 20)
    pick = lambda d: json.loads((d / 'secondary.json').read_text())['splits']['recipe']['ResNet-50']['mean']['R2_mean3']
    check('secondary: a run entry with its own results directory and file names gives the same numbers', code2 == 0 and pick(work / 'entry_out') == pick(out), text2[-600:])
    code, text = run('eval_day.py', '--preset', 'old', '--out', out)
    check('day: runs on the old runs', code == 0, text[-1500:])
    print(text.strip()[-3000:])
    code, text = run('eval_day.py', '--ref_only', '--out', out)
    check('day: --ref_only runs without any model prediction', code == 0, text[-800:])
    for f in ('primary.md', 'secondary.md', 'day.md'):
        if (out / f).exists(): print(f, (out / f).stat().st_size, 'bytes')


# ---------------------------------------------------------------- E
def job_args(job):
    """argv of a job of jobs.py -> the argument dict a run would log."""
    cmd = job['cmd'][2:]
    flags = {cmd[i][2:]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith('--') and not cmd[i + 1].startswith('--')}
    for k in ('fold', 'seed', 'skip_test', 'size', 'photo_aug', 'pool_region', 'substrate_stats', 'no_global', 'detach_concepts', 'trainval'):
        if k in flags: flags[k] = int(flags[k])
    if 'lr' in flags: flags['lr'] = float(flags['lr'])
    return dict(CHECK_DEFAULTS, tta=1, trainval=0, seed=0, skip_test=0) | flags


def job_list(work, *args):
    out = work / f'list_{len(list(work.glob("list_*.jsonl")))}.jsonl'
    p = subprocess.run([sys.executable, str(HERE / 'jobs.py'), *map(str, args), '--out', str(out)], cwd=ROOT, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    if p.returncode: print(f'jobs.py {args} did not run: {p.stderr[-400:]}'); return None, None
    return [json.loads(l) for l in out.read_text().splitlines()], out.with_suffix('.meta.json')


def test_job_lists(work):
    """the job lists of scripts/rev/jobs.py (written by the training part of the campaign), if present."""
    if not (HERE / 'jobs.py').is_file(): return
    cfg = load_config()
    jobs, _ = job_list(work, '--stage', 'dev')
    if jobs:
        bad, names = [], set()
        for j in jobs:
            if j['kind'] not in ('e2e', 'base'): continue
            fam, cand, tag = next((f, c, t) for f in cfg['dev']['families'] for c in cfg['dev']['families'][f] for t in ('recipe', 'sessiondev')
                                  if j['group'].startswith(cfg['dev']['run'].format(family=f, cand=c, tag=t) + '_s'))
            names.add((j['group'], j['fold']))
            bad += [f"{j['group']}: {b}" for b in check_args(job_args(j), fam, cand, tag, j['fold'], int(j['group'].rsplit('_s', 1)[1]), 1 if tag == 'recipe' else 0)]
        want = sum(len(v) for v in cfg['dev']['families'].values()) * 2 * cfg['dev']['seeds'] * 5
        check('jobs.py dev list: run names and arguments agree with eval_config.py and eval_check_runs.py', not bad and len(names) == want, f'{len(names)} of {want} run folds; {bad[:4]}')
    sel = work / 'final_config.json'
    variants = {'swin_tiny_patch4_window7_224': 'C5', 'convnext_tiny': 'C0', 'vit_small_patch14_dinov2': 'C3C5'}
    for mode in ('retrain_all', 'reuse_tta'):
        sel.write_text(json.dumps(dict(main='C1C3', baseline_variants=variants, nested_formal_needed={'C0': [1], 'C3': [4]}, baseline_mode=mode)))
        jobs, meta = job_list(work, '--stage', 'final', '--config', sel, '--allow_unlocked')
        if not jobs: check(f'jobs.py final list ({mode}) generated', False); continue
        c = load_config()
        if mode == 'reuse_tta': apply_final_meta(c, meta)
        have = {(j['group'], j['fold']): j for j in jobs if j['kind'] in ('e2e', 'base')}
        reused = {j['group'] for j in jobs if j['kind'] == 'tta'}
        groups = sorted({g for g, _ in have})
        missing, bad = [], []
        def runs_of(spec):
            return spec if isinstance(spec, list) else [g for g in groups if run_seed(g, spec) is not None]
        def need(label, spec, folds=range(5), family=None, cand=None, tag=None):
            if isinstance(spec, dict):
                if spec['runs'] not in reused: missing.append(f'{label}: {spec}')
                return
            runs = runs_of(spec)
            if not runs or any((r, f) not in have for r in runs for f in folds): missing.append(f'{label}: {spec}'); return
            if family:
                for r in runs:
                    for f in folds:
                        bad.extend(f'{r}: {b}' for b in check_args(job_args(have[r, f]), family, cand, tag, f, run_seed(r, spec), 0))
        for tag in ('recipe', 'session'):
            need(f'ours {tag}', c['formal']['ours'][tag], family='ours', cand='C1C3', tag=tag)
            for net, v in c['formal']['baselines'].items():
                need(f'{net} {tag}', v[tag], family=net, cand=variants.get(net, 'C0'), tag=tag)
        for f, cand in ((1, 'C0'), (4, 'C3')):
            need(f'nested {cand}', c['formal']['nested'].format(cand=cand), [f], 'ours', cand, 'recipe')
        for lab, v in list(c['formal']['controls'].items()) + list(c['formal']['ensembles'].items()):
            if lab in ('896 input',): continue                     # listed only when the main model is not 896 (here it is)
            for tag, spec in v.items(): need(f'{lab} {tag}', spec)
        seeds = {t: sorted(run_seed(g, c['formal']['ours'][t]) for g in runs_of(c['formal']['ours'][t])) for t in ('recipe', 'session')}
        nested_seeds = sorted(run_seed(g, 'nested_ours_C0') for g in runs_of('nested_ours_C0'))
        check(f'jobs.py final list ({mode}): every configured formal, nested, control and ensemble run is produced and passes the checks',
              not missing and not bad and nested_seeds == seeds['recipe'], f'missing {missing[:4]}; bad {bad[:4]}; seeds {seeds}, nested {nested_seeds}')


def test_check_runs(work):
    # logs in the format of src/e2e/train.py (argparse entries, then multi-line tensors) and of cv5_sem_regress.py
    base = dict(fold=0, split='data/splits/session_dev5.json', seed=1, skip_test=0, tta=1, trainval=0, eval_only=False, size=896, photo_aug=0, pool_region=1, substrate_stats=0,
                sem_backbone='resnet50', no_global=0, detach_concepts=0, target_dir='../droplet_mask/e2e_targets_v2', proto='cache/phases/sessiondev_fold{fold}.json',
                crystal_dir='cache/crystal_ds3/sessiondev_res896_fold{fold}')
    e2e = lambda a: 'init from x\nfold 0: train 1 val 1 test skipped; args ' + repr(a)[:-1] + ", 'phase_w': tensor([ 1.,  1., 10.]), 'proto0': tensor([[1., 2.],\n        [3., 4.]])}\nep 1 ...\n"
    a = parse_args_line(e2e(base) + e2e(dict(base, eval_only=True, skip_test=1)))
    check('check_runs: argument line parsed, lines of --eval_only skipped', a['skip_test'] == 0 and a['size'] == 896 and a['sem_backbone'] == 'resnet50' and a['eval_only'] is False)
    ok = check_args(a, 'ours', 'C1C3', 'sessiondev', 0, 1, 0)
    wrong = check_args(a, 'ours', 'C4', 'recipe', 0, 1, 0)
    check('check_runs: a correct C1C3 session dev run passes, the same run listed as recipe C4 fails on every difference',
          ok == [] and {w.split()[0] for w in wrong} == {'--split', '--size', '--pool_region', '--sem_backbone', '--proto', '--crystal_dir'}, str(ok) + ' / ' + str(wrong))
    b = dict(backbone='vit_small_patch14_dinov2.lvd142m', fold=2, split='data/splits/cv5_seed2026.json', seed=0, skip_test=1, tta=1, trainval=0, size=448, photo_aug=1, lr=3e-05,
             target_dir='../droplet_mask/e2e_targets_v2')
    p = parse_args_line('x fold 2\nargs ' + repr(b) + '\n')
    check('check_runs: baseline C5 passes; lr 2e-4 of a ViT is reported', check_args(p, 'vit_small_patch14_dinov2', 'C5', 'recipe', 2, 0, 1) == [] and
          check_args(dict(p, lr=2e-4), 'vit_small_patch14_dinov2', 'C5', 'recipe', 2, 0, 1) != [])
    for f in range(5):                       # whole script on a tiny results directory: one family, only C0
        for tag, split in (('recipe', 'cv5_seed2026'), ('sessiondev', 'session_dev5')):
            d = work / 'chk' / f'dev_convnext_tiny_C0_{tag}_s0' / f'fold{f}'; d.mkdir(parents=True, exist_ok=True)
            (d / 'train.log').write_text('args ' + repr(dict(b, backbone='convnext_tiny.fb', fold=f, split=f'x/{split}.json', photo_aug=0, lr=2e-4, skip_test=int(tag == 'recipe'))) + '\n')
    cfg = work / 'chk.json'; cfg.write_text(json.dumps(dict(dev=dict(families={'convnext_tiny': ['C0']}))))
    code, text = run('eval_check_runs.py', '--stage', 'dev', '--results', work / 'chk', '--config', cfg)
    check('check_runs: dev stage passes on matching logs', code == 0 and '10 run folds checked, 0 problems' in text, text[-600:])
    final_meta = work / 'final.meta.json'
    final_meta.write_text(json.dumps(dict(names=dict(baseline_results={'base_resnet50': 'results/cv5_tta', 'base_convnext_tiny': 'results/cv5'}))))
    cfg = load_config(); n = apply_final_meta(cfg, final_meta)
    r = run_entry(cfg['formal']['baselines']['resnet50']['recipe'], ROOT / 'results/cv5')
    check('final meta: a re-used baseline is read from results/cv5_tta with its test-time-augmentation file names',
          n == 1 and r[0].name == 'cv5_tta' and r[2:] == ('pred_test_tta.npz', 'metrics_tta.json') and cfg['formal']['baselines']['convnext_tiny']['recipe'] == 'base_convnext_tiny', str(r))
    # real smoke runs of the revised training scripts, if they exist (read only)
    smoke = ROOT.parent / 'cache/_codetest_model/runs/r2/train.log'
    if smoke.is_file():
        a = parse_args_line(smoke.read_text())
        check('check_runs: parses a real train.log of src/e2e/train.py', a is not None and a.get('skip_test') == 1 and a.get('pool_region') == 1 and a.get('substrate_stats') == 1
              and 'swin' in a.get('sem_backbone', '') and a.get('photo_aug') == 1 and a.get('size') == 448, str({k: a.get(k) for k in ('skip_test', 'pool_region', 'sem_backbone', 'size')}))
    smoke = ROOT / 'results/_smoke_base'
    if (smoke / 'cnx448/pred_val.npz').is_file() and (smoke / 'split.json').is_file():
        meta = Meta(); a = parse_args_line((smoke / 'cnx448/train.log').read_text())
        fold = json.loads((smoke / 'split.json').read_text())['folds'][a['fold']]           # a one-fold smoke split of recipe keys
        want = {part: [f'T{t}_S{s}_{r}_rep' for t, s in fold[part] for r in range(1, 6)] for part in ('val', 'test')}
        got = {part: load_pred(smoke / f'cnx448/pred_{part}.npz', want[part], meta) for part in want}
        check('load: pred_val / pred_test written by the revised cv5_sem_regress.py pass the droplet and target checks',
              all(got[part][1].shape == (len(want[part]), 7) for part in want), str({k: len(v[0]) for k, v in got.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', default='results/_eval_selftest'); ap.add_argument('--keep', action='store_true')
    ap.add_argument('--parts', default='ABCDE')
    a = ap.parse_args()
    work = ROOT / a.work
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    meta = Meta()
    if 'A' in a.parts: test_rule()
    if 'B' in a.parts: test_select(work, meta)
    if 'C' in a.parts: test_old(meta)
    if 'D' in a.parts: test_scripts(work, meta)
    if 'E' in a.parts: test_check_runs(work); test_job_lists(work)
    if not a.keep: shutil.rmtree(work)
    bad = [n for n, ok in RESULTS if not ok]
    print(f'\n{len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed' + (f'; failed: {bad}' if bad else ''))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
