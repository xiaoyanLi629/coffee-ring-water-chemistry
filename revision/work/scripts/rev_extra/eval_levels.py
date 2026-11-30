#!/usr/bin/env python
"""Protocol amendment 14, section 3.2: calibration and residuals by design level. Secondary analysis, CPU only, reads
prediction files only.

Objects: the main single model (per seed, then averaged), the 7-run ensemble, the strongest baseline on the test set and
the strongest on the validation sets recorded in primary.json (and their 7-run ensembles), the reader of the true EDS maps
without and with test-time augmentation, the staged pipeline (augmented), C0 and C2.  Recipe split: 625 droplets pooled;
objects with day-held-out runs also on the 379 session droplets.

  levels     per salt and design level: n, mean prediction, bias, MAE, RMSE, prediction SD, residual percentiles;
             both least-squares slopes; means by quintile of the prediction
  coverage   cross-fold split conformal (fold f calibrated on the |residuals| of the other folds' test droplets, order
             statistic ceil((n + 1) level), the maximum if that exceeds n); ensembles at 80 / 90 / 95 % for droplets and
             recipe means, all others 90 % for droplets; coverage by true level; sensitivity: calibrated on pred_val of the fold
  recal      single models: linear calibration, inverse-regression debiasing and isotonic regression fitted on pred_val
  residuals  MgSO4 residual correlations, share of the squared error common to the replicates of a recipe, signed bias by
             CaCl2 level / detector mode / imaging day, the 22 August comparison of diag_aug22.py, and ours minus reader /
             strongest baseline (MgSO4 R^2 and 2 mM bias, recipe bootstrap)

formal (cwd = revision/work, after tta_reference.py and infer_res448.py):
  python scripts/rev_extra/eval_levels.py
--selftest: validation predictions (--part val), or synthetic result trees below revision/cache/_selftest_extra.
Writes results/rev_eval_extra/levels.{json,md}, levels_*.csv and results/rev_extra/levels/residuals.csv.
"""
import argparse
import csv
import datetime
import io
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'   # protocol 0.3 item 1 (this script reads no image)

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (N_BOOT, PRIMARY_MODE, SALTS, EvalError, Group, Meta, Split, bundle, ci_of, discover, fail,  # noqa: E402
                         load_group, md_table, protocol_info, recipe_of, recipe_resamples, require_lock, sha256, write_json)
from eval_config import LABEL, load_config  # noqa: E402

SELFTEST = ROOT.parent / 'cache/_selftest_extra'
SALT_LEVELS = {'NaHCO3': [0.25, 0.5, 0.75, 1.0, 2.0], 'CaCl2': [0.5, 0.75, 1.0, 1.5, 2.0], 'MgSO4': [0.25, 0.5, 0.75, 1.0, 2.0]}
MG, CA = SALTS.index('MgSO4'), SALTS.index('CaCl2')
PERCENTILES = [10, 25, 50, 75, 90]
ENSEMBLE_PCT, OTHER_PCT = [80, 90, 95], [90]
RECAL = ['none', 'linear', 'inverse', 'isotonic']
AUG_DAY, AUG_LEVELS = '2021-08-22', (0.5, 0.75)
OURS_ENS = 'Ours, 7-run ensemble'
STAGED = ['step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2']
C_RUNS = {'C0': [f'dev_ours_C0_recipe_s{i}' for i in range(5)], 'C2': [f'dev_ours_C2_recipe_s{i}' for i in range(5)]}
C_LABEL = {'C0': 'C0 (448 input)', 'C2': 'C2 (448 input + substrate statistics)'}
# test predictions of C0 / C2 with 8-fold augmentation, written by infer_res448.py: <dir>/<run>/fold<k>/pred_test.npz, done_test.json last
C_RESULTS, C_FILE, C_MARKER = 'results/rev_extra', 'pred_test.npz', 'done_test.json'
N_SEEDS = 5


# ---------------------------------------------------------------- statistics
def level_rows(P, Y):
    """P (S,N,3), Y (N,3) -> {salt: {level: stats}}; every statistic per seed, then the mean over seeds."""
    out = {}
    for j, salt in enumerate(SALTS):
        out[salt] = {}
        for level in SALT_LEVELS[salt]:
            m = np.isclose(Y[:, j], level)
            if not m.any(): continue
            p = P[:, m, j]; e = p - Y[None, m, j]
            q = np.percentile(e, PERCENTILES, axis=1).mean(1)
            out[salt][f'{level:g}'] = dict(n=int(m.sum()), mean_pred=float(p.mean(1).mean()), bias=float(e.mean(1).mean()),
                                           MAE=float(np.abs(e).mean(1).mean()), RMSE=float(np.sqrt((e ** 2).mean(1)).mean()),
                                           sd_pred=float(p.std(1).mean()), **{f'resid_q{k}': float(v) for k, v in zip(PERCENTILES, q)})
        stray = ~np.isin(np.round(Y[:, j], 4), SALT_LEVELS[salt])
        if stray.any(): fail(f'{salt}: concentrations outside the design levels, e.g. {Y[stray, j][:3]}')
    return out


def ols(x, y):
    """least squares y = a + b x -> (intercept, slope); NaN if x is constant."""
    vx = ((x - x.mean()) ** 2).sum()
    if vx <= 1e-12: return float('nan'), float('nan')
    b = ((x - x.mean()) * (y - y.mean())).sum() / vx
    return float(y.mean() - b * x.mean()), float(b)


def slopes(P, Y):
    out = {}
    for j, salt in enumerate(SALTS):
        pt = np.array([ols(Y[:, j], p[:, j]) for p in P]); tp = np.array([ols(p[:, j], Y[:, j]) for p in P])
        out[salt] = dict(pred_on_true=dict(intercept=float(pt[:, 0].mean()), slope=float(pt[:, 1].mean())),
                         true_on_pred=dict(intercept=float(tp[:, 0].mean()), slope=float(tp[:, 1].mean())))
    return out


def quintiles(P, Y):
    """droplets ordered by the prediction and cut into five groups of (nearly) equal size, per seed; means averaged over seeds."""
    out = {}
    for j, salt in enumerate(SALTS):
        mp, mt, ns = [], [], []
        for p in P:
            parts = np.array_split(np.argsort(p[:, j], kind='mergesort'), 5)
            mp.append([p[i, j].mean() for i in parts]); mt.append([Y[i, j].mean() for i in parts]); ns = [len(i) for i in parts]
        out[salt] = dict(n=ns, mean_pred=np.mean(mp, 0).tolist(), mean_true=np.mean(mt, 0).tolist())
    return out


def conformal_quantile(abs_res, pct):
    """the ceil((n + 1) pct / 100)-th smallest of n absolute residuals, the largest one if that rank exceeds n."""
    n = len(abs_res)
    if n == 0: fail('empty calibration set')
    k = min(((n + 1) * int(pct) + 99) // 100, n)
    return float(np.partition(abs_res, k - 1)[k - 1])


def coverage(Pf, Yf, pct, calib=None):
    """Pf: per fold (S,N_f,3); Yf: per fold (N_f,3). calib None: fold f is calibrated on the test residuals of the other
    folds (same seed or same ensemble); else calib = (P per fold, Y per fold) and fold f uses its own calibration set.
    Coverage and width are means over folds, then over seeds (scripts/conformal.py); strata: share covered among all
    droplets of a true level, mean over seeds."""
    S, F = Pf[0].shape[0], len(Pf)
    q = np.empty((S, F, 3)); hit = [np.empty(p.shape, bool) for p in Pf]
    for s in range(S):
        for f in range(F):
            for j in range(3):
                if calib is None:
                    cal = np.concatenate([np.abs(Pf[g][s, :, j] - Yf[g][:, j]) for g in range(F) if g != f])
                else:
                    cal = np.abs(calib[0][f][s, :, j] - calib[1][f][:, j])
                q[s, f, j] = conformal_quantile(cal, pct)
            hit[f][s] = np.abs(Pf[f][s] - Yf[f]) <= q[s, f][None] + 1e-12
    cov = np.mean([h.mean(1) for h in hit], 0).mean(0)
    allhit = np.concatenate(hit, 1); Y = np.concatenate(Yf)
    out = {}
    for j, salt in enumerate(SALTS):
        strata = {}
        for level in SALT_LEVELS[salt]:
            m = np.isclose(Y[:, j], level)
            if m.any(): strata[f'{level:g}'] = dict(n=int(m.sum()), coverage=float(allhit[:, m, j].mean()))
        out[salt] = dict(coverage=float(cov[j]), width_mM=float((2 * q[:, :, j]).mean()), by_true_level=strata)
    return out


def recipe_means(g):
    """per fold the mean prediction and the truth of every recipe -> (list (S,R,3), list (R,3))."""
    P, Y = [], []
    for ids, p, y in zip(g.ids, g.P, g.Y):
        rec = recipe_of(ids); u = np.unique(rec)
        P.append(np.stack([p[:, rec == r, :3].mean(1) for r in u], 1))
        Y.append(np.stack([y[rec == r, :3][0] for r in u]))
    return P, Y


def recalibrate(method, pv, yv, pt):
    """fit on validation (prediction pv, truth yv), apply to pt; NaN where the fit is undefined."""
    if method == 'none': return pt
    if np.ptp(yv) <= 1e-9 or np.ptp(pv) <= 1e-12: return np.full_like(pt, np.nan)
    if method == 'linear':
        a, b = ols(pv, yv); return a + b * pt
    if method == 'inverse':
        c, d = ols(yv, pv)
        return (pt - c) / d if abs(d) > 1e-8 else np.full_like(pt, np.nan)
    if method == 'isotonic':
        from sklearn.isotonic import IsotonicRegression
        return IsotonicRegression(increasing=True, out_of_bounds='clip').fit(pv, yv).predict(pt)
    raise ValueError(method)


def bias_at(g, j, level=2.0, idx=None):
    """mean signed error of salt j over the droplets of one true level (pooled over folds), mean over seeds."""
    P = g.P if idx is None else [p[:, i] for p, i in zip(g.P, idx)]
    Y = g.Y if idx is None else [y[i] for y, i in zip(g.Y, idx)]
    P, Y = np.concatenate(P, 1), np.concatenate(Y)
    m = np.isclose(Y[:, j], level)
    return float((P[:, m, j] - Y[None, m, j]).mean()) if m.any() else float('nan')


def recalibration(g, val, mode):
    if val.n_seeds != g.n_seeds or len(val.P) != len(g.P): fail(f'{g.name}: validation runs do not match the test runs')
    out = {}
    slopes_inv = []
    for method in RECAL:
        P = []
        for f in range(len(g.P)):
            new = g.P[f].copy()
            for s in range(g.n_seeds):
                for j in range(3):
                    new[s, :, j] = recalibrate(method, val.P[f][s, :, j], val.Y[f][:, j], g.P[f][s, :, j])
                    if method == 'inverse': slopes_inv.append(ols(val.Y[f][:, j], val.P[f][s, :, j])[1])
            P.append(new)
        h = Group(g.name, g.ids, P, g.Y, g.runs)
        with np.errstate(invalid='ignore'):
            r2, mae = bundle(h, mode)
        out[method] = {salt: dict(R2=float(r2[:, j].mean()), MAE=float(mae[:, j].mean()), bias_2mM=bias_at(h, j)) for j, salt in enumerate(SALTS)}
        out[method]['n_undefined_predictions'] = int(sum((~np.isfinite(p[..., :3])).sum() for p in P))
    finite = [v for v in slopes_inv if math.isfinite(v)]
    out['smallest_inverse_regression_slope'] = float(min(finite)) if finite else None
    return out


def residual_series(g):
    """(S, N) MgSO4 residuals over the pooled droplets."""
    ids, P, Y = g.pooled()
    return ids, P[:, :, MG] - Y[None, :, MG], Y[:, MG]


def centre_by_level(e, level):
    out = e.copy()
    for l in np.unique(np.round(level, 4)):
        m = np.isclose(level, l); out[:, m] -= e[:, m].mean(1, keepdims=True)
    return out


def residual_correlation(a, b):
    """mean Pearson r over all pairs of runs of the two series."""
    return float(np.mean([np.corrcoef(x, y)[0, 1] for x in a for y in b]))


def shared_share(ids, e):
    """share of the squared error common to the replicates of a recipe: sum_r n_r mean_r^2 / sum e^2 (mean over runs)."""
    rec = recipe_of(ids); u = np.unique(rec)
    vals = [sum((rec == r).sum() * x[rec == r].mean() ** 2 for r in u) / (x ** 2).sum() for x in e]
    return float(np.mean(vals)), float(len(rec) / len(u))


def structure(series):
    """series: ordered {label: group}, all on the same droplets."""
    names = list(series)
    if not names: return None
    data = {n: residual_series(series[n]) for n in names}
    ids0 = data[names[0]][0]
    for n in names:
        if not np.array_equal(data[n][0], ids0): fail(f'residual structure: {n} covers other droplets')
    corr = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a.split(' [')[0] == b.split(' [')[0]: continue    # two variants of the same model
            ea, eb, lv = data[a][1], data[b][1], data[a][2]
            corr.append(dict(a=a, b=b, r_raw=residual_correlation(ea, eb), r_level_removed=residual_correlation(centre_by_level(ea, lv), centre_by_level(eb, lv))))
    share = {}
    for n in names:
        v, per = shared_share(ids0, data[n][1])
        share[n] = dict(shared_share=v, droplets_per_recipe=per, share_if_replicate_errors_were_independent=1 / per)
    return dict(n_droplets=int(len(ids0)), salt='MgSO4', correlation=corr, shared_within_recipe=share)


def grouped_bias(g, meta):
    ids, P, Y = g.pooled()
    keys = {'CaCl2 level (mM)': np.array([f'{v:g}' for v in np.round(Y[:, CA], 4)]), 'detector mode': meta.col(ids, 'sem_signal'),
            'imaging day': meta.col(ids, 'sem_date')}
    out = {}
    for name, key in keys.items():
        out[name] = {}
        for v in sorted(set(key), key=lambda x: (float(x) if re.fullmatch(r'[\d.]+', str(x)) else 0, str(x))):
            m = key == v
            out[name][str(v)] = dict(n=int(m.sum()), bias_MgSO4=float((P[:, m, MG] - Y[None, m, MG]).mean()), bias_CaCl2=float((P[:, m, CA] - Y[None, m, CA]).mean()))
    return out


def aug22(rec_group, ses_group, meta):
    """diag_aug22.py definitions on the seed-mean residual of MgSO4: day held out (mean of the two level means), other
    held-out days at the same levels (droplet weighted), and the same droplets under the recipe split."""
    ids_s, P_s, Y_s = ses_group.pooled(); e_s = (P_s[:, :, MG] - Y_s[None, :, MG]).mean(0)
    ids_r, P_r, Y_r = rec_group.pooled(); e_r = (P_r[:, :, MG] - Y_r[None, :, MG]).mean(0)
    pos_r = {i: k for k, i in enumerate(ids_r)}
    day = meta.col(ids_s, 'sem_date'); lv = np.round(Y_s[:, MG], 4)
    cells = {}
    for l in AUG_LEVELS:
        m = (day == AUG_DAY) & np.isclose(lv, l)
        if not m.any(): return None
        same = [pos_r[i] for i in ids_s[m] if i in pos_r]
        cells[f'{l:g}'] = dict(n=int(m.sum()), held_out=float(e_s[m].mean()), n_recipe_split=len(same), recipe_split_same_droplets=float(e_r[same].mean()) if same else float('nan'))
    other = (day != AUG_DAY) & np.isin(lv, AUG_LEVELS)
    return dict(day=AUG_DAY, levels_mM=list(AUG_LEVELS), by_level=cells,
                held_out=float(np.mean([c['held_out'] for c in cells.values()])),
                other_held_out_days=float(e_s[other].mean()) if other.any() else float('nan'), n_other=int(other.sum()),
                recipe_split_same_droplets=float(np.mean([c['recipe_split_same_droplets'] for c in cells.values()])))


def paired_differences(pairs, mode, n_boot, cache):
    """pairs: [(label a, group a, label b, group b)] -> a - b of MgSO4 R^2 and 2 mM bias with the recipe bootstrap."""
    out = []
    for la, a, lb, b in pairs:
        if len(a.ids) != len(b.ids) or any(not np.array_equal(x, y) for x, y in zip(a.ids, b.ids)):
            fail(f'{la} and {lb} cover different droplets')
        R = recipe_resamples(a.ids, n_boot)
        vals = []
        for lab, g in ((la, a), (lb, b)):
            if (lab, mode) not in cache:
                point = (float(bundle(g, mode)[0][:, MG].mean()), bias_at(g, MG))
                boot = np.array([(bundle(g, mode, idx)[0][:, MG].mean(), bias_at(g, MG, idx=idx)) for idx in R])
                cache[(lab, mode)] = (point, boot)
            vals.append(cache[(lab, mode)])
        (pa, ba), (pb, bb) = vals
        node = dict(a=la, b=lb)
        for k, name in enumerate(('R2_MgSO4', 'bias_2mM_MgSO4')):
            ci, bad = ci_of(ba[:, k] - bb[:, k])
            node[name] = dict(a=pa[k], b=pb[k], delta=pa[k] - pb[k], ci95=ci, n_nonfinite=bad)
        out.append(node)
    return out


# ---------------------------------------------------------------- loading
def chosen_baselines(args, tag):
    """[(net, role)] of the split: strongest on the test set and strongest on the validation sets."""
    override = {k: dict(kv.split('=', 1) for kv in v.split(',')) if v else {} for k, v in (('test', args.strongest), ('val', args.val_strongest))}
    if override['test'] or override['val'] or args.part == 'val':
        if not override['test'].get(tag): fail(f'--strongest {tag}=<net> is needed (primary.json is not read on validation data)')
        s = override['test'][tag]; v = override['val'].get(tag)
    else:
        p = abs_path(args.primary)
        prim = json.loads(p.read_text())
        if prim.get('provisional'): fail(f'{p} is provisional')
        s = prim['splits'][tag]['strongest']; v = (prim['splits'][tag].get('val_strongest') or {}).get('baseline')
        if v is None: fail(f'{p}: no validation-strongest baseline recorded for {tag}')
    if v is None or v == s:
        return [(s, 'strongest on test' + (' and on validation' if v == s else ''))]
    return [(s, 'strongest on test'), (v, 'strongest on validation')]


def abs_path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class Loader:
    def __init__(self, args, meta, splits):
        self.args, self.meta, self.splits, self.problems = args, meta, splits, []

    def load(self, label, tag, results, spec, fname, marker, n_expected, part):
        where = abs_path(results).resolve()
        complete, incomplete = discover(where, spec, fname, marker=marker)
        if len(complete) != n_expected:
            self.problems.append(f'{tag} {label} ({part}): {len(complete)} of {n_expected} runs complete in {where} (file {fname}); incomplete {incomplete}')
            return None
        return load_group(label, where, [n for _, n in complete], self.splits[tag], part, self.meta, fname=fname)

    def entry(self, label, tag, spec, n_expected, kind, need_val=True):
        """a configured run entry of the revision results -> dict(label, kind, g, val)."""
        part = self.args.part
        g = self.load(label, tag, self.args.results, spec, f'pred_{part}.npz', 'metrics.json', n_expected, part)
        if g is None: return None
        val = None
        if need_val:
            val = g if part == 'val' else self.load(label, tag, self.args.results, spec, 'pred_val.npz', 'metrics.json', n_expected, 'val')
        if kind == 'ensemble':
            g = g.ensemble(label)
        return dict(label=label, kind=kind, g=g, val=val if kind == 'single' else None)


def build_objects(args, cfg, meta, splits):
    L = Loader(args, meta, splits)
    out = {t: {} for t in splits}
    chosen = {t: chosen_baselines(args, t) for t in splits}
    nets_all = sorted(set(n for c in chosen.values() for n, _ in c))
    families = {}                                                # single-model groups under both protocols (22 August)
    for tag in splits:
        o = out[tag]
        e = L.entry('Ours (single model)', tag, cfg['formal']['ours'][tag], N_SEEDS, 'single')
        if e: o['ours'] = e; families.setdefault('ours', {})[tag] = e
        ens = cfg['formal'].get('ensembles', {})
        if tag in ens.get(OURS_ENS, {}):
            e = L.entry(OURS_ENS, tag, ens[OURS_ENS][tag], len(ens[OURS_ENS][tag]), 'ensemble')
            if e: o['ours_ens'] = e
        for net in nets_all:
            if net not in cfg['formal']['baselines']: fail(f'unknown baseline {net}')
            e = L.entry(f'{LABEL.get(net, net)} (single model)', tag, cfg['formal']['baselines'][net][tag], N_SEEDS, 'single')
            if not e: continue
            families.setdefault(f'base:{net}', {})[tag] = e
            role = dict(chosen[tag]).get(net)
            if role is None: continue                             # loaded only for the comparison of the two protocols
            e = dict(e, role=role)
            o[f'base:{net}'] = e
            name = f'{LABEL.get(net, net)}, 7-run ensemble'
            if tag in ens.get(name, {}):
                x = L.entry(name, tag, ens[name][tag], len(ens[name][tag]), 'ensemble')
                if x: o[f'base_ens:{net}'] = dict(x, role=role)
    # recipe split only: reference models and the 448-px candidates
    part = args.part
    refs = [('reader', 'EDS reader, 8-fold augmentation', args.tta_results, ['step3_oracle_maps'], 'pred_test_tta.npz', 'metrics_tta.json', 1),
            ('reader_noTTA', 'EDS reader, no augmentation', args.old_results, ['step3_oracle_maps'], 'pred_test.npz', 'metrics.json', 1),
            ('staged', 'Staged pipeline, 8-fold augmentation', args.tta_results, STAGED, 'pred_test_tta.npz', 'metrics_tta.json', 3)]
    for key, label, res, runs, fname, marker, n in refs:
        if part == 'val':
            L.problems.append(f'recipe {label}: no stored validation predictions (not part of the validation self-test)'); continue
        g = L.load(label, 'recipe', res, runs, fname, marker, n, part)
        if g is not None: out['recipe'][key] = dict(label=label, kind='single', g=g, val=None)
    for c, runs in C_RUNS.items():
        label = C_LABEL[c]
        if part == 'val':
            g = L.load(label, 'recipe', args.results, runs, 'pred_val.npz', 'metrics.json', N_SEEDS, 'val'); val = g
        else:
            g = L.load(label, 'recipe', args.c_results or C_RESULTS, runs, C_FILE, C_MARKER, N_SEEDS, 'test')
            val = L.load(label, 'recipe', args.results, runs, 'pred_val.npz', 'metrics.json', N_SEEDS, 'val')
        if g is not None: out['recipe'][c] = dict(label=label, kind='single', g=g, val=val)
    order = ['ours', 'ours_ens'] + [f'{p}:{n}' for n in nets_all for p in ('base', 'base_ens')] + ['reader', 'reader_noTTA', 'staged', 'C0', 'C2']
    out = {t: {k: o[k] for k in order if k in o} for t, o in out.items()}
    return out, chosen, families, L.problems


# ---------------------------------------------------------------- analysis
def analyse(args, objects, chosen, families, meta):
    res = {}
    residual_rows = []
    for tag, objs in objects.items():
        if not objs: continue
        mode = PRIMARY_MODE[tag]
        base = next(iter(objs.values()))['g']
        entry = dict(mode=mode, n_droplets=int(sum(map(len, base.ids))), objects={},
                     exchangeability_note=None if tag == 'recipe' else '按天留出划分中，各折测试液滴来自不同拍摄日，跨折分割保形所需的可交换性不成立，覆盖率只作描述。')
        for key, o in objs.items():
            g = o['g']
            if any(len(a) != len(b) or not np.array_equal(a, b) for a, b in zip(g.ids, base.ids)):
                fail(f'{tag} {o["label"]}: covers other droplets than {base.name}')
            ids, P, Y = g.pooled(); P, Y = P[..., :3], Y[:, :3]
            r2, mae = bundle(g, mode)
            node = dict(label=o['label'], kind=o['kind'], role=o.get('role'), runs=g.runs, n_runs=len(g.runs),
                        R2={s: float(r2[:, j].mean()) for j, s in enumerate(SALTS)}, MAE={s: float(mae[:, j].mean()) for j, s in enumerate(SALTS)},
                        levels=level_rows(P, Y), slopes=slopes(P, Y), quintiles=quintiles(P, Y), bias_2mM={s: bias_at(g, j) for j, s in enumerate(SALTS)},
                        grouped_bias=grouped_bias(g, meta))
            Pf, Yf = [p[..., :3] for p in g.P], [y[:, :3] for y in g.Y]
            if o['kind'] == 'ensemble':
                RP, RY = recipe_means(g)
                node['coverage'] = {'droplet': {str(p): coverage(Pf, Yf, p) for p in ENSEMBLE_PCT},
                                    'recipe_mean': {str(p): coverage(RP, RY, p) for p in ENSEMBLE_PCT}}
            else:
                node['coverage'] = {'droplet': {str(p): coverage(Pf, Yf, p) for p in OTHER_PCT}}
                v = o.get('val')
                if v is not None:
                    vP, vY = [p[..., :3] for p in v.P], [y[:, :3] for y in v.Y]
                    node['coverage_calibrated_on_fold_validation'] = {'droplet': {str(p): coverage(Pf, Yf, p, calib=(vP, vY)) for p in OTHER_PCT}}
                    node['recalibration'] = recalibration(g, v, mode)
            entry['objects'][key] = node
            mean = P.mean(0)
            for j, s in enumerate(SALTS):
                residual_rows += [[tag, key, str(i), s, f'{Y[k, j]:g}', f'{mean[k, j]:.6f}', f'{mean[k, j] - Y[k, j]:.6f}'] for k, i in enumerate(ids)]
        cache = {}
        pairs = []
        if 'ours' in objs:
            a = ('ours', objs['ours']['g'])
            strongest = f'base:{chosen[tag][0][0]}'
            for other in (['reader'] if tag == 'recipe' else []) + [strongest] + (['reader_noTTA'] if tag == 'recipe' else []):
                if other in objs: pairs.append((a[0], a[1], other, objs[other]['g']))
            sens = f'base_ens:{chosen[tag][0][0]}'
            if 'ours_ens' in objs and sens in objs: pairs.append(('ours_ens', objs['ours_ens']['g'], sens, objs[sens]['g']))
        entry['differences'] = paired_differences(pairs, mode, args.n_boot, cache)
        if tag == 'recipe':
            net = chosen[tag][0][0]
            series = {}
            if 'ours_ens' in objs: series['ours [7-run ensemble]'] = objs['ours_ens']['g']
            if 'ours' in objs: series['ours [single models]'] = objs['ours']['g']
            if f'base_ens:{net}' in objs: series[f'{LABEL.get(net, net)} [7-run ensemble]'] = objs[f'base_ens:{net}']['g']
            elif f'base:{net}' in objs: series[f'{LABEL.get(net, net)} [seed ensemble]'] = objs[f'base:{net}']['g'].ensemble()
            if f'base:{net}' in objs: series[f'{LABEL.get(net, net)} [single models]'] = objs[f'base:{net}']['g']
            if 'reader' in objs: series['EDS reader [augmented]'] = objs['reader']['g']
            entry['residual_structure'] = structure(series)
        res[tag] = entry
    aug = {}
    for fam, by in families.items():
        if 'recipe' in by and 'session' in by:
            v = aug22(by['recipe']['g'], by['session']['g'], meta)
            if v: aug[by['recipe']['label']] = v
    return res, aug, residual_rows


# ---------------------------------------------------------------- output
def f3(x, sign=False):
    return '--' if x is None or not math.isfinite(x) else (f'{x:+.3f}' if sign else f'{x:.3f}')


def render(out):
    md = ['# Calibration and residuals by design level (protocol amendment 14, section 3.2)', '']
    if out['part'] != 'test' or out['selftest']:
        md += ['**Self-test (validation or synthetic predictions), not for the paper.**', '']
    md += ['Secondary analysis. Single models: every statistic per seed, then the mean over seeds. Point predictions of the paper are not changed by any recalibration.', '']
    for tag, e in out['splits'].items():
        objs = e['objects']; labels = {k: v['label'] for k, v in objs.items()}
        md += [f"## {tag} split ({e['n_droplets']} droplets, R2 / MAE {'fold-mean' if e['mode'] == 'fold' else 'pooled'})", '']
        if e['exchangeability_note']: md += [e['exchangeability_note'], '']
        md += [md_table(['model', 'role'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS] + [f'2 mM bias {s}' for s in SALTS],
                        [[v['label'], v['role'] or ''] + [f3(v['R2'][s]) for s in SALTS] + [f3(v['MAE'][s]) for s in SALTS] + [f3(v['bias_2mM'][s], True) for s in SALTS] for v in objs.values()])]
        for s in SALTS:
            levels = list(next(iter(objs.values()))['levels'][s])
            md += [f'### {s}: bias / MAE by true level (mM)', '',
                   md_table(['model'] + [f"{l} (n={next(iter(objs.values()))['levels'][s][l]['n']})" for l in levels],
                            [[v['label']] + [f"{f3(v['levels'][s][l]['bias'], True)} / {f3(v['levels'][s][l]['MAE'])}" for l in levels] for v in objs.values()]),
                   f'### {s}: slopes and quintiles of the prediction', '',
                   md_table(['model', 'slope pred on true', 'slope true on pred'] + [f'quintile {q}: pred / true' for q in range(1, 6)],
                            [[v['label'], f3(v['slopes'][s]['pred_on_true']['slope']), f3(v['slopes'][s]['true_on_pred']['slope'])] +
                             [f"{f3(a)} / {f3(b)}" for a, b in zip(v['quintiles'][s]['mean_pred'], v['quintiles'][s]['mean_true'])] for v in objs.values()])]
        md += ['### Split-conformal coverage (width in mM), calibrated on the other folds', '']
        rows = []
        for v in objs.values():
            for unit, per in v['coverage'].items():
                for pct, c in per.items():
                    rows.append([v['label'], unit, pct] + [f"{f3(c[s]['coverage'])} ({f3(c[s]['width_mM'])})" for s in SALTS])
            for pct, c in v.get('coverage_calibrated_on_fold_validation', {}).get('droplet', {}).items():
                rows.append([v['label'], 'droplet, calibrated on fold validation', pct] + [f"{f3(c[s]['coverage'])} ({f3(c[s]['width_mM'])})" for s in SALTS])
        md += [md_table(['model', 'unit', 'nominal %'] + SALTS, rows), '### Coverage at 90 % by true level (droplets, other-fold calibration)', '']
        for s in SALTS:
            levels = list(next(iter(objs.values()))['levels'][s])
            md += [f'{s}', '', md_table(['model'] + levels, [[v['label']] + [f3(v['coverage']['droplet']['90'][s]['by_true_level'][l]['coverage']) for l in levels] for v in objs.values()])]
        rows = [[v['label'], m] + [f"{f3(v['recalibration'][m][s]['R2'])} / {f3(v['recalibration'][m][s]['MAE'])} / {f3(v['recalibration'][m][s]['bias_2mM'], True)}" for s in SALTS]
                for v in objs.values() if 'recalibration' in v for m in RECAL]
        if rows: md += ['### Recalibration fitted on the validation predictions of each fold: R2 / MAE / 2 mM bias', '', md_table(['model', 'method'] + SALTS, rows)]
        if e['differences']:
            md += ['### Differences (a - b), MgSO4, recipe bootstrap', '',
                   md_table(['a', 'b', 'R2 a', 'R2 b', 'difference [95% CI]', '2 mM bias a', '2 mM bias b', 'difference [95% CI]'],
                            [[labels[d['a']], labels[d['b']]] + sum([[f3(d[k]['a'], k.startswith('bias')), f3(d[k]['b'], k.startswith('bias')),
                                                                      f"{f3(d[k]['delta'], True)} [{f3(d[k]['ci95'][0], True)}, {f3(d[k]['ci95'][1], True)}]"]
                                                                     for k in ('R2_MgSO4', 'bias_2mM_MgSO4')], []) for d in e['differences']])]
        st = e.get('residual_structure')
        if st:
            md += ['### MgSO4 residual structure', '', md_table(['a', 'b', 'r', 'r after removing level means'], [[c['a'], c['b'], f3(c['r_raw']), f3(c['r_level_removed'])] for c in st['correlation']]),
                   md_table(['model', 'share of squared error common to the replicates of a recipe', 'value expected for independent replicate errors and zero mean'],
                            [[n, f3(v['shared_share']), f3(v['share_if_replicate_errors_were_independent'])] for n, v in st['shared_within_recipe'].items()])]
        for group in ('CaCl2 level (mM)', 'detector mode', 'imaging day'):
            keys = list(next(iter(objs.values()))['grouped_bias'][group])
            for salt in ('MgSO4', 'CaCl2'):
                md += [f'### Signed bias of {salt} by {group}', '',
                       md_table(['model'] + [f"{k} (n={next(iter(objs.values()))['grouped_bias'][group][k]['n']})" for k in keys],
                                [[v['label']] + [f3(v['grouped_bias'][group][k][f'bias_{salt}'], True) for k in keys] for v in objs.values()])]
    if out['aug22']:
        md += [f'## MgSO4 residual on {AUG_DAY}, levels {AUG_LEVELS[0]} and {AUG_LEVELS[1]} mM', '',
               md_table(['model', 'day held out', 'other held-out days, same levels', 'same droplets, recipe split'],
                        [[k, f3(v['held_out'], True), f3(v['other_held_out_days'], True), f3(v['recipe_split_same_droplets'], True)] for k, v in out['aug22'].items()])]
    if out['skipped']:
        md += ['## Not available', ''] + [f'- {s}' for s in out['skipped']]
    return '\n'.join(md) + '\n'


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(text); os.replace(tmp, path)


def atomic_csv(path, header, rows):
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(header); w.writerows(rows)
    atomic_text(path, buf.getvalue())


def write_outputs(out, residual_rows, outdir, rowsdir):
    write_json(outdir / 'levels.json', out)
    atomic_text(outdir / 'levels.md', render(out))
    lv, cov, rec, grp = [], [], [], []
    stats = ['n', 'mean_pred', 'bias', 'MAE', 'RMSE', 'sd_pred'] + [f'resid_q{k}' for k in PERCENTILES]
    for tag, e in out['splits'].items():
        for key, v in e['objects'].items():
            lv += [[tag, key, v['label'], s, l] + [node[k] for k in stats] for s, d in v['levels'].items() for l, node in d.items()]
            for calib, block in (('other folds', v['coverage']), ('fold validation', v.get('coverage_calibrated_on_fold_validation', {}))):
                for unit, per in block.items():
                    for pct, c in per.items():
                        for s in SALTS:
                            cov.append([tag, key, calib, unit, pct, s, 'all', '', c[s]['coverage'], c[s]['width_mM']])
                            cov += [[tag, key, calib, unit, pct, s, l, x['n'], x['coverage'], c[s]['width_mM']] for l, x in c[s]['by_true_level'].items()]
            for m in RECAL if 'recalibration' in v else []:
                rec += [[tag, key, m, s, v['recalibration'][m][s]['R2'], v['recalibration'][m][s]['MAE'], v['recalibration'][m][s]['bias_2mM']] for s in SALTS]
            grp += [[tag, key, g, k, x['n'], x['bias_MgSO4'], x['bias_CaCl2']] for g, d in v['grouped_bias'].items() for k, x in d.items()]
    atomic_csv(outdir / 'levels_by_level.csv', ['split', 'key', 'model', 'salt', 'level_mM'] + stats, lv)
    atomic_csv(outdir / 'levels_coverage.csv', ['split', 'key', 'calibration', 'unit', 'nominal_pct', 'salt', 'true_level_mM', 'n', 'coverage', 'mean_width_mM'], cov)
    atomic_csv(outdir / 'levels_recalibration.csv', ['split', 'key', 'method', 'salt', 'R2', 'MAE', 'bias_2mM'], rec)
    atomic_csv(outdir / 'levels_grouped_bias.csv', ['split', 'key', 'grouping', 'group', 'n', 'bias_MgSO4', 'bias_CaCl2'], grp)
    atomic_csv(rowsdir / 'residuals.csv', ['split', 'key', 'sample_id', 'salt', 'true_mM', 'pred_mM_seed_mean', 'residual_mM'], residual_rows)


def guard_selftest(args):
    root = SELFTEST.resolve()
    inside = lambda p: abs_path(p).resolve().is_relative_to(root)
    for p in (args.out, args.rows):
        if not inside(p): fail(f'--selftest writes only below {root}, not to {p}')
    if args.part == 'test':                                      # only synthetic result trees
        bad = [p for p in (args.results, args.old_results, args.tta_results, args.c_results, args.primary) if p is None or not inside(p)]
        if bad: fail(f'--selftest on the test part needs synthetic inputs below {root} for --results, --old_results, --tta_results, --c_results and --primary')
    real = [str((ROOT / 'results').resolve()) + os.sep, str((ROOT / '../../results').resolve()) + os.sep]
    pattern = re.compile(r'^(pred_test.*|primary.*\.json|secondary.*\.(json|csv|md)|day.*\.(json|md|csv))$')

    def hook(event, a):                                          # no formal test file can be opened by this process
        if event == 'open' and a and isinstance(a[0], (str, bytes, os.PathLike)):
            raw = os.fsdecode(a[0]); path = os.path.realpath(raw)
            if any(path.startswith(r) for r in real) and pattern.match(os.path.basename(raw)):
                raise PermissionError(f'self-test: reading {raw} is not allowed')
    sys.addaudithook(hook)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', default='test', choices=['test', 'val'], help='val: self-test on validation predictions')
    ap.add_argument('--config', help='json merged over the configuration of eval_config.py')
    ap.add_argument('--results', default='results/cv5'); ap.add_argument('--old_results', default='../../results/cv5')
    ap.add_argument('--tta_results', default='results/cv5_tta', help='tta_reference.py outputs')
    ap.add_argument('--c_results', help=f'directory of the C0 / C2 test predictions of infer_res448.py (default {C_RESULTS})')
    ap.add_argument('--primary', default='results/rev_eval/primary.json')
    ap.add_argument('--strongest', help='override: recipe=<net>,session=<net>'); ap.add_argument('--val_strongest', help='override, same form')
    ap.add_argument('--out', default='results/rev_eval_extra'); ap.add_argument('--rows', default='results/rev_extra/levels')
    ap.add_argument('--meta'); ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--allow_missing', action='store_true', help='report objects without complete runs as not available instead of stopping')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args(argv)
    if args.part == 'val' and not args.selftest:
        fail('--part val is a self-test: pass --selftest')
    if args.selftest:
        guard_selftest(args)
    else:
        if args.strongest or args.val_strongest: fail('--strongest overrides are for --selftest only')
        require_lock(ROOT / 'results/rev_eval', None, None, False)
    cfg = load_config(args.config)
    meta = Meta(args.meta or cfg['meta'])
    splits = {t: Split(t, cfg['splits'][t], meta) for t in ('recipe', 'session')}
    objects, chosen, families, problems = build_objects(args, cfg, meta, splits)
    if problems and args.part == 'test' and not args.allow_missing:
        fail('inputs missing:\n  ' + '\n  '.join(problems))
    res, aug, residual_rows = analyse(args, objects, chosen, families, meta)
    out = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), part=args.part, selftest=args.selftest,
               n_boot=args.n_boot, results=str(abs_path(args.results)), baselines_chosen={t: [dict(net=n, role=r) for n, r in c] for t, c in chosen.items()},
               primary_sha256=None if args.strongest or args.part == 'val' else sha256(abs_path(args.primary)),
               conformal_rule='order statistic ceil((n + 1) level) of the absolute residuals, capped at n; coverage and width averaged over folds',
               splits=res, aug22=aug, skipped=problems)
    outdir, rowsdir = abs_path(args.out), abs_path(args.rows)
    write_outputs(out, residual_rows, outdir, rowsdir)
    for tag, e in res.items():
        print(f"== {tag} ({e['n_droplets']} droplets)")
        for v in e['objects'].values():
            print(f"  {v['label']:45s} runs={v['n_runs']} R2 " + ' '.join(f"{v['R2'][s]:.3f}" for s in SALTS) + ' 90% coverage ' +
                  ' '.join(f"{v['coverage']['droplet']['90'][s]['coverage']:.3f}" for s in SALTS))
    for s in problems: print('SKIPPED', s)
    print(f'wrote {outdir}/levels.json, .md, levels_*.csv and {rowsdir}/residuals.csv')
    return out


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
