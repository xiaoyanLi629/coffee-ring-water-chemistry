#!/usr/bin/env python
"""Acquisition-batch analyses on the formal test predictions (protocol D8; secondary, CPU only, no training).

usage: python scripts/rev/eval_day.py [--config x.json] [--n_boot 1000] [--ref_only]

For every configured model group (values are means over its seed runs) and both protocols:
  T1  imaging day x recipe table (x detector): n, true NaHCO3, mean prediction, bias, MAE (NaHCO3, CaCl2, MgSO4)
  T2  days with two recipe tables (recipe split): AUC of predicted NaHCO3 separating the higher from the lower level, with the
      recipe bootstrap interval (recipes drawn within each table of that day) and the paired difference ours - model
  T3  BEC vs SEI: per detector mode R^2 / MAE per salt; for tables imaged in both modes the mean NaHCO3 prediction per mode
      (all droplets, and restricted to the MgSO4 levels present in both modes) and SEI - BEC with its interval
  T4  within-day R^2 per salt (day means removed from the denominator)
  R   reference predictors without any image: the mean concentration of the fold's training droplets that share the imaging
      day, or the detector mode (fallback: mean of all training droplets), fitted on train (as the models) and on train+val
--ref_only computes R alone (no model predictions needed). Writes <out>/day.json, day.md, day_table.csv, day_auc.csv.
"""
import argparse
import datetime
import sys

import numpy as np

from eval_common import (N_BOOT, PRIMARY_MODE, ROOT, SALTS, EvalError, Meta, Split, check_same_droplets, ci_of, evaluate, fmt, fmt_ci, mae_runs, md_table,
                         protocol_info, r2_runs, recipe_of, require_lock, write_csv, write_json)
from eval_config import add_args, from_args
from eval_secondary import collect

REF = 'Ours (single model)'
RULES = {'imaging day': 'sem_date', 'detector mode': 'sem_signal', 'all training droplets': None}


def auc(p, hi):
    """p (S,N) scores, hi (N,) bool: share of (higher level, lower level) pairs ranked correctly (ties 1/2) -> (S,)."""
    a, c = p[:, hi][:, :, None], p[:, ~hi][:, None, :]
    return ((a > c) + 0.5 * (a == c)).mean((1, 2))


def strata_resamples(ids, strata, n_boot, seed=0):
    """recipes drawn with replacement inside each stratum -> (list of index arrays, recipes per stratum)."""
    rng = np.random.default_rng(seed); rec = recipe_of(ids)
    S = [(np.unique(rec[strata == s]), {r: np.flatnonzero((rec == r) & (strata == s)) for r in np.unique(rec[strata == s])}) for s in np.unique(strata)]
    return [np.concatenate([where[r] for ur, where in S for r in rng.choice(ur, len(ur))]) for _ in range(n_boot)], [len(u) for u, _ in S]


def day_table(G, meta):
    rows = []
    for lab, (_, g) in G.items():
        ids, P, Y = g.pooled()
        key = list(zip(meta.col(ids, 'sem_date'), meta.col(ids, 'table').astype(int), meta.col(ids, 'sem_signal')))
        for cell in sorted(set(key)):
            k = np.array([c == cell for c in key]); e = P[:, k, :3] - Y[None, k, :3]
            if len(np.unique(Y[k, 0])) != 1: raise EvalError(f'cell {cell} mixes NaHCO3 levels')
            rows.append(dict(model=lab, date=str(cell[0]), table=int(cell[1]), detector=str(cell[2]), n=int(k.sum()), n_recipes=int(len(np.unique(recipe_of(ids[k])))),
                             true_NaHCO3=float(Y[k, 0][0]), pred_NaHCO3=float(P[:, k, 0].mean()), pred_sd=float(P[:, k, 0].std(1).mean()),
                             bias_NaHCO3=float(e[..., 0].mean()), MAE_NaHCO3=float(np.abs(e[..., 0]).mean()), MAE_CaCl2=float(np.abs(e[..., 1]).mean()), MAE_MgSO4=float(np.abs(e[..., 2]).mean())))
    return rows


def two_table_auc(G, meta, n_boot):
    any_g = next(iter(G.values()))[1]
    ids = any_g.pooled()[0]; day = meta.col(ids, 'sem_date'); table = meta.col(ids, 'table').astype(int)
    out = {}
    for d in sorted(set(day)):
        k = np.flatnonzero(day == d); tabs = np.unique(table[k])
        if len(tabs) != 2: continue
        y = any_g.pooled()[2][k, 0]; lv = np.unique(y); hi = y == lv[-1]
        res, nrec = strata_resamples(ids[k], table[k], n_boot)
        entry = dict(levels_mM=[float(lv[0]), float(lv[-1])], n_low=int((~hi).sum()), n_high=int(hi.sum()), tables=[int(t) for t in tabs], recipes_per_table=nrec, models={})
        boots = {}
        for lab, (_, g) in G.items():
            p = g.pooled()[1][:, k, 0]
            v = auc(p, hi); boots[lab] = np.array([auc(p[:, i], hi[i]).mean() for i in res])
            entry['models'][lab] = dict(auc=float(v.mean()), auc_seeds=v.tolist(), ci95=ci_of(boots[lab])[0])
        if REF in G:
            for lab, m in entry['models'].items():
                if lab != REF: m['ours_minus_this'] = dict(delta=entry['models'][REF]['auc'] - m['auc'], ci95=ci_of(boots[REF] - boots[lab])[0])
        out[str(d)] = entry
    return out


def detector(G, meta, n_boot):
    out = dict(by_mode={}, both_mode_tables={})
    for lab, (_, g) in G.items():
        ids, P, Y = g.pooled()
        mode = meta.col(ids, 'sem_signal'); table = meta.col(ids, 'table').astype(int); mg = meta.salts(ids)[:, 2]
        out['by_mode'][lab] = {}
        for m in sorted(set(mode)):
            k = mode == m
            r, a = r2_runs(P[:, k, :3], Y[k, :3]), mae_runs(P[:, k, :3], Y[k, :3])
            out['by_mode'][lab][str(m)] = dict(n=int(k.sum()), R2={s: float(r[:, j].mean()) for j, s in enumerate(SALTS)}, MAE={s: float(a[:, j].mean()) for j, s in enumerate(SALTS)})
        for t in np.unique(table):
            if len(set(mode[table == t])) < 2: continue
            common = set(mg[(table == t) & (mode == 'BEC')]) & set(mg[(table == t) & (mode == 'SEI')])
            for variant, sel in (('all droplets', table == t), ('common MgSO4 levels', (table == t) & np.isin(mg, list(common)))):
                k = np.flatnonzero(sel); m = mode[k]
                cell = {}
                for md_ in ('BEC', 'SEI'):
                    j = k[m == md_]; p = P[:, j, 0]
                    cell[md_] = dict(n=int(len(j)), n_recipes=int(len(np.unique(recipe_of(ids[j])))), true_NaHCO3=float(Y[j, 0].mean()), pred_NaHCO3=float(p.mean()),
                                     bias=float((p - Y[None, j, 0]).mean()), MAE=float(np.abs(p - Y[None, j, 0]).mean()))
                res, _ = strata_resamples(ids[k], m, n_boot)
                pk = P[:, k, 0]
                d = np.array([pk[:, i][:, m[i] == 'SEI'].mean() - pk[:, i][:, m[i] == 'BEC'].mean() for i in res])
                cell['SEI_minus_BEC_pred'] = dict(delta=cell['SEI']['pred_NaHCO3'] - cell['BEC']['pred_NaHCO3'], ci95=ci_of(d)[0])
                if variant == 'common MgSO4 levels': cell['MgSO4_levels'] = sorted(float(x) for x in common)
                out['both_mode_tables'].setdefault(lab, {}).setdefault(f'T{int(t)}', {})[variant] = cell
    return out


def within_day(G, meta):
    out = {}
    for lab, (_, g) in G.items():
        ids, P, Y = g.pooled(); day = meta.col(ids, 'sem_date')
        num = ((P[:, :, :3] - Y[None, :, :3]) ** 2).sum(1)
        den = sum(((Y[day == d, :3] - Y[day == d, :3].mean(0)) ** 2).sum(0) for d in np.unique(day))
        out[lab] = {s: float((1 - num[:, j] / den[j]).mean()) if den[j] > 1e-9 else float('nan') for j, s in enumerate(SALTS)}
    return out


def reference_predictors(split, meta):
    """image-free predictors of the three salts from the training droplets of each fold."""
    out = {}
    for fit_name, parts in (('train', ('train',)), ('train+val', ('train', 'val'))):
        for rule, column in RULES.items():
            P, Y, fallback = [], [], 0
            for f in split.folds:
                fit = [i for p in parts for i in f[p]]; test = f['test']
                s = meta.salts(fit); glob = s.mean(0)
                if column is None:
                    pred = np.tile(glob, (len(test), 1))
                else:
                    key = meta.col(fit, column); table = {v: s[key == v].mean(0) for v in np.unique(key)}
                    tk = meta.col(test, column); fallback += int(sum(v not in table for v in tk))
                    pred = np.array([table.get(v, glob) for v in tk])
                P.append(pred[None]); Y.append(meta.salts(test))
            Pc, Yc = np.concatenate(P, 1), np.concatenate(Y)
            with np.errstate(invalid='ignore'):
                fold_r = np.mean([r2_runs(p, y) for p, y in zip(P, Y)], 0)[0]; fold_a = np.mean([mae_runs(p, y) for p, y in zip(P, Y)], 0)[0]
            pr, pa = r2_runs(Pc, Yc)[0], mae_runs(Pc, Yc)[0]
            out[f'{rule} ({fit_name})'] = dict(n_test=int(len(Yc)), n_fallback=fallback if column else None,
                                               fold=dict(R2=dict(zip(SALTS, fold_r)), MAE=dict(zip(SALTS, fold_a)), R2_mean3=float(fold_r.mean())),
                                               pooled=dict(R2=dict(zip(SALTS, pr)), MAE=dict(zip(SALTS, pa)), R2_mean3=float(pr.mean())))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); add_args(ap)
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--ref_only', action='store_true', help='only the image-free reference predictors')
    ap.add_argument('--selection', help='selection.json of eval_select.py (default <out>/selection.json)')
    ap.add_argument('--allow_provisional', action='store_true', help='run without a locked selection; the results are marked provisional')
    args = ap.parse_args(argv)
    cfg, results, out = from_args(args, ROOT)
    provisional = [] if args.ref_only else require_lock(out, args.selection, args.preset, args.allow_provisional)
    meta = Meta(cfg['meta'])
    splits = {t: Split(t, cfg['splits'][t], meta) for t in ('recipe', 'session')}
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), results=str(results), n_boot=args.n_boot, provisional=provisional, splits={})
    md = ['# Acquisition-batch analyses', ''] + ([f"**Provisional, not for the paper: {'; '.join(provisional)}**", ''] if provisional else [])
    skipped, table_rows, auc_rows = [], [], []
    for tag, split in splits.items():
        mode = PRIMARY_MODE[tag]
        entry = dict(reference_predictors=reference_predictors(split, meta)); res['splits'][tag] = entry
        G = {} if args.ref_only else collect(cfg, results, tag, split, meta, skipped)
        ref_rows = [[n] + [fmt(v[mode]['R2'][s]) for s in SALTS] + [fmt(v[mode]['MAE'][s]) for s in SALTS] + [v['n_fallback'] if v['n_fallback'] is not None else '--'] for n, v in entry['reference_predictors'].items()]
        if REF in G:
            g = G[REF][1]
            r = np.mean([r2_runs(p[..., :3], y[:, :3]) for p, y in zip(g.P, g.Y)], 0) if mode == 'fold' else r2_runs(g.pooled()[1][..., :3], g.pooled()[2][:, :3])
            a = np.mean([mae_runs(p[..., :3], y[:, :3]) for p, y in zip(g.P, g.Y)], 0) if mode == 'fold' else mae_runs(g.pooled()[1][..., :3], g.pooled()[2][:, :3])
            ref_rows.append([REF] + [fmt(x) for x in r.mean(0)] + [fmt(x) for x in a.mean(0)] + ['--'])
        md += [f'## {tag} split', '', f'### Reference predictors without images ({"fold-mean" if mode == "fold" else "pooled"})', '',
               md_table(['predictor'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s} (mM)' for s in SALTS] + ['test droplets without a matching training group'], ref_rows)]
        if not G: continue
        check_same_droplets([g for _, g in G.values()])
        rows = day_table(G, meta); entry['day_table'] = rows
        table_rows += [[tag] + list(r.values()) for r in rows]
        entry['auc_two_table_days'] = two_table_auc(G, meta, args.n_boot)
        entry['detector'] = detector(G, meta, args.n_boot)
        entry['within_day_R2'] = within_day(G, meta)
        baselines = [l for l, (k, g) in G.items() if k == 'baseline']
        best = max(baselines, key=lambda l: evaluate(G[l][1], mode)['mean']['R2_mean3']) if baselines else None
        show = [l for l, (k, _) in G.items() if k in ('ours', 'ensemble') or l == best]
        md += ['### NaHCO3 by imaging day and recipe table', '',
               md_table(['model', 'date', 'table', 'detector', 'n', 'true (mM)', 'mean predicted', 'bias', 'MAE', 'MAE CaCl2', 'MAE MgSO4'],
                        [[r['model'], r['date'], r['table'], r['detector'], r['n'], fmt(r['true_NaHCO3'], 2), fmt(r['pred_NaHCO3']), fmt(r['bias_NaHCO3'], 3, True),
                          fmt(r['MAE_NaHCO3']), fmt(r['MAE_CaCl2']), fmt(r['MAE_MgSO4'])] for r in rows if r['model'] in show])]
        if entry['auc_two_table_days']:
            head = ['model'] + [f"{d} ({v['levels_mM'][0]} vs {v['levels_mM'][1]} mM, n={v['n_low']}/{v['n_high']}, recipes {v['recipes_per_table']})" for d, v in entry['auc_two_table_days'].items()]
            md += ['### AUC of predicted NaHCO3 on the days with two tables [95% CI]', '',
                   md_table(head, [[l] + [f"{fmt(v['models'][l]['auc'])} [{fmt(v['models'][l]['ci95'][0])}, {fmt(v['models'][l]['ci95'][1])}]" for v in entry['auc_two_table_days'].values()] for l in G])]
            for d, v in entry['auc_two_table_days'].items():
                for l, m in v['models'].items():
                    df = m.get('ours_minus_this') or {}
                    auc_rows.append([tag, d, v['levels_mM'][0], v['levels_mM'][1], v['n_low'], v['n_high'], l, m['auc'], *m['ci95'], df.get('delta'), *(df.get('ci95') or [None, None])])
        else:
            md += ['### AUC on days with two tables', '', 'The test sets of this split contain no day with two recipe tables.', '']
        md += ['### Detector mode', '', md_table(['model', 'mode', 'n'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS],
               [[l, m, v['n']] + [fmt(v['R2'][s]) for s in SALTS] + [fmt(v['MAE'][s]) for s in SALTS] for l, d in entry['detector']['by_mode'].items() for m, v in d.items()])]
        both = [[l, t, var, c['BEC']['n'], c['SEI']['n'], fmt(c['BEC']['true_NaHCO3'], 2), fmt(c['BEC']['pred_NaHCO3']), fmt(c['SEI']['pred_NaHCO3']), fmt_ci(c['SEI_minus_BEC_pred'])]
                for l, d in entry['detector']['both_mode_tables'].items() for t, vs in d.items() for var, c in vs.items()]
        if both: md += ['### Tables imaged in both detector modes (NaHCO3)', '', md_table(['model', 'table', 'droplets', 'n BEC', 'n SEI', 'true', 'predicted BEC', 'predicted SEI', 'SEI - BEC [95% CI]'], both)]
        md += ['### Within-day R2', '', md_table(['model'] + SALTS, [[l] + [fmt(v[s]) for s in SALTS] for l, v in entry['within_day_R2'].items()])]
    res['skipped'] = skipped
    if skipped: md += ['## Not available', ''] + [f'- {s}' for s in skipped]
    stem = 'day_reference' if args.ref_only else 'day'
    write_json(out / f'{stem}.json', res); (out / f'{stem}.md').write_text('\n'.join(md) + '\n')
    if table_rows:
        write_csv(out / 'day_table.csv', ['split', 'model', 'date', 'table', 'detector', 'n', 'n_recipes', 'true_NaHCO3', 'pred_NaHCO3', 'pred_sd', 'bias_NaHCO3', 'MAE_NaHCO3', 'MAE_CaCl2', 'MAE_MgSO4'], table_rows)
    if auc_rows:
        write_csv(out / 'day_auc.csv', ['split', 'date', 'level_low', 'level_high', 'n_low', 'n_high', 'model', 'auc', 'ci_lo', 'ci_hi', 'ours_minus', 'diff_lo', 'diff_hi'], auc_rows)
    for tag, e in res['splits'].items():
        print(f'== {tag}')
        for n, v in e['reference_predictors'].items():
            m = v[PRIMARY_MODE[tag]]
            print(f"  ref {n:36s} R2 " + ' '.join(f"{m['R2'][s]:.4f}" for s in SALTS) + ' MAE ' + ' '.join(f"{m['MAE'][s]:.4f}" for s in SALTS) + f" fallback {v['n_fallback']}")
        for d, v in e.get('auc_two_table_days', {}).items():
            print(f'  AUC {d}: ' + ', '.join(f"{l} {m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]" for l, m in list(v['models'].items())[:3]))
    for s in skipped: print('SKIPPED', s)
    print(f'wrote {out}/{stem}.json and .md')
    return res


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
