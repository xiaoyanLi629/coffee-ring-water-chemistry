#!/usr/bin/env python
"""Secondary analyses (protocol section 4: all reported, none changes the claim): every model group on both protocols.

usage: python scripts/rev/eval_secondary.py [--config x.json] [--n_boot 1000]

Per group and split: R^2 and MAE per salt, means over the 3 salts, CaCl2 + MgSO4 mean (NaHCO3 reported apart from them),
the 7-element mean R^2 (continuity with the first submission), the seed ensemble, and (ours single model - group) with the
paired recipe bootstrap interval. Recipe split: fold-mean (primary) and pooled; session split: pooled. Additionally the
recipe-split predictions restricted to the droplets of the session test sets (same droplets under both protocols).
Writes <out>/secondary.json, secondary_<split>.csv and secondary.md.
"""
import argparse
import datetime
import sys

from eval_common import (METRICS, N_BOOT, PRIMARY_MODE, ROOT, SALTS, EvalError, Meta, Split, boot_values, check_same_droplets, difference, discover,
                         evaluate, fmt, fmt_ci, load_group, md_table, protocol_info, recipe_resamples, require_lock, run_entry, write_csv, write_json)
from eval_config import LABEL, add_args, from_args

REPORT = ['R2_mean3'] + [f'R2_{s}' for s in SALTS] + ['R2_CaMg', 'MAE_mean3'] + [f'MAE_{s}' for s in SALTS] + ['R2_el7']


def collect(cfg, results, tag, split, meta, skipped, part='test'):
    """-> ordered {label: (kind, group)} of everything configured that has complete runs for this split."""
    f = cfg['formal']
    entries = [('Ours (single model)', 'ours', f['ours'][tag])]
    entries += [(lab, 'ensemble', v[tag]) for lab, v in f.get('ensembles', {}).items() if tag in v]
    entries += [(lab, 'control', v[tag]) for lab, v in f.get('controls', {}).items() if tag in v]
    entries += [(LABEL.get(n, n), 'baseline', v[tag]) for n, v in f['baselines'].items()]
    out = {}
    for lab, kind, spec in entries:
        where, spec, fname, marker = run_entry(spec, results, part)
        complete, incomplete = discover(where, spec, fname, marker=marker)
        if incomplete: skipped.append(f'{tag} {lab}: incomplete runs {incomplete}')
        if not complete: skipped.append(f'{tag} {lab}: no complete run for {spec}'); continue
        if kind == 'ensemble' and isinstance(spec, list) and len(complete) != len(spec): skipped.append(f'{tag} {lab}: only {len(complete)} of {len(spec)} members, ensemble skipped'); continue
        g = load_group(lab, where, [n for _, n in complete], split, part, meta, fname=fname)
        out[lab] = (kind, g.ensemble(lab) if kind == 'ensemble' else g)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); add_args(ap)
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--selection', help='selection.json of eval_select.py (default <out>/selection.json)')
    ap.add_argument('--allow_provisional', action='store_true', help='run without a locked selection; the results are marked provisional')
    args = ap.parse_args(argv)
    cfg, results, out = from_args(args, ROOT)
    provisional = require_lock(out, args.selection, args.preset, args.allow_provisional)
    meta = Meta(cfg['meta'])
    splits = {t: Split(t, cfg['splits'][t], meta) for t in ('recipe', 'session')}
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), results=str(results),
               n_boot=args.n_boot, difference='ours single model minus the row (R2: positive = ours better; MAE: negative = ours better)', provisional=provisional, splits={})
    md = ['# Secondary analyses', ''] + ([f"**Provisional, not for the paper: {'; '.join(provisional)}**", ''] if provisional else []) + ['Differences are ours (single model) minus the row; 95% intervals from the paired recipe bootstrap.', '']
    skipped, groups = [], {}
    for tag, split in splits.items():
        mode = PRIMARY_MODE[tag]
        G = collect(cfg, results, tag, split, meta, skipped); groups[tag] = G
        if not G: continue
        check_same_droplets([g for _, g in G.values()])
        R = recipe_resamples(next(iter(G.values()))[1].ids, args.n_boot)
        E = {lab: evaluate(g, mode) for lab, (_, g) in G.items()}
        B = {lab: boot_values(g, mode, R) for lab, (_, g) in G.items()}
        ref = 'Ours (single model)'
        entry = {}
        for lab, (kind, g) in G.items():
            e = dict(kind=kind, mode=mode, **E[lab])
            if kind == 'ensemble': e['n_seeds'] = f'{len(g.runs)}-run ensemble'
            if kind != 'ensemble' and g.n_seeds > 1: e['seed_ensemble'] = evaluate(g.ensemble(), mode)['mean']
            if tag == 'recipe': e['pooled'] = evaluate(g, 'pooled')['mean']
            if ref in G and lab != ref: e['ours_minus_this'] = {m: difference(E[ref], B[ref], E[lab], B[lab], m) for m in METRICS}
            entry[lab] = e
        res['splits'][tag] = entry
        head = ['model', 'kind', 'seeds'] + [f'{m}' for m in REPORT] + ['R2_mean3 seed-ensemble'] + (['pooled R2_mean3'] + [f'pooled R2 {s}' for s in SALTS] if tag == 'recipe' else []) + \
               [f'diff {m}' for m in REPORT]
        rows = []
        for lab, e in entry.items():
            row = [lab, e['kind'], e['n_seeds']] + [fmt(e['mean'][m], 4) for m in REPORT] + [fmt(e.get('seed_ensemble', {}).get('R2_mean3'), 4)]
            if tag == 'recipe': row += [fmt(e['pooled']['R2_mean3'], 4)] + [fmt(e['pooled'][f'R2_{s}'], 4) for s in SALTS]
            rows.append(row + [fmt_ci(e.get('ours_minus_this', {}).get(m), 4) for m in REPORT])
        write_csv(out / f'secondary_{tag}.csv', head, rows)
        md += [f'## {tag} split ({"fold-mean" if mode == "fold" else "pooled"})', '',
               md_table(['model', 'seeds'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS] + ['R2 3 salts', 'R2 7 el.', 'diff R2 3 salts [95% CI]', 'diff R2 CaCl2+MgSO4 [95% CI]'],
                        [[lab, e['n_seeds']] + [fmt(e['mean'][f'R2_{s}']) for s in SALTS] + [fmt(e['mean'][f'MAE_{s}']) for s in SALTS] +
                         [fmt(e['mean']['R2_mean3']), fmt(e['mean']['R2_el7'])] + [fmt_ci(e.get('ours_minus_this', {}).get(m)) for m in ('R2_mean3', 'R2_CaMg')] for lab, e in entry.items()])]
        md += [f'### Per-salt differences ({tag})', '', md_table(['model'] + [f'diff {m} [95% CI]' for m in [f'R2_{s}' for s in SALTS] + [f'MAE_{s}' for s in SALTS]],
               [[lab] + [fmt_ci(e['ours_minus_this'][m]) for m in [f'R2_{s}' for s in SALTS] + [f'MAE_{s}' for s in SALTS]] for lab, e in entry.items() if 'ours_minus_this' in e])]
    # the same droplets under both protocols
    if groups.get('recipe') and groups.get('session'):
        ses_ids = [i for f in splits['session'].folds for i in f['test']]
        same, rows = {}, []
        for lab in groups['recipe']:
            if lab not in groups['session']: continue
            a = evaluate(groups['recipe'][lab][1].subset(ses_ids), 'pooled')['mean']; b = evaluate(groups['session'][lab][1], 'pooled')['mean']
            same[lab] = dict(recipe_cv=a, day_held_out=b)
            rows.append([lab] + [f"{fmt(a[f'R2_{s}'])} / {fmt(b[f'R2_{s}'])}" for s in SALTS] + [f"{fmt(a[f'MAE_{s}'])} / {fmt(b[f'MAE_{s}'])}" for s in SALTS])
        res['same_droplets'] = dict(n=len(set(ses_ids)), groups=same)
        md += [f'## Same {len(set(ses_ids))} droplets: recipe-grouped CV / imaging days held out (pooled)', '',
               md_table(['model'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS], rows)]
    res['skipped'] = skipped
    if skipped: md += ['## Not available', ''] + [f'- {s}' for s in skipped]
    write_json(out / 'secondary.json', res); (out / 'secondary.md').write_text('\n'.join(md) + '\n')
    for tag, entry in res['splits'].items():
        print(f'== {tag} ({PRIMARY_MODE[tag]})')
        for lab, e in entry.items():
            print(f"  {lab:40s} n={e['n_seeds']} R2 salts " + ' '.join(f"{e['mean'][f'R2_{s}']:.4f}" for s in SALTS) + ' MAE ' + ' '.join(f"{e['mean'][f'MAE_{s}']:.4f}" for s in SALTS) +
                  f" mean3 {e['mean']['R2_mean3']:.4f} el7 {e['mean']['R2_el7']:.4f}")
    for s in skipped: print('SKIPPED', s)
    print(f'wrote {out}/secondary.json, .md and .csv')
    return res


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
