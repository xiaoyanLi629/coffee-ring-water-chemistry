#!/usr/bin/env python
"""Independent check of cells of the generated tables (and of extra macros) against the CSV / JSON / Markdown result files.

Own TeX-cell parser and own access paths: the CSV files written by the evaluation scripts are used wherever they exist, so
that a wrong key in make_ms_tables.py would show up. A cell passes if every number printed in it agrees with the source
within half a unit of its last digit.

usage (cwd = revision/work):
  python scripts/rev_ms/check_ms_tables.py --tables ../manuscript_rev/tables --macros ../manuscript_rev/numbers/out/numbers_rev.json
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--root', default=str(Path(__file__).resolve().parents[2]))
ap.add_argument('--tables', default='../manuscript_rev/tables')
ap.add_argument('--macros', default='../manuscript_rev/numbers/out/numbers_rev.json')
ap.add_argument('--report', help='write the list of checked cells to this file')
A = ap.parse_args()
ROOT = Path(A.root)
TAB = (ROOT / A.tables).resolve()
X, E = ROOT / 'results/rev_eval_extra', ROOT / 'results/rev_eval'
CSV = lambda p: list(csv.DictReader(open(p)))
J = lambda p: json.loads(Path(p).read_text())


# ---------------------------------------------------------------- parser
def clean(c):
    c = c.strip()
    if c.endswith('\\\\'): c = c[:-2]
    c = re.sub(r'^\\multicolumn\{\d+\}\{[^{}]*\}\{(.*)\}$', r'\1', c.strip())
    c = c.replace('$-$', '-').replace('{,}', '')
    c = re.sub(r'\$\^\{?\\?[A-Za-z*,\s]*\}?\$', '', c)                         # footnote marks $^{a}$, $^{*}$, $^\dagger$
    c = re.sub(r'\$\^\{\\[A-Za-z]+\}\$', '', c)
    c = re.sub(r'\\textbf\{(.*)\}', r'\1', c)
    c = c.replace('\\scriptsize', '').replace('\\strut', '').replace('\\parbox[t]{\\hsize}{\\raggedright ', '')
    return c.strip()


def table(name):
    """[(group, [cells])] of the body rows of a tabular file."""
    lines = (TAB / name).read_text().split('\n')
    rows, group, body = [], '', False
    for line in lines:
        if line.startswith('%'): continue
        if line.startswith('\\bottomrule'): break
        if line.startswith('\\midrule'): body = True; continue
        if not body: continue
        m = re.match(r'\\multicolumn\{\d+\}\{@\{\}l\}\{\\emph\{(.*)\}\}\\\\', line)
        if m: group = m.group(1); continue
        if '&' not in line or line.startswith('\\multicolumn') and '&' not in line: continue
        cells = [clean(c) for c in re.split(r'(?<!\\)&', line)]
        rows.append((group, cells))
    return rows


def nums(cell):
    return [(float(x), len(x.split('.')[1]) if '.' in x else 0) for x in re.findall(r'[-+]?(?<![A-Za-z])\d+(?:\.\d+)?', cell)]


RESULTS = []


def check(tname, label, col, expected, group=None, nth=0, scale=1.0, prefix=True, second=None, take=None):
    rows = table(tname)
    label = clean(label)
    second = clean(second) if second else second
    hit = [c for g, c in rows if (c[0].startswith(label) if prefix else c[0] == label) and (group is None or group in g)
           and (second is None or c[1] == second)]
    if len(hit) <= nth: raise SystemExit(f'{tname}: no row {label!r} (group {group!r}, nth {nth})')
    cell = hit[nth][col]
    got = nums(cell)
    if take is not None: got = got[take]
    exp = [scale * float(e) for e in (expected if isinstance(expected, (list, tuple)) else [expected])]
    ok = len(got) == len(exp) and all(abs(v - e) <= 0.5 * 10 ** -d + 1e-9 for (v, d), e in zip(got, exp))
    RESULTS.append((ok, tname, f'{label} | {group or ""} | col {col}', cell, exp))


def one(rows, **kw):
    hit = [r for r in rows if all(r[k] == str(v) for k, v in kw.items())]
    if len(hit) != 1: raise SystemExit(f'{len(hit)} CSV rows match {kw}')
    return hit[0]


def trio(r, a='difference', lo='ci_low', hi='ci_high'):
    return [r[a], r[lo], r[hi]]


# ---------------------------------------------------------------- main-text tables
node = CSV(X / 'node.csv')
nd = lambda cond, diff, metric='R2_CaMg', grp='main_recipe': one(node, group=grp, condition=diff, metric=metric)
for lab, base in (('Droplet mask', 'D'), ('Seeds', 'S'), ('Regions', 'A'), ('Phases', 'P'), ('Element maps (all seven)', 'M'), ('Element maps (Mg, S only)', 'MMgS')):
    ref, ctl = (f'{base}_ref', f'{base}_ctl') if base != 'MMgS' else ('M_refMgS', 'M_ctlMgS')
    check('tab_iv_summary.tex', lab, 3, trio(nd(None, f'contrast_reference_minus_control: {ref} - {ctl}')))
    check('tab_iv_summary.tex', lab, 5, trio(nd(None, f'hardening_minus_orig: {ctl} - orig')))
    if base in 'DSAP':
        check('tab_iv_summary.tex', lab, 4, trio(nd(None, f'destructive_minus_orig: {base}_destr - orig')))
check('tab_iv_summary.tex', 'Ring statistics', 3, trio(nd(None, 'contrast_reference_minus_control: R_ref - orig')))
check('tab_iv_summary.tex', 'Ring statistics', 4, trio(nd(None, 'destructive_minus_orig: R_donor - orig')))
check('tab_iv_summary.tex', 'All nodes together', 3, trio(nd(None, 'contrast_reference_minus_control: REF_ALL - CTL_ALL')))
check('tab_iv_summary.tex', 'All nodes together', 5, trio(nd(None, 'hardening_minus_orig: H - orig')))

sw = CSV(X / 'swap.csv')
s = lambda grp, cond, st, salt, tb='all': one(sw, group=grp, condition=cond, set=st, donor_table=tb, salt=salt)
tau = lambda r, k='tau': [r[k], r[f'{k}_low'], r[f'{k}_high']]
for lab, cond in (('concept path', 'X_C'), ('global bypass', 'X_B'), ('whole head input', 'X_full'), ('crystal-token pool', 'X_tok'), ('SEM branch', 'X_sem')):
    pre = lab if lab not in ('crystal-token pool', 'SEM branch') else '\\quad ' + lab
    for col, salt, grp in ((2, 'NaHCO3', 'main_recipe'), (3, 'CaCl2', 'main_recipe'), (4, 'MgSO4', 'main_recipe'), (5, 'CaCl2', 'main_session'), (6, 'MgSO4', 'main_session')):
        check('tab_swap_summary.tex', pre, col, tau(s(grp, cond, 'R10', salt)), group='Transfer')
check('tab_swap_summary.tex', 'element maps (aligned)', 3, tau(s('main_recipe', 'X_M', 'R5', 'CaCl2')), group='Transfer')
check('tab_swap_summary.tex', 'element maps (aligned)', 4, tau(s('main_recipe', 'X_M', 'R5', 'MgSO4'), 'rho'), group='Share')
L = J(X / 'interventions.json')['swap']
lk = L['main_recipe']['leakage']
check('tab_swap_summary.tex', 'leakage indicator', 3, [lk['G_CaMg']['value'], *lk['G_CaMg']['ci95']], group='together')
check('tab_swap_summary.tex', 'bypass share', 3, [lk['bypass_share']['CaMg']['value'], *lk['bypass_share']['CaMg']['ci95']], group='together')
for col, key in ((3, 'G_CaMg'), (4, 'bypass_share')):
    pass
d_ = L['main_session']['leakage']['G_CaMg']
check('tab_swap_summary.tex', 'leakage indicator', 4, [d_['value'], *d_['ci95']], group='together')
check('tab_swap_summary.tex', 'element maps (aligned)', 2, tau(s('main_recipe', 'X_M', 'R5', 'NaHCO3', 'other')) + tau(s('main_recipe', 'X_M', 'R5', 'NaHCO3', 'other'), 'rho'), group='another recipe table')

tr = CSV(X / 'tradeoff.csv')
tv = lambda split, key, metric, kind='row': one(tr, split=split, kind=kind, key=key, metric=metric)['value']
for lab, key in (('Strongest baseline', 'baseline'), ('Ours, seeds 0--2', 'main'), ('No global bypass', 'noglobal'), ('No step losses', 'conconly_init')):
    kw = dict(prefix=False) if lab == 'No global bypass' else {}
    check('tab_tradeoff.tex', lab, 2, tv('recipe', key, 'R2_mean3'), **kw)
    check('tab_tradeoff.tex', lab, 5, tv('session', key, 'R2_CaMg'), **kw)
    if key != 'baseline':
        check('tab_tradeoff.tex', lab, 6, tv('recipe', key, 'drop_iou'), **kw)
        check('tab_tradeoff.tex', lab, 12, tv('recipe', key, 'phase_bacc'), **kw)
for sp, nth in (('recipe', 0), ('session', 1)):
    for col, pair in ((2, 'main-noglobal'), (3, 'noglobal-noglobal_detach'), (4, 'main-conconly_init')):
        rows = [r for r in tr if r['split'] == sp and r['kind'] == 'difference' and r['key'] == pair and r['metric'] == 'R2_MgSO4']
        if len(rows) != 1: raise SystemExit('tradeoff difference rows')
        rows = rows[0]
        table_rows = [c for g, c in table('tab_tradeoff_diff.tex') if c[1] == '\\mgso{}']
        got = nums(table_rows[nth][col]); exp = [float(rows[k]) for k in ('value', 'ci_low', 'ci_high')]
        RESULTS.append((len(got) == 3 and all(abs(v - e) <= 0.5 * 10 ** -d + 1e-9 for (v, d), e in zip(got, exp)), 'tab_tradeoff_diff.tex', f'MgSO4 {sp} col {col}', table_rows[nth][col], exp))

cm = J(E / 'crystal.json')['tables']['main windows, certain particles']
mdc = (E / 'crystal.md').read_text().split('## main windows, certain particles')[1].split('##')[0]


def md_row(text, label):
    for line in text.split('\n'):
        if line.startswith(f'| {label} |'):
            return [x.strip() for x in line.strip('|').split('|')]
    raise SystemExit(f'no markdown row {label}')


for lab, mlab in (('Detected, all', 'detection, all'), ('Detected, large (', 'detection, large'), ('Detected, other', 'detection, other'),
                  ('Detected, large halite', 'detection, large halite'), ('Precision', 'precision'), ('Mean IoU of matched pairs, large', 'mean IoU of matched pairs, large')):
    r = md_row(mdc, mlab)
    for col, j in ((2, 1), (3, 2), (4, 3), (5, 4)):
        check('tab_crystal_ref.tex', lab, col, [float(v) for v, _ in nums(r[j])])
check('tab_crystal_ref.tex', 'Detected, large gypsum', 1, 29)

cs = CSV(X / 'crystal_strata.csv')
cv = lambda **kw: one(cs, **kw)['value']
base = dict(kind='value', group='main', reference_z=4, min_area=3, convention='pooled')
for lab, st in (('3--4', '3-4'), ('10--19', '10-19'), ('$\\geq$50', '>=50')):
    for col, m in ((2, 'recall'), (3, 'iou_window'), (4, 'iou_full'), (5, 'coverage')):
        check('tab_crystal_strata.tex', lab, col, cv(**base, stratum_type='area', stratum=st, metric=m), group='Area')
    check('tab_crystal_strata.tex', lab, 6, cv(**base, stratum_type='area', stratum=st, metric='beyond_window_pairs'), group='Area', scale=100)
for lab, ph in (('gypsum-like', 'gypsum'), ('other', 'other')):
    check('tab_crystal_strata.tex', lab, 2, cv(**base, stratum_type='phase', stratum=ph, metric='recall'), group='Phase')
    check('tab_crystal_strata.tex', lab, 7, cv(**base, stratum_type='overall', stratum='all', metric=f'phase_window_recall_{ph}'), group='Phase')

dif = lambda g, m: one(cs, kind='difference', group=g, reference_z=4, convention='droplet_average', metric=m)
for lab, g in (('$R{=}6$', 'r6'), ('$R{=}20$', 'r20'), ('$z{=}3$', 'z3')):
    for col, m in ((1, 'seed_recall'), (2, 'seed_precision'), (3, 'region_iou')):
        r = dif(g, m)
        check('tab_crystal_sens.tex', lab, col, [r['value'], r['ci_low'], r['ci_high']], group='(a)')
sens_md = (X / 'crystal_sens.md').read_text().split('## main windows, certain particles')[1]
diff_md = sens_md.split('Difference from the main model')[1].split('##')[0]
for lab, j in (('$R{=}15$', 2), ('$z{=}5$', 5)):
    r = md_row(diff_md, 'detection, large')
    check('tab_crystal_sens.tex', lab, 2, [100 * v for v, _ in nums(r[j])], group='(b)')

lv = CSV(X / 'levels_by_level.csv')
bias = lambda split, key, level: one(lv, split=split, key=key, salt='MgSO4', level_mM=level)['bias']
for lab, split, key, nth in (('Ours, single model', 'recipe', 'ours', 0), ('Ours, 7-run ensemble', 'recipe', 'ours_ens', 0), ('EDS reader', 'recipe', 'reader', 0),
                             ('Ours, single model', 'session', 'ours', 1), ('EfficientNetV2-S', 'session', 'base:tf_efficientnetv2_s', 0)):
    for col, level in ((1, '0.25'), (3, '0.75'), (5, '2')):
        check('tab_mg_levels.tex', lab, col, bias(split, key, level), nth=nth)
cov = CSV(X / 'levels_coverage.csv')
c9 = lambda split, key, level: one(cov, split=split, key=key, calibration='other folds', unit='droplet', nominal_pct=90, salt='MgSO4', true_level_mM=level)['coverage']
for lab, split, key, nth in (('Ours, 7-run ensemble', 'recipe', 'ours_ens', 0), ('Swin-T, single model', 'recipe', 'base:swin_tiny_patch4_window7_224', 0), ('Ours, single model', 'session', 'ours', 1)):
    check('tab_mg_levels.tex', lab, 6, c9(split, key, 'all'), nth=nth, scale=100)
    check('tab_mg_levels.tex', lab, 11, c9(split, key, '2'), nth=nth, scale=100)

sec_csv = {r['model']: r for r in CSV(E / 'secondary_recipe.csv')}
res = J(X / 'resolution.json')
rmd = (X / 'resolution.md').read_text()
for lab, key, model in (('Ours, single model (C3)', 'main', 'Ours (single model)'), ('Swin-T, single model', None, 'Swin-T'), ('Ours, 7-run ensemble', None, 'Ours, 7-run ensemble')):
    check('tab_mg_models.tex', lab, 2, sec_csv[model]['R2_MgSO4'])
    check('tab_mg_models.tex', lab, 3, sec_csv[model]['MAE_MgSO4'])
for lab, mdl in (('Same model at 448 (C0)', 'C0（448）'), ('C0 with droplet-to-substrate', 'C2（448，加基底归一化统计量）')):
    r = md_row(rmd, mdl)
    check('tab_mg_models.tex', lab, 2, r[4]); check('tab_mg_models.tex', lab, 3, r[8]); check('tab_mg_models.tex', lab, 4, r[9])
r = md_row(rmd, 'R2_MgSO4')
check('tab_mg_models.tex', 'Ours (896) $-$ C0 (448)', 2, [float(v) for v, _ in nums(r[1])])
check('tab_mg_models.tex', 'C2 $-$ C0', 2, [float(v) for v, _ in nums(r[2])])
sel = {(r['family'], r['candidate']): r for r in CSV(E / 'selection_dev.csv')}
check('tab_mg_models.tex', 'Ours, single model (C3)', 6, sel[('ours', 'C3')]['recipe R2 MgSO4'])
check('tab_mg_models.tex', 'Same model at 448 (C0)', 7, sel[('ours', 'C0')]['session-dev R2 MgSO4'])

mf = CSV(X / 'map_fidelity.csv')
mv = lambda g, q, el, sc: one(mf, group=g, quantity=q, element=el, scale=sc)
rows_fid = table('tab_mg_fidelity.tex')
for el, start in (('Mg', 0), ('S', None)):
    for col, sc in ((2, 'S0'), (4, 'S2'), (5, 'S4'), (7, 'S16')):
        idx = [i for i, (g, c) in enumerate(rows_fid) if c[0] == el][0]
        for off, grp, q in ((0, 'main', 'r_in'), (2, 'ceiling_block4', 'upper_in'), (3, 'C0', 'r_in'), (4, 'main_minus_C0', 'r_in')):
            row_ = rows_fid[idx + off][1]
            src_ = [r for r in mf if r['group'] == grp and r['element'] == el and r['scale'] == sc and r['quantity'] in (q, 'r_in', 'upper_in')]
            if len(src_) != 1: raise SystemExit(f'fidelity rows {grp} {el} {sc}: {len(src_)}')
            got = nums(row_[col]); exp = [float(src_[0]['value'])]
            RESULTS.append((len(got) >= 1 and abs(got[0][0] - exp[0]) <= 0.5 * 10 ** -got[0][1] + 1e-9, 'tab_mg_fidelity.tex', f'{el} {grp} {sc}', row_[col], exp))

# pipeline tables (harmonised): check against secondary_{recipe,session}.csv
for fname, f in (('tab_main_rev.tex', 'secondary_recipe.csv'), ('tab_session_rev.tex', 'secondary_session.csv')):
    S_ = {r['model']: r for r in CSV(E / f)}
    pairs = [('Swin-T', 'Swin-T'), ('EfficientNetV2-S', 'EfficientNetV2-S'), ('ConvNeXt-T', 'ConvNeXt-T'), ('EfficientNet-B4', 'EfficientNet-B4'), ('DINOv2 ViT-S/14', 'DINOv2 ViT-S/14'), ('Ours, single model', 'Ours (single model)'), ('ResNet-50', 'ResNet-50')]
    if fname == 'tab_session_rev.tex':
        pairs += [('No EDS init', 'No EDS-pretrained init'), ('No step losses, no init', 'Step losses off, no init'), ('No step losses', 'Step losses off, init kept'),
                  ('No global bypass, concept', 'No global bypass, concept gradient cut')]
    for lab, model in pairs:
        kw = dict(prefix=False) if lab in ('No step losses', 'DINOv2 ViT-S/14', 'Swin-T', 'EfficientNetV2-S', 'ConvNeXt-T') else {}
        check(fname, lab, 2, S_[model]['R2_NaHCO3'], **kw); check(fname, lab, 4, S_[model]['R2_MgSO4'], **kw)
        check(fname, lab, 8, S_[model]['R2_mean3'], **kw); check(fname, lab, 10, S_[model]['R2_el7'], **kw)
        if model != 'Ours (single model)':                                                  # the table prints row minus ours
            split_ = 'recipe' if fname == 'tab_main_rev.tex' else 'session'
            d = J(E / 'secondary.json')['splits'][split_][model]['ours_minus_this']['R2_mean3']
            check(fname, lab, 9, [-d['delta'], -d['ci95'][1], -d['ci95'][0]], **kw)
abl = J(E / 'secondary.json')['splits']['recipe']
for lab, model in (('No EDS init', 'No EDS-pretrained init'), ('No step losses', 'Step losses off, init kept'), ('No step losses, no init', 'Step losses off, no init'),
                   ('No map loss', 'No map loss, init kept'), ('No map loss, no init', 'No map loss'), ('No global bypass', 'No global bypass'), ('Window radius 6', 'Window radius 6'),
                   ('Hot-spot threshold $z{=}3$', 'Hot-spot threshold z=3'), ('Fixed disks', 'Fixed disks'), ('Cellpose seeds', 'Cellpose seeds')):
    S_ = {r['model']: r for r in CSV(E / 'secondary_recipe.csv')}
    kw = dict(prefix=False) if lab in ('No step losses', 'No map loss', 'No global bypass', 'No EDS init') else {}
    if lab in ('Window radius 6', 'Hot-spot threshold $z{=}3$'):
        kw = dict(prefix=True)
    check('tab_ablation_rev.tex', lab, 1, S_[model]['R2_mean3'], **kw)
    check('tab_ablation_rev.tex', lab, 5, S_[model]['R2_MgSO4'], **kw)
    d = abl[model]['ours_minus_this']['R2_mean3']
    check('tab_ablation_rev.tex', lab, 2, [-d['delta'], -d['ci95'][1], -d['ci95'][0]], **kw)
steps = J((ROOT / A.macros).resolve())['macros']
st = table('tab_steps_rev.tex')
first = [c for g, c in st if c[1] == 'IoU'][0]
RESULTS.append(('(no step losses, no init)' in first[3] and '\\AblConcIoU{}' in first[3] and abs(float(steps['AblConcIoU']['tex']) - J(E.parent / 'rev_eval_extra/numbers_rev.json')['data']['steps']['metrics']['conconly']['mean']['drop_iou']) < 0.005,
                'tab_steps_rev.tex', 'column of no step losses, no init', first[3], [steps['AblConcIoU']['tex']]))
ses = (TAB / 'tab_session_rev.tex').read_text()
eff = [float(x) for x in J(E / 'secondary.json')['splits']['session']['EfficientNet-B4']['seeds']['R2_mean3']]
RESULTS.append((f'$-${abs(min(eff)):.2f}' in ses and f'median of the five seeds is {sorted(eff)[2]:.3f}' in ses, 'tab_session_rev.tex', 'EfficientNet-B4 footnote', f'{min(eff):.2f} / {sorted(eff)[2]:.3f}', [min(eff), sorted(eff)[2]]))

# ---------------------------------------------------------------- supplement tables
dv = {(r['family'], r['candidate']): r for r in CSV(E / 'selection_dev.csv')}
for lab, fam, c in (('Ours', 'ours', 'C3'), ('Ours', 'ours', 'C5'), ('Swin-T', 'swin_tiny_patch4_window7_224', 'C5'), ('ConvNeXt-T', 'convnext_tiny', 'C3'), ('DINOv2', 'vit_small_patch14_dinov2', 'C0')):
    nth = 0
    rows_ = [x for g, x in table('tab_s_dev.tex') if x[0].startswith(lab) and x[1].startswith(c)]
    r = rows_[0]
    for col, key in ((3, 'recipe R2 NaHCO3'), (5, 'recipe R2 MgSO4'), (6, 'R (recipe)'), (11, 'P')):
        got = nums(r[col]); e_ = float(dv[(fam, c)][key])
        RESULTS.append((abs(got[0][0] - e_) <= 0.5 * 10 ** -got[0][1] + 6e-5, 'tab_s_dev.tex', f'{lab} {c} col {col}', r[col], [e_]))
for lab, cond, grp, nth in (('Droplet: reference', 'D_ref', 'main_recipe', 0), ('All references (REF-ALL)', 'REF_ALL', 'main_recipe', 0), ('All references (REF-ALL)', 'REF_ALL', 'noglobal', 1),
                            ('All maps: reference', 'M_ref', 'main_recipe', 0)):
    check('tab_s_iv_conditions.tex', lab, 3, one(node, group=grp, condition=cond, metric='R2_MgSO4')['value'], nth=nth)
    check('tab_s_iv_conditions.tex', lab, 5, one(node, group=grp, condition=cond, metric='R2_CaMg')['value'], nth=nth)
for fname, grp in (('tab_s_swap_recipe_tau.tex', 'main_recipe'), ('tab_s_swap_session_tau.tex', 'main_session'), ('tab_s_swap_gradcut_tau.tex', 'noglobal_detach')):
    check(fname, 'whole head input', 4, tau(s(grp, 'X_full', 'R10', 'CaCl2')), second='R10')
    check(fname, 'concept CNN', 5, tau(s(grp, 'X_cnn', 'R10', 'MgSO4')), second='R10')
check('tab_s_swap_recipe_bytable_tau.tex', 'element maps (aligned)', 3, tau(s('main_recipe', 'X_M', 'R5', 'NaHCO3', 'other')), second='R5, other table')
r = s('main_recipe', 'X_C', 'R10', 'CaCl2')
check('tab_s_swap_recipe_mae.tex', 'concept path', 4, [r['dMAE'], r['dMAE_low'], r['dMAE_high']], second='R10')
for lab, z, m in (('Main, 5 seeds', 3, 3), ('Main, 5 seeds', 4, 12), ('Main, 5 seeds', 5, 50)):
    nth = {(3, 3): 0, (4, 12): 4, (5, 50): 8}[(z, m)]
    base_ = dict(kind='value', group='main', reference_z=z, min_area=m, convention='pooled', stratum_type='overall', stratum='all')
    check('tab_s_strata_thresholds_pooled.tex', lab, 2, cv(**base_, metric='recall'), nth=nth)
    check('tab_s_strata_thresholds_pooled.tex', lab, 4, cv(**base_, metric='iou_window'), nth=nth)
for lab, st_ in (('5--9', '5-9'), ('20--49', '20-49')):
    check('tab_s_strata_bins.tex', lab, 3, cv(**base, stratum_type='area', stratum=st_, metric='recall'), group='area')
    check('tab_s_strata_bins.tex', lab, 9, cv(**base, stratum_type='area', stratum=st_, metric='beyond_window_instances'), group='area')
for el, sc, lab in (('Mg', 'S4', '$\\sigma{=}4$'), ('S', 'B0-1', 'band 0--1'), ('Cl', 'S16', '$\\sigma{=}16$')):
    r = mv('main', 'r_in', el, sc)
    check('tab_s_fidelity_inside_A.tex', el, 3, [r['value'], r['ci_lo'], r['ci_hi']], prefix=False, second=lab)
    r = mv('pre448', 'r_full', el, sc)
    check('tab_s_fidelity_whole_A.tex', el, 6, [r['value'], r['ci_lo'], r['ci_hi']], prefix=False, second=lab)
    r = mv('C0', 'amplitude_ratio_in', el, sc)
    check('tab_s_fidelity_amplitude_A.tex', el, 3, [r['value'], r['ci_lo'], r['ci_hi']], prefix=False, second=lab)
for lab, split, key, level in (('Ours, single', 'recipe', 'ours', '0.5'), ('EDS reader', 'recipe', 'reader', '2'), ('Staged', 'recipe', 'staged', '1'), ('C2', 'recipe', 'C2', '0.25')):
    r = one(lv, split=split, key=key, salt='MgSO4', level_mM=level)
    for col, k in ((3, 'mean_pred'), (4, 'bias'), (5, 'MAE'), (6, 'RMSE')):
        kw = dict(prefix=False) if lab in ('Ours, single', 'EDS reader') else {}
        check('tab_s_calib_levels_MgSO4.tex', lab, col, r[k], second=level, **kw)
rec = CSV(X / 'levels_recalibration.csv')
for lab, m in (('linear', 'linear'), ('inverse regression', 'inverse'), ('isotonic', 'isotonic')):
    r = one(rec, split='recipe', key='ours', method=m, salt='MgSO4')
    check('tab_s_calib_recal.tex', lab, 7, r['R2']); check('tab_s_calib_recal.tex', lab, 9, r['bias_2mM'])
on = CSV(X / 'old_new.csv')
ov = lambda sp, model, metric: [one(on, table='metrics', split_or_subset=sp, model=model, metric=metric)[k] for k in ('first_submission', 'revision')]
for lab, model in (('Ours, single model', 'Ours (single model)'), ('ResNet-101', 'ResNet-101'), ('No EDS init', 'No EDS-pretrained init'), ('ViT-S/16', 'ViT-S/16')):
    for sp, f_ in (('recipe', 'tab_s_oldnew_recipe_r2.tex'), ('session', 'tab_s_oldnew_session_r2.tex')):
        check(f_, lab, 4, ov(sp, model, 'R2_MgSO4'))
        check(f_, lab, 5, ov(sp, model, 'R2_mean3'))
for m_, col in (('R2_NaHCO3', 2), ('MAE_MgSO4', 7)):
    r = [x for x in on if x['table'] == 'same_droplets' and x['model'] == 'Ours (single model)' and x['metric'] == m_]
    for x in r:
        nth = 0 if x['split_or_subset'] == '按配方划分' else 1
        check('tab_s_oldnew_same.tex', 'Ours, single model', col, [x['first_submission'], x['revision']], nth=nth)
dup = CSV(X / 'disclosure_duplicates.csv')
rows_d = table('tab_s_duplicates.tex')
for i, (g, c) in enumerate(rows_d):
    members = sorted((r['droplet'].replace('_rep', ''), r['file']) for r in dup if r['tree'] == 'data' and r['group'] == str(i))
    shown = sorted(tuple(x.split(': ')) for x in c[1].replace('\\_', '_').split('; '))
    RESULTS.append((shown == members, 'tab_s_duplicates.tex', f'group {i + 1}', c[1], members))
within = J(E / 'day.json')['splits']['recipe']['within_day_R2']
daymd = (E / 'day.md').read_text()
for lab, model in (('Ours, single model', 'Ours (single model)'), ('Swin-T, 7-run ensemble', 'Swin-T, 7-run ensemble')):
    check('tab_s_batch_within.tex', 'recipe', 2, within[model]['NaHCO3'], second=lab)
for lab, nth in (('Ours, single model', 0), ('Swin-T, 7-run ensemble', 0)):
    r = md_row(daymd.split('### AUC of predicted NaHCO3')[1], lab if lab != 'Ours, single model' else 'Ours (single model)')
    check('tab_s_batch_auc.tex', lab, 3, [float(v) for v, _ in nums(r[3])])
costmd = (X / 'cost_rev.md').read_text()
for lab, mdl in (('Ours, single (896)', '本模型（单个）'), ('Swin-T', 'Swin-T')):
    lines = [l for l in costmd.split('\n') if l.startswith(f'| {mdl} |')]
    single = [x.strip() for x in lines[0].strip('|').split('|')]; tta = [x.strip() for x in lines[1].strip('|').split('|')]
    check('tab_s_cost.tex', lab, 1, single[4]); check('tab_s_cost.tex', lab, 2, [float(v) for v, _ in nums(single[5])]); check('tab_s_cost.tex', lab, 3, [float(v) for v, _ in nums(tta[5])])

# ---------------------------------------------------------------- extra macros against the reports
M = J((ROOT / A.macros).resolve())['macros']
MAC = []


def mac(name, expected, scale=1.0):
    got = nums(M[name]['tex'].replace('$-$', '-').replace('{,}', '').replace('--', ' to '))
    exp = [scale * float(e) for e in (expected if isinstance(expected, (list, tuple)) else [expected])]
    ok = len(got) == len(exp) and all(abs(v - e) <= 0.5 * 10 ** -d + 1e-9 for (v, d), e in zip(got, exp))
    MAC.append((ok, name, M[name]['tex'], exp))


for lab, base_ in (('D', 'Drop'), ('S', 'Seed'), ('A', 'Reg'), ('P', 'Phase')):
    mac(f'IvRefCtl{base_}CaMg', trio(nd(None, f'contrast_reference_minus_control: {lab}_ref - {lab}_ctl')))
    mac(f'IvDst{base_}Mg', trio(nd(None, f'destructive_minus_orig: {lab}_destr - orig', 'R2_MgSO4')))
    mac(f'IvHrd{base_}Three', trio(nd(None, f'hardening_minus_orig: {lab}_ctl - orig', 'R2_mean3')))
mac('IvRRefAllCaMg', one(node, group='main_recipe', condition='REF_ALL', metric='R2_CaMg')['value'])
for st_, salt, c in (('Rec', 'CaCl2', 'C'), ('Rec', 'MgSO4', 'B'), ('Day', 'CaCl2', 'Full'), ('Rec', 'NaHCO3', 'Cnn')):
    cond = {'C': 'X_C', 'B': 'X_B', 'Full': 'X_full', 'Cnn': 'X_cnn'}[c]
    grp = 'main_recipe' if st_ == 'Rec' else 'main_session'
    mac(f'SwTau{st_}{c}{ {"CaCl2": "Ca", "MgSO4": "Mg", "NaHCO3": "Na"}[salt] }'.replace(' ', ''), tau(s(grp, cond, 'R10', salt)))
mac('SwNaOtherMapTau', tau(s('main_recipe', 'X_M', 'R5', 'NaHCO3', 'other')))
mac('SwMapRecRhoMg', tau(s('main_recipe', 'X_M', 'R5', 'MgSO4'), 'rho'))
mac('SwSameRecCAbsCa', [s('main_recipe', 'X_C', 'SR', 'CaCl2')[k] for k in ('abs_change', 'abs_change_low', 'abs_change_high')])
mac('TradeDStepDayMg', [one(tr, split='session', kind='difference', key='main-conconly_init', metric='R2_MgSO4')[k] for k in ('value', 'ci_low', 'ci_high')])
mac('TradeNoBypDayCaMg', tv('session', 'noglobal', 'R2_CaMg'))
mac('CrysMainModelDetAll', float(md_row(mdc, 'detection, all')[1].split()[0]), 100); mac('CrysMainModelDetLarge', float(md_row(mdc, 'detection, large')[1].split()[0]), 100)
mac('CrysMainZfourDetLarge', float(md_row(mdc, 'detection, large')[3].split()[0]), 100)
mac('StrataAoneRec', cv(**base, stratum_type='area', stratum='3-4', metric='recall'))
mac('StrataAfiveBeyondPairs', cv(**base, stratum_type='area', stratum='>=50', metric='beyond_window_pairs'), 100)
mac('SensRadSixDSeedR', [dif('r6', 'seed_recall')[k] for k in ('value', 'ci_low', 'ci_high')])
mac('FidInMgSfour', mv('main', 'r_in', 'Mg', 'S4')['value']); mac('FidAmpSSsixteen', mv('main', 'amplitude_ratio_in', 'S', 'S16')['value'])
mac('FidDInMgBtwo', [mv('main_minus_C0', 'r_in', 'Mg', 'B1-2')[k] for k in ('value', 'ci_lo', 'ci_hi')])
mac('CalOursBiasMgTwo', bias('recipe', 'ours', '2')); mac('CalDayEffBiasMgTwo', bias('session', 'base:tf_efficientnetv2_s', '2'))
mac('CalEnsCovTopCa', one(cov, split='recipe', key='ours_ens', calibration='other folds', unit='droplet', nominal_pct=90, salt='CaCl2', true_level_mM='2')['coverage'], 100)
mac('CalRecalInverseRMg', one(rec, split='recipe', key='ours', method='inverse', salt='MgSO4')['R2'])
mac('ResDMainMg', [float(v) for v, _ in nums(md_row(rmd, 'R2_MgSO4')[1])])
for m_, model in (('PvalRecOursCa', 'Ours (single model)'), ('PvalRecBaseCa', 'Swin-T')):
    mac(m_, sec_csv[model]['R2_CaCl2'])
sess_csv = {r['model']: r for r in CSV(E / 'secondary_session.csv')}
mac('AblTNoInitDay', sess_csv['No EDS-pretrained init']['R2_mean3']); mac('BthreeEffNetDay', sess_csv['EfficientNetV2-S']['R2_mean3'])
d = nums(sess_csv['EfficientNetV2-S']['diff R2_mean3']); mac('BdiffEffNetDay', [v for v, _ in d])
d = nums(sec_csv['No map loss']['diff R2_mean3']); mac('AblTNoMapNoInitRecD', [-d[0][0], -d[2][0], -d[1][0]])
mac('OldDayThree', ov('session', 'Ours (single model)', 'R2_mean3')[0]); mac('OldRecEffNetThree' if 'OldRecEffNetThree' in M else 'OldEffNetRecThree', ov('recipe', 'EfficientNetV2-S', 'R2_mean3')[0])
mac('BatchAUCTwentythreeEns', float(md_row(daymd.split('### AUC of predicted NaHCO3')[1], 'Ours, 7-run ensemble')[3].split()[0]))
r = md_row(daymd.split('## recipe split')[1], 'imaging day (train)')
mac('BatchDayNa', r[1]); mac('BatchDayMAENa', r[4])
d7 = (E / 'd7.md').read_text()
r = md_row(d7, 'model (mean of 5 seeds)'); mac('DrefModelIoUMed', r[1]); mac('DrefModelDist', r[5].split()[0])
mac('DrefTrainIoUMed', md_row(d7, 'training mask')[1])
mac('SocPredMaxSD', re.search(r'最大 ([0-9.]+)（容差', (X / 'sem_only_check.md').read_text()).group(1))
mac('ThesisSingleNullFlat', md_row((X / 'thesis_metrics.md').read_text(), '无图预测器（训练折各元素均值）展平 R2')[1].split()[0])
readme = (ROOT.parent / 'droplet_mask/README.txt').read_text()                             # the authors' note on the masks
mac('DiscMaskChanged', re.search(r'有 (\d+) 滴，其中', readme).group(1)); mac('DiscMaskRestMedian', re.search(r'与原掩膜 IoU 中位数 ([0-9.]+)', readme).group(1))
mac('DiscRegFallback', re.search(r'625 滴中有 (\d+) 滴使用中位数回退', (X / 'disclosure.md').read_text()).group(1))

n_tab, bad_tab = len(RESULTS), [r for r in RESULTS if not r[0]]
n_mac, bad_mac = len(MAC), [r for r in MAC if not r[0]]
if A.report:
    with open(A.report, 'w') as f:
        for ok, t_, where, cell, exp in RESULTS: f.write(f'{"ok  " if ok else "FAIL"}\t{t_}\t{where}\t{cell}\t{exp}\n')
        for ok, name_, tex, exp in MAC: f.write(f'{"ok  " if ok else "FAIL"}\tmacro\t{name_}\t{tex}\t{exp}\n')
print(f'table cells checked: {n_tab}, failed: {len(bad_tab)}; tables covered: {len({r[1] for r in RESULTS})}')
print(f'extra macros checked: {n_mac}, failed: {len(bad_mac)}')
for r in bad_tab: print('FAIL', r[1:])
for r in bad_mac: print('FAIL', r[1:])
sys.exit(1 if bad_tab or bad_mac else 0)
