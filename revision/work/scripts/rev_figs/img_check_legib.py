#!/usr/bin/env python
"""Automatic check of the image figures: every plotted number (img_data/plotted_*.json) against the revision result files.

Reference sources (read here directly, not through the plotting code):
  results/rev_eval/{primary,secondary}.json, results/rev_eval_extra/{numbers_rev.json, numbers_rev.tex, tables_rev.md,
  crystal_strata.json, levels_by_level.csv}, results/cv5/main_recipe_*/fold*/{pred_test.npz, metrics.json},
  the sample table of the dataset, the training targets of the revision, seed_scores() of src/e2e/train.py.
Exit status 1 if any check fails. Writes img_data/check_report.{json,txt}.

_figfix copy of img_check.py for fig_zoom with panels a-i. The numbers of the two removed panels are checked on the
figures that carry them now (figures_results_plotted.json: fig_analysis(b) and fig_predictions(d)).

_legib copy of img_check_figfix.py: same checks; only $FIG_OUT (optional) chooses the folder of the plotted values
(img_data/plotted_*.json, figures_results_plotted.json) and of the report. Inputs are read from C.DATA as before.
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import img_common as C

sys.path.insert(0, str(C.WORK / 'src'))
RES = []
OUT = Path(os.environ.get('FIG_OUT') or C.OUT)
PLOT = OUT / 'img_data'


def check(name, got, ref, tol, source):
    got_a, ref_a = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    ok = got_a.shape == ref_a.shape and bool(np.all(np.abs(got_a - ref_a) <= tol))
    RES.append(dict(name=name, ok=ok, n=int(got_a.size), max_abs_diff=float(np.max(np.abs(got_a - ref_a))) if got_a.shape == ref_a.shape else None,
                    tol=tol, source=source))


def check_str(name, got, ref, source):
    RES.append(dict(name=name, ok=got == ref, n=1, got=got, expected=ref, source=source))


def load(name):
    return json.loads((PLOT / f'plotted_{name}.json').read_text())


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def main():
    meta = {r['sid']: r for r in C.samples()}
    N = json.loads((C.EX / 'numbers_rev.json').read_text()); M = N['macros']
    tex = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*?)\}\s*%', (C.EX / 'numbers_rev.tex').read_text()))
    P = json.loads((C.EV / 'primary.json').read_text())['splits']['recipe']['ours']['mean']
    S = json.loads((C.EV / 'secondary.json').read_text())['splits']['recipe']
    # ---------------- the prediction files read by the figures are the ones behind the evaluation reports
    per = []
    for run in C.SINGLE:
        per.append(np.mean([r2(C.to_salts(p), C.to_salts(y)) for _, p, y in (C.pred_fold(run, f) for f in range(5))], 0))
    check('single model R2 per salt from pred_test.npz = primary.json', np.mean(per, 0), [P['R2_NaHCO3'], P['R2_CaCl2'], P['R2_MgSO4']], 1e-9, 'primary.json splits.recipe.ours.mean')
    ens = np.mean([r2(C.to_salts(p), C.to_salts(y)) for _, p, y in (C.ensemble_fold(f) for f in range(5))], 0)
    E = S['Ours, 7-run ensemble']
    check('7-run ensemble R2 per salt = secondary.json', ens, [E['mean']['R2_NaHCO3'], E['mean']['R2_CaCl2'], E['mean']['R2_MgSO4']], 1e-9, 'secondary.json recipe "Ours, 7-run ensemble"')
    check_str('ensemble members = secondary.json', ','.join(C.ENSEMBLE), ','.join(E['runs']), 'secondary.json runs')
    tm = (C.EX / 'tables_rev.md').read_text()
    row = [l for l in tm.splitlines() if l.startswith('| recipe: Ours, 7-run ensemble')][0].split('|')
    check('ensemble R2 mean of 3 salts = tables_rev.md', round(float(ens.mean()), 3), float(row[9]), 5e-4, 'tables_rev.md recipe table')
    # ---------------- fig_gallery_steps
    G = load('gallery'); sel = json.loads((C.DATA / 'selection.json').read_text())
    for kind, d in G.items():
        sid = d['sid']; f = C.fold_of(sid); t = [float(meta[sid][k]) for k in ('NaHCO3_mM', 'CaCl2_mM', 'MgSO4_mM')]
        check(f'gallery {kind} recipe bars = sample table', d['salts_recipe'], t, 1e-6, 'samples.csv')
        z = np.load(C.CV / 'main_recipe_s0' / f'fold{f}' / 'pred_test.npz'); i = [str(s) for s in z['sample_ids']].index(sid)
        check(f'gallery {kind} single-model bars = pred_test.npz seed 0', d['salts_pred_single_seed0'], C.to_salts(z['pred'][i])[0], 1e-6, f'main_recipe_s0/fold{f}/pred_test.npz')
        es = []
        for run in C.ENSEMBLE:
            z = np.load(C.CV / run / f'fold{f}' / 'pred_test.npz'); es.append(z['pred'][[str(s) for s in z['sample_ids']].index(sid)])
        check(f'gallery {kind} ensemble markers = mean of 7 pred_test.npz', d['salts_pred_ensemble'], C.to_salts(np.mean(es, 0))[0], 1e-5, 'ensemble runs fold pred_test.npz')
        check_str(f'gallery {kind} droplet = selection rule', sid, sel['gallery'][kind], 'selection.json')
    check('round droplets (selection) = NRound', sel['n_round'], int(tex['NRound']), 0, 'numbers_rev.tex NRound')
    # ---------------- fig_intro
    d = load('intro'); sid = d['sid']; f = d['fold']
    z = np.load(C.CV / 'main_recipe_s0' / f'fold{f}' / 'pred_test.npz'); i = [str(s) for s in z['sample_ids']].index(sid)
    check('overview element bars = pred_test.npz seed 0', d['elements_pred'], z['pred'][i], 1e-6, f'main_recipe_s0/fold{f}/pred_test.npz')
    check('overview salt bars = pred_test.npz seed 0', d['salts_pred'], C.to_salts(z['pred'][i])[0], 1e-6, 'idem')
    check('overview recipe lines = sample table', d['elements_recipe'], [float(meta[sid][f'{e}_mM']) for e in C.EL], 1e-5, 'samples.csv')
    check('overview hardness from Ca + Mg', [d['hardness_pred'], d['hardness_recipe']],
          [(z['pred'][i][1] + z['pred'][i][3]) * 100.09, (float(meta[sid]['Ca_mM']) + float(meta[sid]['Mg_mM'])) * 100.09], 1e-3, 'Ca, Mg x 100.09 mg/L')
    iz = np.load(C.B8 / 'main_recipe_s0' / f'fold{f}' / 'identity.npz'); k = [str(s) for s in iz['sample_ids']].index(sid)
    s = slice(iz['offsets'][k], iz['offsets'][k + 1]); att = iz['att'][s]
    check('overview attention bars = stored identity output', d['attention_top14'], np.sort(att)[::-1][:14], 1e-6, 'crystal_main_b8 identity.npz')
    # ---------------- fig_zoom
    Z = load('zoom'); st = json.loads((C.EX / 'crystal_strata.json').read_text())['groups']['main']['variants']['z4_min3']
    check_str('zoom panels recorded: a-i, removed panels absent', ','.join(sorted(x for x in Z if len(x) == 1)), 'a,b,c,d,e,f,g,h,i', 'plotted_zoom.json')
    bins = ['3-4', '5-9', '10-19', '20-49', '>=50']
    check('(d) recall per size = crystal_strata.json', Z['d']['recall'], [st['pooled'][f'area|{b}']['recall'] for b in bins], 1e-9, 'crystal_strata.json z4_min3 pooled')
    H = json.loads((C.DATA / 'hits.json').read_text())
    check('(d) recall per size = independent recomputation (img_hits.py)', Z['d']['recall'], H['recall_bins'], 1e-6, 'hits.json')
    check('(d) instance counts = independent recomputation', Z['d']['n'], H['n_bins'], 0, 'hits.json')
    check('overall pooled recall: hits.json = crystal_strata.json', H['recall_all'], st['pooled']['overall|all']['recall'], 1e-6, 'crystal_strata.json')
    m = [json.loads((C.CV / r / f'fold{f}' / 'metrics.json').read_text()) for r in C.SINGLE for f in range(5)]
    check('droplet-average seed recall = metrics.json = macro SeedR', st['droplet_average']['seed_recall'], np.mean([x['seed_recall'] for x in m]), 2e-3, 'metrics.json; macro SeedR=' + tex['SeedR'])
    I = N['data']['identity']['mean_over_seeds']
    for k, ph in enumerate(C.PH):
        a = Z['f'][ph]; b = I['radial_position'][ph]
        check(f'(f) radial quartiles {ph} = numbers_rev.json', [a['q25'], a['median'], a['q75']], [b['q25'], b['median'], b['q75']], 1e-9, 'numbers_rev.json identity.radial_position')
    check_str('ZoomRgyp', f"{Z['f']['gypsum']['median']:.2f}", tex['ZoomRgyp'], 'numbers_rev.tex')
    check_str('ZoomRgypIQR', f"{Z['f']['gypsum']['q25']:.2f}--{Z['f']['gypsum']['q75']:.2f}", tex['ZoomRgypIQR'], 'numbers_rev.tex')
    check_str('ZoomRhal', f"{Z['f']['halite']['median']:.2f}", tex['ZoomRhal'], 'numbers_rev.tex')
    check_str('ZoomRhalIQR', f"{Z['f']['halite']['q25']:.2f}--{Z['f']['halite']['q75']:.2f}", tex['ZoomRhalIQR'], 'numbers_rev.tex')
    key = lambda l: f'{l:g}'
    for lab, salt in [('NaHCO$_3$$^{\\dagger}$', 'NaHCO3'), ('CaCl$_2$', 'CaCl2'), ('MgSO$_4$', 'MgSO4')]:
        c = Z['g'][lab]
        check(f'(g) seeds vs {salt} = numbers_rev.json', c['mean'], [I['by_level'][salt][key(l)]['seeds'] for l in c['levels']], 1e-9, 'numbers_rev.json identity.by_level')
    for lab, salt in [('CaCl$_2$', 'CaCl2'), ('MgSO$_4$', 'MgSO4')]:
        c = Z['h'][lab]
        check(f'(h) attention on gypsum vs {salt} = numbers_rev.json', c['mean'], [I['by_level'][salt][key(l)]['attention']['gypsum'] for l in c['levels']], 1e-9, 'numbers_rev.json identity.by_level')
    # phase area per level: carried by fig_analysis(b)
    FR = json.loads((OUT / 'figures_results_plotted.json').read_text())
    area = {}
    for salt, ph in [('CaCl2', 'gypsum'), ('MgSO4', 'gypsum'), ('NaHCO3', 'gypsum'), ('NaHCO3', 'halite')]:
        c = FR['fig_analysis'][f'b|mean|{salt}|{ph}']; area[(salt, ph)] = c['y']
        check(f'fig_analysis(b) {ph} area vs {salt} = numbers_rev.json', c['y'], [I['by_level'][salt][key(l)]['phase_area_percent'][ph] for l in c['x']], 1e-9, 'numbers_rev.json identity.by_level')
    h = Z['g']; i_ = Z['h']
    pc = lambda v: f'{v:.1f}\\%'
    for name, val, fmt in [
            ('ZoomGypCaLo', area[('CaCl2', 'gypsum')][0], pc), ('ZoomGypCaHi', area[('CaCl2', 'gypsum')][-1], pc),
            ('ZoomGypMgLo', area[('MgSO4', 'gypsum')][0], pc), ('ZoomGypMgHi', area[('MgSO4', 'gypsum')][-1], pc),
            ('ZoomHalNaLo', area[('NaHCO3', 'halite')][0], pc), ('ZoomHalNaHi', area[('NaHCO3', 'halite')][-1], pc),
            ('ZoomGypNaLo', area[('NaHCO3', 'gypsum')][0], pc), ('ZoomGypNaHi', area[('NaHCO3', 'gypsum')][-1], pc),
            ('ZoomSeedCaLo', h['CaCl$_2$']['mean'][0], lambda v: f'{v:.0f}'), ('ZoomSeedCaHi', h['CaCl$_2$']['mean'][-1], lambda v: f'{v:.0f}'),
            ('ZoomSeedMgLo', min(h['MgSO$_4$']['mean']), lambda v: f'{v:.0f}'), ('ZoomSeedMgHi', max(h['MgSO$_4$']['mean']), lambda v: f'{v:.0f}'),
            ('ZoomAttCaLo', i_['CaCl$_2$']['mean'][0], lambda v: f'{v:.2f}'), ('ZoomAttCaHi', i_['CaCl$_2$']['mean'][-1], lambda v: f'{v:.2f}'),
            ('ZoomAttMgLo', i_['MgSO$_4$']['mean'][0], lambda v: f'{v:.2f}'), ('ZoomAttMgHi', i_['MgSO$_4$']['mean'][-1], lambda v: f'{v:.2f}')]:
        check_str(name, fmt(val), tex[name], 'numbers_rev.tex')
    # mean prediction per level: carried by fig_predictions(d) as level + single-model bias
    lv = {}
    for r in csv.DictReader(open(C.EX / 'levels_by_level.csv')):
        if r['split'] == 'recipe' and r['key'] == 'ours':
            lv[(r['salt'], float(r['level_mM']))] = float(r['mean_pred'])
    mean_pred = {}
    for salt in ('NaHCO3', 'CaCl2', 'MgSO4'):
        b = FR['fig_predictions'][f'd|bias|single|{salt}']; mean_pred[salt] = [x + y for x, y in zip(b['x'], b['y'])]
        check(f'fig_predictions(d) level + single-model bias, {salt} = levels_by_level.csv', mean_pred[salt], [lv[(salt, float(l))] for l in b['x']], 1e-6, 'levels_by_level.csv recipe/ours')
    mg = mean_pred['MgSO4']
    check('fig_predictions(d) MgSO4 means = numbers_rev.json single_mean_MgSO4_prediction_by_level', mg, list(N['data']['recipe']['single_mean_MgSO4_prediction_by_level'].values()), 1e-6, 'numbers_rev.json recipe')
    check_str('ZoomMgTop', f'{100 * mg[-1] / 2:.0f}\\%', tex['ZoomMgTop'], 'numbers_rev.tex')
    per = []
    for run in C.SINGLE:
        got = {}
        for f in range(5):
            ids, p, _ = C.pred_fold(run, f); got.update(zip([str(x) for x in ids], C.to_salts(p)[:, 2]))
        lev = {s: float(meta[s]['MgSO4_mM']) for s in got}
        per.append(np.mean([v for s, v in got.items() if lev[s] == 2.0]) / np.mean([v for s, v in got.items() if lev[s] == 0.25]))
    check_str('ZoomMgPred', f'a factor of {np.mean(per):.1f}', tex['ZoomMgPred'], 'numbers_rev.tex (ratio per seed, then mean)')
    conf = st['confusion_mean_over_seeds']['phase_window']['overall|all']
    check('(i) confusion counts = crystal_strata.json', Z['i']['counts'], conf, 1e-9, 'crystal_strata.json phase_window overall')
    check('(i) mean diagonal = pooled phase balanced accuracy', Z['i']['balanced_accuracy'], st['pooled']['overall|all']['phase_window_bacc'], 2e-3, 'crystal_strata.json')
    # single examples: seed recall of droplet (c) with the training code, droplet IoU of the stored droplets against the targets
    from e2e.train import seed_scores
    sid = Z['c']['sample']; q = C.droplet(sid); d896 = C.to_size(q['drop448'], 896); s896 = np.repeat(np.repeat(q['salt448'], 2, 0), 2, 1)
    rec = seed_scores(q['seeds'][None], s896[None], d896[None])[0][0]
    check('(c) droplet seed recall = seed_scores() of train.py', Z['c']['droplet_recall'], rec, 1e-9, 'src/e2e/train.py')
    for letter in ('a', 'b', 'e'):
        sid = Z[letter]['sample']; q = C.droplet(sid); f = int(q['fold'])
        iz = np.load(C.B8 / 'main_recipe_s0' / f'fold{f}' / 'identity.npz'); k = [str(s) for s in iz['sample_ids']].index(sid)
        d896 = C.to_size(q['drop448'], 896) > 0; dp = iz['droplet'][k]
        iou = (dp & d896).sum() / (dp | d896).sum()
        check(f'({letter}) droplet IoU of the example from the stored output', iou, iz['drop_iou'][k], 1e-5, 'crystal_main_b8 identity.npz')
    z = Z['e']; q = C.droplet(z['sample']); check('(e) number of crystals', z['n_crystals'], len(q['att']), 0, 'img_data droplet')
    # ---------------- fig_data
    D = load('data')
    for t in D['tiles']:
        r = meta[t['sid']]; others = [v for k_, v in zip(C.SK, r['salts']) if k_ != t['salt']]
        ok = abs(r['salts'][C.SK.index(t['salt'])] - t['level']) < 1e-9 and others == [1.0, 1.0] and r['sem_signal'] == t['detector']
        RES.append(dict(name=f"data tile {t['sid']} recipe and detector = sample table", ok=bool(ok), n=1, source='samples.csv'))
    check_str('data grid = selection rule', json.dumps(D['grid']), json.dumps(sel['data_grid']), 'selection.json')
    # ---------------- architecture figure (values drawn from the exported tensors)
    A_ = json.loads((C.DATA / 'flow_T3_S14_5_rep.json').read_text()); sid = A_['meta']['sid']; f = A_['meta']['fold']
    z = np.load(C.CV / 'main_recipe_s0' / f'fold{f}' / 'pred_test.npz'); i = [str(s) for s in z['sample_ids']].index(sid)
    check('architecture output bars = pred_test.npz seed 0', A_['conc']['salt_pred'], C.to_salts(z['pred'][i])[0], 1e-6, f'main_recipe_s0/fold{f}/pred_test.npz')
    check('architecture recipe bars = sample table', A_['conc']['salt_true'], [float(meta[sid][k]) for k in ('NaHCO3_mM', 'CaCl2_mM', 'MgSO4_mM')], 1e-6, 'samples.csv')
    iz = np.load(C.B8 / 'main_recipe_s0' / f'fold{f}' / 'identity.npz'); k = [str(s) for s in iz['sample_ids']].index(sid)
    s = slice(iz['offsets'][k], iz['offsets'][k + 1])
    check('architecture number of crystals = stored identity output', A_['meta']['K'], iz['n_crystals'][k], 0, 'crystal_main_b8')
    check('architecture token attention = stored identity output', [t['att'] for t in A_['tokens_all']], iz['att'][s], 5.1e-6, 'crystal_main_b8 (rounded to 5 decimals)')
    check('architecture phase fraction icon = stored identity output', A_['phase_frac'], iz['phase_frac'][k], 1e-6, 'crystal_main_b8')
    cost = [x for x in json.loads((C.EX / 'cost_rev.json').read_text())['timing'] if x['key'] == 'main_single'][0]['params']
    check('architecture parameter counts = cost_rev.json', [A_['params']['total'], A_['params']['unet'], A_['params']['sem_branch']], [cost['total'], cost['unet'], cost['sem_backbone']], 0, 'cost_rev.json')
    check_str('architecture label 49.0 M / 24.4 M', f"{cost['total'] / 1e6:.1f} / {cost['unet'] / 1e6:.1f}", '49.0 / 24.4', 'cost_rev.json')
    off = sum(1 for a_ in range(-20, 21) for b_ in range(-20, 21) if a_ * a_ + b_ * b_ <= 400)
    check('architecture window of radius 20 px', A_['growth_params']['offsets'], off, 0, 'src/e2e/model.py (R=10 in 448 units, size 896)')
    check_str('architecture tensor shapes', json.dumps([A_[k]['shape'] for k in ('enc0', 'enc1', 'enc2', 'enc3', 'enc4', 'd0', 'd1', 'd2', 'd3', 'dec', 'concept')]),
              json.dumps([[64, 448, 448], [64, 224, 224], [128, 112, 112], [256, 56, 56], [512, 28, 28], [256, 56, 56], [128, 112, 112], [64, 224, 224], [32, 448, 448], [16, 896, 896], [12, 224, 224]]), 'forward pass of the revision model')
    # ---------------- report
    bad = [r for r in RES if not r['ok']]
    (PLOT / 'check_report.json').write_text(json.dumps(RES, indent=1))
    lines = [f"{'OK  ' if r['ok'] else 'FAIL'} {r['name']}  [n={r['n']}" + (f", max|diff|={r['max_abs_diff']:.2e}" if r.get('max_abs_diff') is not None else '')
             + (f", got {r['got']!r} expected {r['expected']!r}" if 'got' in r else '') + f"]  <- {r['source']}" for r in RES]
    lines.append(f'{len(RES)} checks, {sum(r["n"] for r in RES)} values compared, {len(bad)} failed')
    (PLOT / 'check_report.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
