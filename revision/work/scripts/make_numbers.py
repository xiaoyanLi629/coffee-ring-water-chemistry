#!/usr/bin/env python
"""manuscript/e2e/numbers.tex: every result quoted in the text, regenerated from the result JSONs.
Inputs: results/analysis/{compare.json, e2e_analysis.json, infer_summary.json, model_cost_cuda.json},
        results/cv5/ablation_pooled.json, and the train+val runs e2e_v10tv* (read through compare_runs).
Values that do not come from the end-to-end runs (EDS reader, standalone SEM->EDS model, prototype-only
phase baseline, training time) are constants below, with their source.
usage: make_numbers.py"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compare_runs as CR

AN = ROOT / 'results/analysis'
C = json.loads((AN / 'compare.json').read_text())
E = json.loads((AN / 'e2e_analysis.json').read_text())
I = json.loads((AN / 'infer_summary.json').read_text())
K = json.loads((AN / 'model_cost_cuda.json').read_text())
A = json.loads((ROOT / 'results/cv5/ablation_pooled.json').read_text())
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']; SK = ['Na', 'Ca', 'Mg']
cv, se = C['cv5'], C['session']
M = {}   # name -> (value, comment)


def put(k, v, note=''): M[k] = (v, note)
def f2(x): return f'{x:.2f}'.replace('-', '$-$')
def f3(x): return f'{x:.3f}'.replace('-', '$-$')
def ci(d, flip=False):
    """'$+0.041$ [0.021, 0.066]' from {'delta', 'ci95'}; flip turns 'full minus X' into 'X minus full'"""
    s = -1 if flip else 1; lo, hi = sorted([s * d['ci95'][0], s * d['ci95'][1]])
    return f"${s * d['delta']:+.3f}$ [{f3(lo)}, {f3(hi)}]"


# ------------------------------------------------------------ final ensemble (7 runs)
a1 = E['A1']; put('RensAll', f3(a1['R2_mean']), '7-element mean R2, mean over 5 folds')
for s, k in zip(SALTS, SK): put(f'Rens{k}', f2(a1['R2_salt'][s]))
put('RensO', f2(a1['R2_el']['O']), 'O (mixed NaHCO3 + MgSO4)')
for i, L in enumerate('ABCDE'): put(f'Rfold{L}', f3(a1['R2_per_fold'][i]))
put('RensRecipe', f2(E['A3']['R2_recipe']), 'recipe level: mean of the 5 replicate droplets')
for n, w in [(1, 'One'), (2, 'Two'), (3, 'Three'), (5, 'Five')]: put(f'Rrecipe{w}', f3(E['A3']['R2_vs_n_droplets'][str(n)]))
put('HardAcc', f"{100 * E['A7']['accuracy']:.0f}\\%"); put('HardWithinOne', f"{100 * E['A7']['within_one_class']:.0f}\\%")
put('HardMAE', f"{E['A7']['MAE_mgL']:.0f}", 'hardness MAE in mg/L as CaCO3')
put('BiasMgTop', f2(-E['A2']['MgSO4']['2.0']['bias']), 'ensemble under-estimation at MgSO4 = 2 mM')
put('BiasCaTop', f2(-E['A2']['CaCl2']['2.0']['bias']), 'ensemble under-estimation at CaCl2 = 2 mM')
put('BiasMgLow', f2(E['A2']['MgSO4']['0.25']['bias']), 'ensemble over-estimation at MgSO4 = 0.25 mM')

# ------------------------------------------------------------ single models (train-only, val-selected)
s = cv['full model (single, e2e_v10)']
put('NsingleSeeds', str(s['n_seeds'])); put('RsingleLo', f3(min(s['fold_seed']))); put('RsingleHi', f3(max(s['fold_seed'])))
put('RsingleMean', f3(s['fold']))
for x, k in zip(SALTS, SK): put(f'Rsingle{k}', f2(s['fold_salt'][x]))
put('RsinglePooled', f3(s['pooled']), 'pooled over all 625 out-of-fold droplets')
for x, k in zip(SALTS, SK): put(f'RsinglePooled{k}', f2(s['pooled_salt'][x]))
tv = [CR.scores(CR.load(r))['fold'] for r in CR.seeds('e2e_v10tv')]
put('RtvLo', f3(min(tv)), f'train+val, 40 epochs, {len(tv)} seeds'); put('RtvHi', f3(max(tv))); put('RtvMean', f3(np.mean(tv)))

# ------------------------------------------------------------ references (not end-to-end runs; unchanged by the reruns)
put('Rreader', '0.833', 'reader trained on TRUE EDS maps, no SEM (results/cv5/reader_*, docs/experiments.md)')
put('RreaderNa', '0.87'); put('RreaderCa', '0.78'); put('RreaderMg', '0.85')
st = cv['staged pipeline (U-Net maps -> regressor)']
put('RseqSingle', f3(st['fold']), 'staged pipeline, 3-seed single mean')
for x, k in zip(SALTS, SK): put(f'RseqSingle{k}', f2(st['fold_salt'][x]))
put('RseqEns', '0.689', 'staged pipeline, 3-seed ensemble (compare_runs prints it)')
put('DSeq', ci(st['full_minus_this']), 'full single minus staged, bootstrap over recipes')

# ------------------------------------------------------------ SEM-only baselines, recipe-grouped CV
for tag, key in [('ResNet', 'resnet50'), ('ConvNeXt', 'convnext_tiny'), ('EffNet', 'tf_efficientnetv2_s'), ('ViT', 'vit_small_patch16_224'), ('Swin', 'swin_tiny_patch4_window7_224')]:
    b = cv[f'SEM-only {key}']; put(f'Rb{tag}', f3(b['fold']))
    for x, k in zip(SALTS, SK): put(f'Rb{tag}{k}', f2(b['fold_salt'][x]))
    put(f'D{tag}', ci(b['full_minus_this']), 'full single minus baseline')

# ------------------------------------------------------------ session-held-out (pooled over held-out droplets)
put('SessN', '379')
for tag, key in [('Full', 'full model'), ('Conc', 'conc. loss only'), ('NoCry', 'no crystal branch'), ('ConvNeXt', 'SEM-only convnext_tiny'),
                 ('EffNet', 'SEM-only tf_efficientnetv2_s'), ('ResNet', 'SEM-only resnet50')]:
    g = se[f'{key} (session held out)']; put(f'Sess{tag}', f3(g['pooled']))
    for x, k in zip(SALTS, SK): put(f'Sess{tag}{k}', f2(g['pooled_salt'][x]))
for tag, key in [('ConvNeXt', 'convnext_tiny'), ('EffNet', 'tf_efficientnetv2_s'), ('ResNet', 'resnet50'), ('Conc', 'conconly'), ('NoCry', 'nocrystal')]:
    put(f'SessD{tag}', ci(se[f'full_minus_{key}_pooled']), 'full minus X, session split')
put('SessGainBest', f"{se['full_minus_convnext_tiny_pooled']['delta']:.2f}", 'rounded gain over the best SEM-only baseline')
put('SessGainConc', f"{se['full_minus_conconly_pooled']['delta']:.2f}")
put('SessGainInit', f"{se['full_minus_noinit_pooled']['delta']:.2f}", 'rounded gain of the EDS-pretrained init')
put('SessGainSteps', f"{se['full_minus_conconly_init_pooled']['delta']:.2f}", 'rounded gain of the step losses (init kept)')
two = E['A6']['two_table_days']
for d, w in [('2021-08-16', 'Sixteen'), ('2021-08-19', 'Nineteen'), ('2021-08-23', 'Twentythree')]: put(f'SpearAug{w}', f2(two[d]['spearman_NaHCO3']))
for mode in ['SEI', 'BEC']:
    for x, k in zip(SALTS, ['na', 'ca', 'mg']): put(f'Mode{mode}{k}', f2(E['A6']['by_mode'][mode]['R2_salt'][x]))

# ------------------------------------------------------------ intermediate steps (single model, mean over seeds)
v = A['v5']; m = lambda g, k: A[g][k][0]
put('DropIoU', f2(m('v5', 'drop_iou'))); put('MapRwhole', f3(m('v5', 'map_r_s4')), 'per-image Pearson, sigma 4')
put('MapRin', f2(m('v5', 'map_r_in4'))); put('MapRraw', '0.440', 'per-image Pearson, sigma 0 (map evaluation, unchanged)')
put('MapRstand', '0.876', 'standalone SEM->EDS model, sigma 4')
put('SeedP', f2(m('v5', 'seed_P'))); put('SeedR', f2(m('v5', 'seed_R')))
put('CellP', f2(m('cellpose', 'seed_P'))); put('CellR', f2(m('cellpose', 'seed_R')))
put('AreaR', f2(m('v5', 'area_r'))); put('IoUgrown', f2(m('v5', 'iou_grown'))); put('IoUdisk', f2(m('fixeddisk', 'iou_grown')))
put('CompRgrown', f2(m('v5', 'comp_r_grown'))); put('CompRdisk', f2(m('fixeddisk', 'comp_r_grown')))
put('PhaseBacc', f2(m('v5', 'phase_bacc'))); put('PhaseProto', '0.65', 'nearest-prototype baseline (crystal_3c eval)')

# ------------------------------------------------------------ ablations (mean over seeds of the 5-fold mean)
put('AblFull', f3(m('v5', 'R2'))); put('AblFullMg', f3(m('v5', 'R2_MgSO4')))
for tag, g, extra in [('Conc', 'conconly', ['IoU', 'MapR', 'SeedP', 'Area', 'Phase']), ('NoMap', 'nomap', ['IoU', 'MapR', 'SeedP', 'Area', 'Phase']),
                      ('NoCry', 'nocrystal', ['MapR', 'SeedP']), ('Disk', 'fixeddisk', ['MapR', 'SeedP', 'Area', 'Phase']),
                      ('Cell', 'cellpose', ['MapR', 'SeedP', 'Area']), ('NoRad', 'noradial', ['MapR', 'Area', 'Phase'])]:
    put(f'Abl{tag}', f3(m(g, 'R2'))); put(f'Abl{tag}Mg', f3(m(g, 'R2_MgSO4')))
    src = dict(IoU=('drop_iou', f2), MapR=('map_r_s4', f2 if tag in ('Conc', 'NoMap') else f3), SeedP=('seed_P', f2), Area=('area_r', f2), Phase=('phase_bacc', f2))
    for e in extra: k, fm = src[e]; put(f'Abl{tag}{e}', fm(m(g, k)))
    put(f'Abl{tag}D', ci(A[g]['delta_vs_v5']), 'X minus full')
M['AblNoMapR'] = M.pop('AblNoMapMapR')
put('AblNoMapInitMapR', f2(m('nomap_init', 'map_r_s4')), 'map r without the map loss, init kept')   # the text calls the no-map-loss map correlation \AblNoMapR
put('AblDropConc', f3(-A['conconly']['delta_vs_v5']['delta']), 'full minus concentration-only')

# ------------------------------------------------------------ concept intervention and interpretation (single model)
iv = I['intervention_R2_salt']
for tag, key in [('', 'conc'), ('Swap', 'conc_swap_maps'), ('True', 'conc_true_maps')]:
    for x, k in zip(iv[key], SK): put(f'Int{tag}{k}', f2(x))
put('IntTrueMgSMg', f2(iv['conc_true_MgS'][2]), 'only true Mg and S maps substituted')
for e in ['Ca', 'S', 'Cl', 'O', 'Na', 'Mg', 'C']: put(f'Rad{e}', f2(I['radial_median_r'][e]))
ps = I['phase_salt_spearman']
put('PhaseGypCa', f2(ps['gypsum']['CaCl2'])); put('PhaseHalNa', f2(ps['halite']['NaHCO3'])); put('PhaseGypNa', f2(ps['gypsum']['NaHCO3']))
for j, nm in enumerate(['Gyp', 'Hal', 'Other']): put(f'Att{nm}', f"{100 * I['attention_by_phase'][j]:.0f}\\%")

# ------------------------------------------------------------ cost
e = K['e2e']
put('ParamsM', f"{e['params_M']:.1f}"); put('ParamsUnet', f"{e['params_unet_M']:.1f}"); put('ParamsSem', f"{e['params_sem_branch_M']:.1f}")
put('InferMs', f"{1000 * e['sec_per_image']:.0f}", f"ms per image, single model, {K['gpu']}")
put('InferEnsS', f"{e['ensemble7_sec_per_image']:.2f}", 's per image, 7-run ensemble')
put('TrainMin', '25', 'min per fold, one RTX 5090, 60 epochs (training logs)'); put('EpochSec', '24')

txt = ['% generated by scripts/make_numbers.py -- do not edit', '\\providecommand{\\pend}[1]{\\textcolor{red}{[#1]}}']
txt += [f'\\newcommand{{\\{k}}}{{{v}}}' + (f'   % {n}' if n else '') for k, (v, n) in M.items()]
(ROOT / 'manuscript/e2e/numbers.tex').write_text('\n'.join(txt) + '\n'); print('\n'.join(txt))
