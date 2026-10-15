#!/usr/bin/env python
"""LaTeX tables for manuscript/e2e from the result files (no number is typed by hand).

Reads results/analysis/tables.json, results/analysis/compare.json and results/cv5/ablation_pooled.json and writes
manuscript/e2e/tab_main.tex (recipe-grouped CV, single models), tab_session.tex (imaging days held out) and
tab_ablation.tex (all ablations with per-step metrics).
"""
import json

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; AN = ROOT / 'results/analysis'; MS = ROOT / 'manuscript/e2e'
T = json.loads((AN / 'tables.json').read_text()); C = json.loads((AN / 'compare.json').read_text())
A = json.loads((ROOT / 'results/cv5/ablation_pooled.json').read_text())
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']
# table label -> (paper name, compare.json net key)
BASE = [('ConvNeXt-T', 'convnext_tiny'), ('EfficientNetV2-S', 'tf_efficientnetv2_s'), ('Swin-T', 'swin_tiny_patch4_window7_224'),
        ('DINOv2 ViT-S/14 (lr 3e-5)', 'vit_small_patch14_dinov2'), ('ConvNeXt-S', 'convnext_small'), ('ViT-S/16 (lr 3e-5)', 'vit_small_patch16_224'),
        ('DenseNet-121', 'densenet121'), ('RegNetY-3.2GF', 'regnety_032'), ('ResNet-101', 'resnet101'), ('EfficientNet-B4', 'efficientnet_b4'),
        ('ResNet-50', 'resnet50')]
PAPER = {'DINOv2 ViT-S/14 (lr 3e-5)': 'DINOv2 ViT-S/14$^\\ddagger$', 'ViT-S/16 (lr 3e-5)': 'ViT-S/16$^\\ddagger$'}


def f3(x): return f'{x:.3f}'
def f2(x): return f'{x:.2f}'
def neg(s): return s.replace('-0.00 ', '0.00 ').replace('-', '$-$') if s.strip() != '-0.00' else '0.00'
def ci(d): return neg(f"{d['delta']:+.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]") if d else '--'
def sig(d): return d and (d['ci95'][0] > 0 or d['ci95'][1] < 0)


def flip(d):   # compare.json stores full - this; tables show this - full
    return None if not d else dict(delta=-d['delta'], ci95=[-d['ci95'][1], -d['ci95'][0]])


def main_table():
    cv = T['cv5']; cc = C['cv5']; rows = []
    def row(name, m, d=None, bold=False):
        rng = f"{min(m['R2_seeds']):.3f}--{max(m['R2_seeds']):.3f}" if m.get('R2_seeds') else '--'
        cells = [name, str(m['n_seeds']), f3(m['R2']), rng, ci(d) if d else '--'] + [f2(m['R2_salt'][s]) for s in SALTS] + \
                [f2(sum(m['MAE_salt'].values()) / 3), f"{100 * m['hardness_acc']:.0f}", f3(m['R2_seed_ensemble']) if 'R2_seed_ensemble' in m and m['n_seeds'] > 1 else '--',
                 f"{m['params_M']:.0f}" if m.get('params_M') else '--', f"{m['ms_per_image']:.0f}" if m.get('ms_per_image') else '--']
        if bold: cells[2] = '\\textbf{' + cells[2] + '}'
        return ' & '.join(cells) + '\\\\'
    rows.append('\\multicolumn{13}{@{}l}{\\emph{SEM-only regressors (ImageNet-pretrained backbones)}}\\\\')
    for lab, key in sorted([b for b in BASE if b[0] in cv], key=lambda b: -cv[b[0]]['R2']):
        rows.append(row(PAPER.get(lab, lab), cv[lab], flip(cc.get(f'SEM-only {key}', {}).get('full_minus_this'))))
    rows.append('\\midrule\n\\multicolumn{13}{@{}l}{\\emph{EDS-supervised during training (SEM only at test time)}}\\\\')
    st = cc.get('staged pipeline (U-Net maps -> regressor)', {})
    rows.append(row('Staged U-Net $\\to$ regressor', cv['Staged pipeline (maps -> regressor)'], flip(st.get('full_minus_this'))))
    rows.append(row('\\textbf{Ours, single model}', cv['Ours (full model)'], None, bold=True))
    body = '\n'.join(rows)
    hdr = 'Model & seeds & \\Rsq{} & seed range & $\\Delta$\\Rsq{} vs ours [95\\% CI] & \\nahco{} & \\cacl{} & \\mgso{} & MAE (mM) & hard.\\ \\% & seed-ens.\\ \\Rsq{} & params (M) & ms/img\\\\'
    return '\\begin{tabular}{@{}lccccccccrcrr@{}}\n\\toprule\n' + hdr + '\n\\midrule\n' + body + '\n\\bottomrule\n\\end{tabular}\n'


def session_table():
    se = T['session']; cs = C['session']; rows = []
    def row(name, m, d, bold=False):
        cells = [name, str(m['n_seeds']), f3(m['R2']), ci(d) if d else '--'] + [f2(m['R2_salt'][s]) for s in SALTS] + [f2(sum(m['MAE_salt'].values()) / 3)]
        if bold: cells[2] = '\\textbf{' + cells[2] + '}'
        return ' & '.join(cells) + '\\\\'
    rows.append('\\multicolumn{8}{@{}l}{\\emph{SEM-only regressors}}\\\\')
    order = sorted([(lab, k) for lab, k in BASE if lab in se], key=lambda t: -se[t[0]]['R2'])
    for lab, key in order: rows.append(row(PAPER.get(lab, lab), se[lab], flip(cs.get(f'full_minus_{key}_pooled'))))
    rows.append('\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Ours and controls (same architecture)}}\\\\')
    for lab, key, name in [('Ours, no EDS-pretrained init', 'noinit', 'No EDS-pretrained init'), ('Ours, step losses off, no init', 'conconly', 'Step losses off, no init'),
                           ('Ours, step losses off (init kept)', 'conconly_init', 'Step losses off, init kept'), ('Ours, no SEM branch', 'nosem', 'No SEM branch'),
                           ('Ours, no crystal branch', 'nocrystal', 'No crystal branch')]:
        if lab in se: rows.append(row(name, se[lab], flip(cs.get(f'full_minus_{key}_pooled'))))
    rows.append(row('\\textbf{Ours, full model}', se['Ours (full model)'], None, bold=True))
    hdr = 'Model & seeds & \\Rsq{} (pooled) & $\\Delta$\\Rsq{} vs ours [95\\% CI] & \\nahco{} & \\cacl{} & \\mgso{} & MAE (mM)\\\\'
    return '\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n' + hdr + '\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n'


GROUPS = [('EDS supervision', [('noinit', 'No EDS init'), ('conconly_init', 'No step losses'),
                                                            ('conconly', 'No step losses, no init'), ('nomap_init', 'No map loss'), ('nomap', 'No map loss, no init')]),
          ('Concentration head', [('nosem', 'No SEM branch'), ('nostats', 'No ring statistics'), ('noconcept', 'No concept CNN'),
                                  ('meanpool', 'Mean pooling')]),
          ('Crystal branch', [('nocrystal', 'No crystal branch'), ('fixeddisk', 'Fixed disks'), ('iters1', 'One growth round'),
                              ('cellpose', 'Cellpose seeds'), ('noradial', 'No radial prior')])]


def ablation_table():
    def v(g, k, fmt=f2):
        x = A[g].get(k); x = x[0] if isinstance(x, list) else x
        return '--' if x is None or (isinstance(x, float) and not np.isfinite(x)) else neg(fmt(x))
    cols = ['R2_NaHCO3', 'R2_CaCl2', 'R2_MgSO4', 'drop_iou', 'map_r_s4', 'map_r_in4', 'seed_P', 'seed_R', 'iou_grown', 'area_r', 'comp_r_grown', 'phase_bacc']
    def row(g, name):
        d = A[g].get('delta_vs_v5'); dd = ci(d) if d else '--'
        if d and sig(d): dd = '\\textbf{' + dd + '}'
        return ' & '.join([name, v(g, 'R2', f3), dd] + [v(g, k) for k in cols]) + '\\\\'
    nc = 3 + len(cols)
    rows = [row('v5', '\\textbf{Full model}')]
    for title, items in GROUPS:
        rows.append('\\midrule\n\\multicolumn{%d}{@{}l}{\\emph{%s}}\\\\' % (nc, title))
        rows += [row(g, n) for g, n in items if g in A]
    top = (' & \\multicolumn{2}{c}{Mean \\Rsq{}} & \\multicolumn{3}{c}{\\Rsq{} per salt} & 1 Droplet & \\multicolumn{2}{c}{2 Maps ($r_{\\sigma4}$)}'
           ' & \\multicolumn{2}{c}{3a Seeds} & \\multicolumn{3}{c}{3b Regions} & 3c Phase\\\\\n'
           '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-14}\\cmidrule(l){15-15}\n')
    hdr = ('Setting & value & $\\Delta$ [95\\% CI] & \\nahco{} & \\cacl{} & \\mgso{} & IoU & image & inside & prec. & rec.'
           ' & IoU & area $r$ & comp.\\ $r$ & bal.\\ acc.\\\\')
    return ('\\begin{tabular}{@{}l' + 'c' * (nc - 1) + '@{}}\n\\toprule\n' + top + hdr + '\n\\midrule\n' + '\n'.join(rows)
            + '\n\\bottomrule\n\\end{tabular}\n')


if __name__ == '__main__':
    for name, fn in [('tab_main', main_table), ('tab_session', session_table), ('tab_ablation', ablation_table)]:
        (MS / f'{name}.tex').write_text(f'% generated by scripts/make_paper_tables.py -- do not edit\n' + fn()); print(f'wrote {name}.tex')


def numbers():
    """numbers_auto.tex: macros for the second-round results (ablation controls, eleven baselines, ensembles, conformal)."""
    cv, se, cs = T['cv5'], T['session'], C['session']; M = {}
    d = ci
    for g, key in [('noinit', 'NoInit'), ('conconly_init', 'ConcInit'), ('nomap_init', 'NoMapInit'), ('nosem', 'NoSem'), ('nostats', 'NoStats'),
 ('noconcept', 'NoConcept'), ('meanpool', 'MeanPool'), ('iters1', 'Iters')]:
        a = A[g]; M[f'Abl{key}'] = f"{a['R2'][0]:.3f}"; M[f'Abl{key}D'] = d(a['delta_vs_v5'])
    for k, m in [('IoU', 'drop_iou'), ('Phase', 'phase_bacc'), ('SeedP', 'seed_P'), ('Area', 'area_r'), ('MapR', 'map_r_s4')]:
        M[f'AblConcInit{k}'] = neg(f"{A['conconly_init'][m][0]:.2f}")
    M['AblNoInitMapR'] = f"{A['noinit']['map_r_s4'][0]:.2f}"; M['AblNoInitMapRin'] = f"{A['noinit']['map_r_in4'][0]:.2f}"
    M['RbDino'] = f"{cv['DINOv2 ViT-S/14 (lr 3e-5)']['R2']:.3f}"; M['RbConvNeXtS'] = f"{cv['ConvNeXt-S']['R2']:.3f}"; M['RbViTlr'] = f"{cv['ViT-S/16 (lr 3e-5)']['R2']:.3f}"
    M['RsingleEns'] = f"{cv['Ours (full model)']['R2_seed_ensemble']:.3f}"
    for lab, key in [('EfficientNetV2-S, train+val', 'EffNet'), ('ConvNeXt-T, train+val', 'ConvNeXt')]:
        M[f'Rtv{key}'] = f"{cv[lab]['R2']:.3f}"; M[f'RtvEns{key}'] = f"{cv[lab]['R2_seed_ensemble']:.3f}"
    bl = [lab for lab, _ in BASE if lab in cv]
    pm = [cv[l]['params_M'] for l in bl if cv[l].get('params_M')]; ms = [cv[l]['ms_per_image'] for l in bl if cv[l].get('ms_per_image')]
    M['BaseParams'] = f'{min(pm):.0f}--{max(pm):.0f}'; M['BaseMs'] = f'{min(ms):.0f}--{max(ms):.0f}'
    sb = {lab: se[lab]['R2'] for lab, _ in BASE if lab in se}; M['SessBaseLo'] = f'{min(sb.values()):.3f}'
    M['SessBaseHi'] = f"{sorted(sb.values())[-2]:.3f}"
    dd = {key: flip(cs[f'full_minus_{key}_pooled']) for lab, key in BASE if f'full_minus_{key}_pooled' in cs}
    lo = min(-x['delta'] for x in dd.values()); hi = max(-x['delta'] for x in dd.values())
    M['SessDRange'] = f'{lo:.2f} to {hi:.2f}'; worst = max(dd, key=lambda k: -dd[k]['delta'])
    M['SessDWorst'] = d(cs[f'full_minus_{worst}_pooled']); M['SessNsig'] = str(sum(x['ci95'][1] < 0 for x in dd.values()))
    for lab, key, mk in [('Ours, step losses off (init kept)', 'conconly_init', 'ConcInit'), ('Ours, no EDS-pretrained init', 'noinit', 'NoInit'), ('Ours, no SEM branch', 'nosem', 'NoSem')]:
        M[f'Sess{mk}'] = f"{se[lab]['R2']:.3f}"; M[f'SessD{mk}'] = d(cs[f'full_minus_{key}_pooled']); M[f'Sess{mk}Seeds'] = str(se[lab]['n_seeds'])
    cf = json.loads((AN / 'conformal.json').read_text())['droplet']['90']
    M['ConfNa'], M['ConfCa'], M['ConfMg'] = [f"{cf['width_mM'][s] / 2:.2f}" for s in SALTS]
    cov = list(cf['coverage'].values()); M['ConfCov'] = f'{min(cov):.2f}--{max(cov):.2f}'
    M['NRound'] = str(sum(v['round'] for v in json.loads((AN / 'droplet_shape.json').read_text()).values()))
    old = ROOT / 'results/analysis/dino_lr2e4.json'
    if old.exists(): M['RbDinoHighLR'] = json.loads(old.read_text())['R2']
    txt = '% generated by scripts/make_paper_tables.py -- do not edit\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items())
    (MS / 'numbers_auto.tex').write_text(txt); print(txt)


if __name__ == '__main__':
    numbers()
