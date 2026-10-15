#!/usr/bin/env python
"""Comparison tables with several metrics for every model group, under both protocols.

For each group (seed runs found automatically): fold-mean R2, per-salt R2, MAE and RMSE per salt (mM),
hardness-class accuracy, the R2 of the seed ensemble (mean prediction of the group's seeds; a fair comparison with
our 7-run ensemble), parameters and inference time.
The two ViT baselines use lr 3e-5 (base_lr3e5_*); at the CNN learning rate 2e-4 they overfit (DINOv2 val R2 peaked at 0.41). Session split: pooled R2, per-salt R2 and MAE.
Writes results/analysis/tables.json, tables.md and tables.tex.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / 'results/cv5'; OUT = ROOT / 'results/analysis'
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']
GROUPS_CV = [('Ours (full model)', 'e2e_v10'), ('Ours, no crystal branch', 'abl10_nocrystal'), ('Ours, step losses off, no init', 'abl10_conconly'),
             ('Ours, step losses off (init kept)', 'abl10_conconly_init'), ('Ours, no EDS-pretrained init', 'abl10_noinit'), ('Ours, no SEM branch', 'abl10_nosem'),
             ('Staged pipeline (maps -> regressor)', 'step3_unet_pc448_reg'), ('ConvNeXt-T, train+val', 'base_tv_convnext_tiny'), ('EfficientNetV2-S, train+val', 'base_tv_tf_efficientnetv2_s'),
             ('ResNet-50', 'base_resnet50'), ('ResNet-101', 'base_resnet101'), ('DenseNet-121', 'base_densenet121'), ('RegNetY-3.2GF', 'base_regnety_032'),
             ('EfficientNet-B4', 'base_efficientnet_b4'), ('EfficientNetV2-S', 'base_tf_efficientnetv2_s'), ('ConvNeXt-T', 'base_convnext_tiny'),
             ('ConvNeXt-S', 'base_convnext_small'), ('ViT-S/16 (lr 3e-5)', 'base_lr3e5_vit_small_patch16_224'), ('DINOv2 ViT-S/14 (lr 3e-5)', 'base_lr3e5_vit_small_patch14_dinov2'),
             ('Swin-T', 'base_swin_tiny_patch4_window7_224')]
GROUPS_SESS = [('Ours (full model)', 'sess_v10'), ('Ours, no crystal branch', 'sess10_nocrystal'), ('Ours, step losses off, no init', 'sess10_conconly'),
               ('Ours, step losses off (init kept)', 'sess10_conconly_init'), ('Ours, no EDS-pretrained init', 'sess10_noinit'), ('Ours, no SEM branch', 'sess10_nosem'),
               ('ResNet-50', 'base_sess_resnet50'), ('ResNet-101', 'base_sess_resnet101'), ('DenseNet-121', 'base_sess_densenet121'),
               ('RegNetY-3.2GF', 'base_sess_regnety_032'), ('EfficientNet-B4', 'base_sess_efficientnet_b4'), ('EfficientNetV2-S', 'base_sess_tf_efficientnetv2_s'),
               ('ConvNeXt-T', 'base_sess_convnext_tiny'), ('ConvNeXt-S', 'base_sess_convnext_small'), ('ViT-S/16 (lr 3e-5)', 'base_sess_lr3e5_vit_small_patch16_224'),
               ('DINOv2 ViT-S/14 (lr 3e-5)', 'base_sess_lr3e5_vit_small_patch14_dinov2'), ('Swin-T', 'base_sess_swin_tiny_patch4_window7_224')]
ENS = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']
COST_KEY = {k: 'e2e' for k in ['e2e_v10', 'sess_v10', 'abl10_nocrystal', 'abl10_conconly', 'abl10_conconly_init', 'abl10_noinit', 'abl10_nosem', 'sess10_nocrystal', 'sess10_conconly', 'sess10_conconly_init', 'sess10_noinit', 'sess10_nosem']}
COST_KEY.update({'base_tv_convnext_tiny': 'convnext_tiny', 'base_tv_tf_efficientnetv2_s': 'tf_efficientnetv2_s'})
COST_KEY.update({'base_lr3e5_vit_small_patch16_224': 'vit_small_patch16_224', 'base_lr3e5_vit_small_patch14_dinov2': 'vit_small_patch14_dinov2'})


def to_salts(y):
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def hard_class(y):
    h = 100.09 * (y[:, 1] + y[:, 3]); return np.digitize(h, [60, 120, 180])


def load(run):
    out = []
    for f in range(5):
        p = R / run / f'fold{f}' / 'pred_test.npz'
        if not p.exists(): return None
        z = np.load(p); o = np.argsort(z['sample_ids']); P = z['pred_point'] if 'pred_point' in z else z['pred']
        out.append((P[o], z['target'][o], z['sample_ids'][o]))
    return out


def seeds(prefix):
    runs = sorted({p.parent.parent.name for p in R.glob(f'{prefix}*/fold0/pred_test.npz')})
    return [r for r in runs if re.fullmatch(re.escape(prefix) + r'(_s\d+)?', r) and load(r)]


def metrics(runs, pooled=False):
    """mean over seeds of per-run metrics; plus the seed-ensemble R2."""
    L = [load(r) for r in runs]; M = []
    for run in L:
        P = np.concatenate([x[0] for x in run]); Y = np.concatenate([x[1] for x in run]); Ps, Ys = to_salts(P), to_salts(Y)
        fr2 = np.mean([r2(x[0], x[1]) for x in run], 0); fs = np.mean([r2(to_salts(x[0]), to_salts(x[1])) for x in run], 0)
        M.append(dict(R2=float(r2(P, Y).mean()) if pooled else float(fr2.mean()), salt=(r2(Ps, Ys) if pooled else fs).tolist(),
                      MAE=np.abs(Ps - Ys).mean(0).tolist(), RMSE=float(np.sqrt(((P - Y) ** 2).mean())), hard=float((hard_class(P) == hard_class(Y)).mean())))
    Pe = [np.mean([run[f][0] for run in L], 0) for f in range(5)]; Ye = [L[0][f][1] for f in range(5)]
    ens = float(r2(np.concatenate(Pe), np.concatenate(Ye)).mean()) if pooled else float(np.mean([r2(p, y) for p, y in zip(Pe, Ye)], 0).mean())
    g = lambda k: float(np.mean([m[k] for m in M])); gl = lambda k: np.mean([m[k] for m in M], 0).tolist()
    return dict(n_seeds=len(runs), R2=g('R2'), R2_seeds=[round(m['R2'], 4) for m in M], R2_salt=dict(zip(SALTS, gl('salt'))), MAE_salt=dict(zip(SALTS, gl('MAE'))),
                RMSE_el=g('RMSE'), hardness_acc=g('hard'), R2_seed_ensemble=ens)


def main():
    cost = json.loads((OUT / 'model_cost_cuda.json').read_text()) if (OUT / 'model_cost_cuda.json').exists() else {}
    T = {'cv5': {}, 'session': {}}
    for name, pre in GROUPS_CV:
        rs = seeds(pre)
        if not rs: continue
        m = metrics(rs); ck = COST_KEY.get(pre, pre.replace('base_', ''))
        if ck in cost: m['params_M'] = cost[ck]['params_M']; m['ms_per_image'] = 1000 * cost[ck]['sec_per_image']
        T['cv5'][name] = m
    e = metrics(ENS); T['cv5']['Ours, 7-run ensemble'] = dict(n_seeds=7, R2=e['R2_seed_ensemble'], R2_salt=None, params_M=7 * cost['e2e']['params_M'] if cost else None,
                                                             ms_per_image=7000 * cost['e2e']['sec_per_image'] if cost else None)
    Pe = [np.mean([load(r)[f][0] for r in ENS], 0) for f in range(5)]; Ye = [load(ENS[0])[f][1] for f in range(5)]
    P, Y = np.concatenate(Pe), np.concatenate(Ye); Ps, Ys = to_salts(P), to_salts(Y)
    T['cv5']['Ours, 7-run ensemble'].update(R2_salt=dict(zip(SALTS, np.mean([r2(to_salts(p), to_salts(y)) for p, y in zip(Pe, Ye)], 0).tolist())),
                                            MAE_salt=dict(zip(SALTS, np.abs(Ps - Ys).mean(0).tolist())), RMSE_el=float(np.sqrt(((P - Y) ** 2).mean())),
                                            hardness_acc=float((hard_class(P) == hard_class(Y)).mean()))
    for name, pre in GROUPS_SESS:
        rs = seeds(pre)
        if rs: T['session'][name] = metrics(rs, pooled=True)
    (OUT / 'tables.json').write_text(json.dumps(T, indent=1))
    # markdown + latex
    def row(name, m, sess=False):
        s = m.get('R2_salt') or {}; a = m.get('MAE_salt') or {}
        cells = [name, str(m['n_seeds']), f"{m['R2']:.3f}"] + [f"{s.get(k, float('nan')):.2f}" for k in SALTS] + [f"{a.get(k, float('nan')):.2f}" for k in SALTS]
        if not sess: cells += [f"{m['RMSE_el']:.2f}" if 'RMSE_el' in m else '-', f"{100 * m['hardness_acc']:.0f}" if 'hardness_acc' in m else '-',
                               f"{m['R2_seed_ensemble']:.3f}" if 'R2_seed_ensemble' in m else '-',
                               f"{m['params_M']:.0f}" if m.get('params_M') else '-', f"{m['ms_per_image']:.0f}" if m.get('ms_per_image') else '-']
        return cells
    hdr = ['Model', 'seeds', 'R2', 'R2 NaHCO3', 'R2 CaCl2', 'R2 MgSO4', 'MAE NaHCO3', 'MAE CaCl2', 'MAE MgSO4', 'RMSE (7 el.)', 'hardness acc %', 'R2 seed-ens.', 'params M', 'ms/img']
    md = ['## Recipe-grouped 5-fold CV (test folds; MAE in mM)', '| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)]
    tex = ['% recipe-grouped CV', '\\begin{tabular}{l' + 'r' * (len(hdr) - 1) + '}', '\\toprule', ' & '.join(hdr).replace('%', '\\%').replace('R2', '$R^2$') + '\\\\', '\\midrule']
    for name, m in T['cv5'].items():
        c = row(name, m); md.append('| ' + ' | '.join(c) + ' |'); tex.append(' & '.join(c) + '\\\\')
    tex += ['\\bottomrule', '\\end{tabular}', '', '% session held out']
    hdr2 = ['Model', 'seeds', 'R2 (pooled)', 'R2 NaHCO3', 'R2 CaCl2', 'R2 MgSO4', 'MAE NaHCO3', 'MAE CaCl2', 'MAE MgSO4']
    md += ['', '## Session-held-out (whole imaging days held out; pooled over held-out droplets)', '| ' + ' | '.join(hdr2) + ' |', '|' + '---|' * len(hdr2)]
    tex += ['\\begin{tabular}{l' + 'r' * (len(hdr2) - 1) + '}', '\\toprule', ' & '.join(hdr2).replace('R2', '$R^2$') + '\\\\', '\\midrule']
    for name, m in T['session'].items():
        c = row(name, m, True); md.append('| ' + ' | '.join(c) + ' |'); tex.append(' & '.join(c) + '\\\\')
    tex += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'tables.md').write_text('\n'.join(md) + '\n'); (OUT / 'tables.tex').write_text('\n'.join(tex) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
