#!/usr/bin/env python
"""Example droplets of the image figures, chosen with the rules of the first submission applied to the revision runs.

  round          circularity >= 0.85 and aspect >= 0.92 of the training droplet mask (scripts/droplet_shape.py),
                 here on the corrected masks of the revision (e2e_targets_v2)
  good/typical/  per fold, among the round test droplets: lowest / median / highest error of the 7-run ensemble
  poor           (mean over the 7 elements of |prediction - recipe| / SD of the fold's test targets;
                 scripts/e2e_infer_all.py); per kind, the roundest (circularity x aspect) of the five folds
                 (scripts/make_figures.py)
  fig_data grid  per recipe the roundest replicate that is large enough and inside the frame
                 (scripts/make_figures_extra.py)
  fig_intro      the droplet of the first submission, kept only if it is still round and well predicted

The same code is first run on the first-submission inputs and must reproduce the first-submission choices.
Writes img_data/selection.json.
"""
import json
from pathlib import Path

import numpy as np

import img_common as C


def pick_examples(err_by_fold, shape):
    """-> (per-fold candidates {sid: (kind, fold)}, gallery choice {kind: sid})"""
    cand = {}
    for f, E in enumerate(err_by_fold):
        errs = dict(E)
        rnd = {k: v for k, v in errs.items() if shape.get(k, {}).get('round', True)}
        if len(rnd) >= 3: errs = rnd
        order = sorted(errs, key=errs.get)
        for sid, kind in {order[0]: 'good', order[len(order) // 2]: 'typical', order[-1]: 'poor'}.items():
            cand[sid] = (kind, f)
    return cand


def gallery_pick(cand, shape):
    rnd = lambda s: shape[s]['circ'] * shape[s]['aspect']
    pick = {}
    for s in sorted(cand):
        k = cand[s][0]
        if shape[s]['round'] and (k not in pick or rnd(s) > rnd(pick[k])): pick[k] = s
    return {k: pick[k] for k in ('good', 'typical', 'poor') if k in pick}


def errors(runs, root):
    out = []
    for f in range(5):
        P = []
        for r in runs:
            z = np.load(root / r / f'fold{f}' / 'pred_test.npz'); o = np.argsort(z['sample_ids'])
            P.append(z['pred'][o]); ids = z['sample_ids'][o]; Y = z['target'][o]
        P = np.mean(P, 0); e = (np.abs(P - Y) / Y.std(0)).mean(1)
        out.append(dict(zip([str(i) for i in ids], [float(v) for v in e])))
    return out


def main():
    S = C.samples(); sids = [r['sid'] for r in S]
    res = {}
    # ---------------- reproduction on the first-submission inputs
    old_shape = json.loads((C.OLD_AN / 'droplet_shape.json').read_text())
    old_ens = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']
    old_c = pick_examples(errors(old_ens, C.ROOT / 'results/cv5'), old_shape)
    files = {p.stem: str(np.load(p)['kind']) for p in sorted((C.OLD_AN / 'examples').glob('*.npz'))}
    old_gal = gallery_pick({s: (k, 0) for s, k in files.items()}, old_shape)
    res['first_submission'] = dict(
        n_round=sum(v['round'] for v in old_shape.values()),
        candidates_from_code={s: k for s, (k, f) in old_c.items()},
        example_files=files,
        files_not_from_the_final_selection=sorted(s for s in files if s not in old_c),
        files_all_selected=all(s in files and files[s] == old_c[s][0] for s in old_c),
        gallery=old_gal)
    # ---------------- shapes on the revision masks
    shape, phys = {}, {}
    for s in sids:
        d, _ = C.targets(s)
        shape[s] = C.shape_of(d)
        wide = C.cv2.resize(d, (597, 448), interpolation=C.cv2.INTER_NEAREST)     # original 2560 x 1920 proportions
        phys[s] = C.shape_of(wide)
    res['n_round'] = sum(v['round'] for v in shape.values())
    res['n_round_original_proportions'] = sum(v['round'] for v in phys.values())
    res['n_round_both'] = sum(shape[s]['round'] and phys[s]['round'] for s in sids)
    # ---------------- good / typical / poor
    E = errors(C.ENSEMBLE, C.CV)
    E0 = errors(['main_recipe_s0'], C.CV)
    cand = pick_examples(E, shape)
    gal = gallery_pick(cand, shape)
    res['candidates'] = {s: dict(kind=k, fold=f, ens_err=E[f][s], s0_err=E0[f][s], circ=shape[s]['circ'], aspect=shape[s]['aspect'],
                                 product=round(shape[s]['circ'] * shape[s]['aspect'], 4), phys=phys[s]) for s, (k, f) in cand.items()}
    res['gallery'] = gal

    def ranks(s):
        f = C.fold_of(s)
        rnd = [k for k in E[f] if shape[k]['round']]
        out = dict(fold=f, round=shape[s]['round'], circ=shape[s]['circ'], aspect=shape[s]['aspect'],
                   ens_err=E[f][s], s0_err=E0[f][s], n_test=len(E[f]), n_round_test=len(rnd),
                   ens_rank_all=1 + sum(v < E[f][s] for v in E[f].values()),
                   s0_rank_all=1 + sum(v < E0[f][s] for v in E0[f].values()),
                   ens_rank_round=1 + sum(E[f][k] < E[f][s] for k in rnd),
                   s0_rank_round=1 + sum(E0[f][k] < E0[f][s] for k in rnd))
        ids, P, Y = C.pred_fold('main_recipe_s0', f); i = list(ids).index(s)
        out['salts_s0'] = C.to_salts(P[i])[0].round(4).tolist(); out['salts_recipe'] = C.to_salts(Y[i])[0].round(4).tolist()
        ids, P, Y = C.ensemble_fold(f); i = list(ids).index(s)
        out['salts_ens'] = C.to_salts(P[i])[0].round(4).tolist()
        return out
    res['gallery_detail'] = {k: dict(sid=s, **ranks(s)) for k, s in gal.items()}
    res['first_gallery_now'] = {k: dict(sid=s, **ranks(s)) for k, s in old_gal.items()}
    res['intro_first_submission'] = dict(sid='T3_S21_2_rep', **ranks('T3_S21_2_rep'))
    old_E = errors(old_ens, C.ROOT / 'results/cv5'); f_ = res['intro_first_submission']['fold']
    res['intro_first_submission']['first_submission_ens_rank_all'] = 1 + sum(v < old_E[f_]['T3_S21_2_rep'] for v in old_E[f_].values())
    pool = []
    for f in range(5):
        order = sorted(E[f], key=E[f].get)
        pool += [dict(sid=s, fold=f, ens_rank_all=r, ens_err=E[f][s], s0_err=E0[f][s]) for r, s in enumerate(order, 1) if shape[s]['round'] and r <= len(order) // 4]
    res['intro_candidates'] = pool                       # round and ensemble error in the best quarter of the fold; pattern judged by eye
    res['intro'] = dict(sid='T4_S16_1_rep', **ranks('T4_S16_1_rep'))
    assert 'T4_S16_1_rep' in [p['sid'] for p in pool]
    res['arch'] = dict(sid='T3_S14_5_rep', **ranks('T3_S14_5_rep'))
    # check: per-fold R2 of the ensemble must agree with numbers_rev.json
    per = []
    for f in range(5):
        ids, P, Y = C.ensemble_fold(f)
        per.append(float((1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)).mean()))
    N = json.loads((C.EX / 'numbers_rev.json').read_text())
    res['ensemble_check'] = dict(per_fold_R2_el7=per, numbers_rev=[x for x in N['data']['recipe']['ensemble_per_fold']])
    # ---------------- fig_data grid
    mask_ok = {}
    for s in sids:
        d, _ = C.targets(s)
        ys, xs = np.nonzero(d); H, W = d.shape; mg = 0.04 * H
        mask_ok[s] = bool(d.mean() > 0.12 and ys.min() > mg and xs.min() > mg and ys.max() < H - 1 - mg and xs.max() < W - 1 - mg)
    grid, detail = [], []
    for i in range(3):
        row = []
        for lv in C.LEVELS[i]:
            salts = tuple(lv if j == i else 1.0 for j in range(3))
            c = [r['sid'] for r in S if r['salts'] == salts]
            c.sort(key=lambda s: (mask_ok[s], shape[s]['round'], shape[s]['circ'] * shape[s]['aspect']), reverse=True)
            row.append(c[0])
            detail.append(dict(salts=salts, chosen=c[0], passes_size_and_frame=mask_ok[c[0]], round=shape[c[0]]['round'],
                               product=round(shape[c[0]]['circ'] * shape[c[0]]['aspect'], 4), n_replicates=len(c),
                               n_passing=sum(mask_ok[s] for s in c)))
        grid.append(row)
    res['data_grid'] = grid; res['data_grid_detail'] = detail
    res['data_feature'] = 'T3_S3_5_rep'
    res['data_feature_shape'] = shape['T3_S3_5_rep']
    C.DATA.mkdir(parents=True, exist_ok=True)
    (C.DATA / 'selection.json').write_text(json.dumps(res, indent=1))
    (C.DATA / 'droplet_shape_v2.json').write_text(json.dumps(shape))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
