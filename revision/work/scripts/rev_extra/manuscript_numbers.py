#!/usr/bin/env python
"""Every number the revised manuscript cites, recomputed from the new runs (the protocol described in revision/README.md, 14th amendment,
section 4.5). CPU only. Reads prediction files, metrics.json, the identity outputs of iv_run.py, the droplet masks and the
summaries of other amendment-14 scripts; writes nothing outside --out and --rows.

usage (cwd = revision/work):
  formal      : OMP_NUM_THREADS=16 python scripts/rev_extra/manuscript_numbers.py
  with check  : ... manuscript_numbers.py --revised <revised manuscript>/main.tex     (also checks the revised text)
  check only  : ... manuscript_numbers.py --check_only --revised <revised manuscript>/main.tex   (uses numbers_rev.json)
  further macros from result files: --extra_macros extra.json  (see extra_section)
  --selftest  : synthetic or validation inputs below revision/cache/_selftest_extra (scripts/rev_extra/st_numbers.py)

Needs (formal): the locked selection, results/cv5, results/cv5_tta, results/rev_extra/main_recipe_s*/fold*/identity.npz
(iv_run.py), results/rev_eval/{primary,secondary}.json and results/rev_eval_extra/{reference,map_fidelity,levels,
cost_rev}.json.

Outputs (default results/rev_eval_extra): numbers_rev.json (every macro with its value and source), numbers_rev.tex
(generated from that JSON), macro_inventory.{md,json} (every macro of numbers.tex, numbers_auto.tex, numbers_aug22.tex and
the inline Zoom macros of main.tex: new source or deleted), tables_rev.md, tab_main_rev.tex, tab_session_rev.tex,
tab_steps_rev.tex, tab_ablation_rev.tex. Every section is cached in results/rev_extra/numbers_parts and reused while
the script, the options and its input files are unchanged (--overwrite recomputes).

Conventions (protocol 0.3): recipe split = metric per fold, then mean over folds; session split = pooled; every metric per
seed run first, then the mean over seed runs; salts from the predicted element concentrations (eval_common.to_salts);
95% intervals from the paired recipe bootstrap (1000 draws, seed 0). A macro that existed in the first submission keeps
its definition (for most R2 macros: mean R2 of the 7 elements); the per-salt macros asked for by decision D4 are added.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]                       # revision/work
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (ELEMENTS, N_BOOT, N_FOLDS, SALTS, EvalError, Meta, Split, boot_values, clean, difference,  # noqa: E402
                         discover, evaluate, fail, load_group, md_table, protocol_info, r2_runs, recipe_of, recipe_resamples,
                         require_lock, sha256, to_salts, write_json)
from eval_config import LABEL, LR, load_config  # noqa: E402

SK = ['Na', 'Ca', 'Mg']                                          # macro suffixes of NaHCO3, CaCl2, MgSO4
EI = {e: i for i, e in enumerate(ELEMENTS)}
MG_J, CA_J, NA_J = 2, 1, 0                                       # salt columns
LEVELS = {'NaHCO3': [0.25, 0.5, 0.75, 1.0, 2.0], 'CaCl2': [0.5, 0.75, 1.0, 1.5, 2.0], 'MgSO4': [0.25, 0.5, 0.75, 1.0, 2.0]}
PHASES = ['gypsum', 'halite', 'other']
HARD_EDGES = [60, 120, 180]                                      # USGS classes, definition A7 of scripts/e2e_analysis.py
ENS7 = 'Ours, 7-run ensemble'
BASE_TAG = {'resnet50': 'ResNet', 'convnext_tiny': 'ConvNeXt', 'tf_efficientnetv2_s': 'EffNet', 'vit_small_patch16_224': 'ViT',
            'swin_tiny_patch4_window7_224': 'Swin'}
TOP_ENS = {'convnext_tiny': 'ConvNeXt', 'tf_efficientnetv2_s': 'EffNet', 'swin_tiny_patch4_window7_224': 'Swin', 'vit_small_patch14_dinov2': 'Dino'}
EXPECT_SEEDS = {'ours': 5, 'tv': 4, 'base': 5, 'control': 3, 'sess_conconly_init': 5}
ABLATIONS = [('EDS supervision', [('noinit', 'No EDS init'), ('conconly_init', 'No step losses'), ('conconly', 'No step losses, no init'),
                                  ('nomap_init', 'No map loss'), ('nomap', 'No map loss, no init')]),
             ('Concentration head', [('nosem', 'No SEM branch'), ('nostats', 'No ring statistics'), ('noconcept', 'No concept CNN'), ('meanpool', 'Mean pooling')]),
             ('Global bypass', [('noglobal', 'No global bypass'), ('noglobal_detach', 'No global bypass, concept gradient cut')]),
             ('Crystal branch', [('nocrystal', 'No crystal branch'), ('fixeddisk', 'Fixed disks'), ('iters1', 'One growth round'),
                                 ('cellpose', 'Cellpose seeds'), ('noradial', 'No radial prior')]),
             ('Window radius', [('r6', 'Window radius 6'), ('r15', 'Window radius 15'), ('r20', 'Window radius 20')]),
             ('Hot-spot threshold', [('z3', 'Hot-spot threshold z=3'), ('z5', 'Hot-spot threshold z=5')])]
OWN_REF = {'r6': 'radius', 'r15': 'radius', 'r20': 'radius', 'z3': 'threshold', 'z5': 'threshold'}
# row names of the ablation table (the labels of eval_config.py, used in secondary.json, differ for the two 'no map loss' rows)
NAME = {cid: f'{name} (abl_{cid})' for _, items in ABLATIONS for cid, name in items}
STEP_KEYS = [('drop_iou', lambda m: m['drop_iou']), ('r_s4', lambda m: m['img_r']['s4']), ('r_s0', lambda m: m['img_r']['s0']),
             ('r_in4', lambda m: m['img_r_in4_mean']), ('seed_P', lambda m: m.get('seed_precision')), ('seed_R', lambda m: m.get('seed_recall')),
             ('iou_grown', lambda m: (m.get('region_iou') or {}).get('grown')), ('iou_disk_same_area', lambda m: (m.get('region_iou') or {}).get('disk_same_area')),
             ('area_r', lambda m: (m.get('region_comp_r') or {}).get('area_r')), ('comp_r_grown', lambda m: (m.get('region_comp_r') or {}).get('grown')),
             ('comp_r_disk25', lambda m: (m.get('region_comp_r') or {}).get('disk2.5')), ('phase_bacc', lambda m: m.get('phase_bacc')),
             ('phase_proto', lambda m: m.get('phase_bacc_nearest_proto')), ('n_seeds', lambda m: m.get('n_seeds'))]
REFERENCE_LABELS = {'reader': '读真实 EDS 图的读出器', 'staged': '分阶段流程'}      # group labels of reference.json (eval_reference.py)
STAGED_RUNS = ['step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2']
READER_RUNS = ['step3_oracle_maps']
OLD_FILES = ['numbers.tex', 'numbers_auto.tex', 'numbers_aug22.tex']

_SWAP = ('The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. '
         'New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md.')
DELETED = {k: _SWAP for k in ['IntNa', 'IntCa', 'IntMg', 'IntSwapNa', 'IntSwapCa', 'IntSwapMg', 'IntTrueNa', 'IntTrueCa', 'IntTrueMg', 'IntTrueMgSMg']}
DELETED['RbDinoHighLR'] = 'DINOv2 ViT-S/14 at learning rate 2e-4 was not run on the revision data; the first-submission number is not reused.'
_EDS = 'Compares EDS grey levels across droplets; not generated any more (protocol 4.5).'
_EXAMPLE = 'Quantity of hand-picked example droplets of the first-submission figure; not recomputed.'
_STRATA = ('Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 '
           '(eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it.')
INLINE_DELETED = {**{k: _EDS for k in ['ZoomSeds', 'ZoomSpred', 'ZoomCaRimLo', 'ZoomCaRimHi', 'ZoomNaBEC', 'ZoomNaSEI']},
                  **{k: _EXAMPLE for k in ['ZoomGypS', 'ZoomHalCl', 'ZoomNex', 'ZoomAttRim']},
                  **{k: _STRATA for k in ['ZoomRecallBig', 'ZoomRecallAll', 'ZoomHitPx', 'ZoomMissPx', 'ZoomMissSmall', 'ZoomRecSmall', 'ZoomRecMid',
                                          'ZoomRecLarge', 'ZoomNspots']}}
# macros that --extra_macros may bring back (their source is a result file of another analysis); all other deleted ones stay deleted
REVIVABLE = {k for k, v in INLINE_DELETED.items() if v in (_STRATA, _EXAMPLE)}
# tables of the first submission: their numbers are typed into the file, a revised manuscript must not input them
OLD_TABLES = ['tab_main.tex', 'tab_session.tex', 'tab_ablation.tex']
OLD_GENERATED = re.compile(r'generated by scripts/(make_paper_tables|make_numbers|diag_aug22)\.py')


class Missing(Exception):
    pass


# ---------------------------------------------------------------- formatting (as scripts/make_numbers.py and make_paper_tables.py)
def ok(x):
    return x is not None and not (isinstance(x, (float, np.floating)) and not math.isfinite(x))


def f2(x): return f'{x:.2f}'.replace('-', '$-$') if ok(x) else '--'
def f3(x): return f'{x:.3f}'.replace('-', '$-$') if ok(x) else '--'
def pct(x, d=0): return f'{100 * x:.{d}f}\\%' if ok(x) else '--'
def signed(x, d=2): return f'{x:+.{d}f}'.replace('-', '$-$') if ok(x) else '--'


def ci_num(d):
    """'$+0.041$ [0.021, 0.066]' (format of numbers.tex)."""
    lo, hi = d['ci95']
    if not ok(d['delta']) or not ok(lo) or not ok(hi): return '--'
    return f"${d['delta']:+.3f}$ [{f3(lo)}, {f3(hi)}]"


def neg(s):
    return s.replace('-0.00 ', '0.00 ').replace('-', '$-$') if s.strip() != '-0.00' else '0.00'


def ci_auto(d):
    """'$-$0.045 [$-$0.091, $-$0.016]' (format of numbers_auto.tex and the tables)."""
    lo, hi = d['ci95']
    if not ok(d['delta']) or not ok(lo) or not ok(hi): return '--'
    return neg(f"{d['delta']:+.3f} [{lo:.3f}, {hi:.3f}]")


def rng_txt(values, d=0, sep='--'):
    return f'{min(values):.{d}f}{sep}{max(values):.{d}f}'


def missing_value(tex):
    """a macro that was produced although its quantity is undefined ('--' or nan)."""
    return tex.strip() == '--' or re.search(r'(?<![A-Za-z])nan(?![A-Za-z])', tex) is not None


def flip(d):
    """a - b -> b - a."""
    return dict(delta=-d['delta'], ci95=[-d['ci95'][1], -d['ci95'][0]])


# ---------------------------------------------------------------- bookkeeping
class Out:
    """collects the macros, data and notes of one section."""

    def __init__(self, name):
        self.name, self.macros, self.data, self.warnings = name, {}, {}, []

    def add(self, name, value, tex, definition, runs=None, source=None):
        if not re.fullmatch(r'[A-Za-z]+', name): raise EvalError(f'macro name {name!r}: letters only')
        if name in self.macros: raise EvalError(f'macro {name} defined twice')
        src = dict(definition=definition, section=self.name)
        if runs: src['runs'] = list(runs)
        if source: src['files'] = source
        self.macros[name] = dict(value=clean(value), tex=tex, source=src)

    def result(self):
        return dict(macros=self.macros, data=clean(self.data), warnings=self.warnings)


class Ctx:
    def __init__(self, a):
        self.a = a
        self.cfg = load_config(a.config)
        for kv in a.split:
            k, v = kv.split('=', 1); self.cfg['splits'][k] = v
        self.meta = Meta(a.meta or self.cfg['meta'])
        self.splits = {t: Split(t, self.cfg['splits'][t], self.meta) for t in ('recipe', 'session')}
        p = lambda s: (ROOT / s).resolve()
        self.results, self.tta, self.iv, self.eval, self.extra = p(a.results), p(a.tta), p(a.iv), p(a.eval), p(a.extra)
        self.targets, self.manuscript = p(a.targets), p(a.manuscript)
        f = self.cfg['formal']
        self.ours = f['ours']
        self.tv = f['ours']['recipe'] + '_tv'
        self.base = f['baselines']
        self.base_tv = {n: 'base_tv_' + LR.get(n, n) for n in self.base}
        self.controls = {}
        for lab, spec in f['controls'].items():
            r = spec.get('recipe')
            if isinstance(r, str) and r.startswith('abl_'):
                self.controls[r[4:]] = (lab, spec)
        self.ensembles = f['ensembles']
        self._cache = {}

    # -- prediction groups
    def names(self, spec, expect, results=None, fname='pred_test.npz', marker='metrics.json'):
        results = results or self.results
        complete, incomplete = discover(results, spec, fname, marker=marker)
        if incomplete: raise Missing(f'incomplete runs {incomplete} in {results}')
        if not complete: raise Missing(f'no complete run for {spec} in {results}')
        names = [n for _, n in complete]
        if expect and len(names) != expect and not self.a.selftest:
            raise Missing(f'{spec}: {len(names)} complete runs, {expect} expected')
        return names

    def group(self, label, tag, spec, expect=None, results=None, fname='pred_test.npz', marker='metrics.json'):
        results = results or self.results
        key = (label, tag, str(spec), str(results), fname)
        if key not in self._cache:
            names = self.names(spec, expect, results, fname, marker)
            self._cache[key] = load_group(label, results, names, self.splits[tag], 'test', self.meta, fname=fname)
        return self._cache[key]

    def files(self, specs, results=None, fnames=('pred_test.npz',)):
        """input files of run entries (for the section signatures)."""
        results = results or self.results
        out = []
        for spec in specs:
            complete, incomplete = discover(results, spec, fnames[0], marker=None)
            names = [n for _, n in complete] + incomplete if not isinstance(spec, list) else spec
            out += [results / n / f'fold{k}' / f for n in names for k in range(N_FOLDS) for f in fnames]
        return out


def eb(g, mode, R):
    return evaluate(g, mode), boot_values(g, mode, R)


def salt_macros(o, stem, ev, what, runs, fmt=f2, mae_stem=None):
    """<stem>Na/Ca/Mg (R2 per salt) and, with mae_stem, the MAE per salt."""
    for j, s in enumerate(SALTS):
        o.add(f'{stem}{SK[j]}', ev['mean'][f'R2_{s}'], fmt(ev['mean'][f'R2_{s}']), f'R2 of {s}, {what}', runs)
        if mae_stem:
            o.add(f'{mae_stem}{SK[j]}', ev['mean'][f'MAE_{s}'], f2(ev['mean'][f'MAE_{s}']), f'MAE of {s} in mM, {what}', runs)


def hardness(g, mode):
    """USGS classes of 100.09 * (Ca + Mg) mg/L of CaCO3 from the predicted elements -> per-run accuracy, share within one
    class, MAE (mg/L), each (S,)."""
    h = lambda e: 100.09 * (e[..., 3 + EI['Ca']] + e[..., 3 + EI['Mg']])
    P, Y = (g.P, g.Y) if mode == 'fold' else ([np.concatenate(g.P, 1)], [np.concatenate(g.Y)])
    acc, one, mae = [], [], []
    for p, y in zip(P, Y):
        cp, cy = np.digitize(h(p), HARD_EDGES), np.digitize(h(y), HARD_EDGES)[None]
        acc.append((cp == cy).mean(1)); one.append((np.abs(cp - cy) <= 1).mean(1)); mae.append(np.abs(h(p) - h(y)[None]).mean(1))
    return {k: np.mean(v, 0) for k, v in (('accuracy', acc), ('within_one_class', one), ('MAE_mgL', mae))}


def hard_mean(g, mode):
    return {k: float(v.mean()) for k, v in hardness(g, mode).items()}


def group_row(ctx, g, mode):
    """metrics of one group for the tables: means over seed runs, seed ensemble, hardness."""
    ev = evaluate(g, mode)
    row = dict(label=g.name, runs=g.runs, n_seeds=g.n_seeds, mean=ev['mean'], seeds=ev['seeds'], hardness=hard_mean(g, mode))
    if g.n_seeds > 1:
        row['seed_ensemble'] = evaluate(g.ensemble(), mode)['mean']
    return row, ev


def pooled_arrays(g):
    """(ids, fold, P7 (S,N,7), Y7 (N,7)) over the folds, droplets in the order of the folds, sorted inside a fold."""
    ids = np.concatenate(g.ids)
    fold = np.concatenate([np.full(len(i), f) for f, i in enumerate(g.ids)])
    return ids, fold, np.concatenate(g.P, 1)[..., 3:], np.concatenate(g.Y)[:, 3:]


def r2v(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


# ---------------------------------------------------------------- section: recipe split
def recipe_inputs(ctx):
    specs = [ctx.ours['recipe'], ctx.tv] + [v['recipe'] for v in ctx.base.values()] + list(ctx.base_tv.values()) + \
            [v['recipe'] for _, v in ctx.controls.values()] + [v['recipe'] for v in ctx.ensembles.values() if 'recipe' in v]
    return ctx.files(specs)


def recipe_section(ctx):
    o = Out('recipe')
    tag, mode = 'recipe', 'fold'
    ours = ctx.group('Ours (single model)', tag, ctx.ours['recipe'], EXPECT_SEEDS['ours'])
    R = recipe_resamples(ours.ids, ctx.a.n_boot)
    eo, bo = eb(ours, mode, R)
    pooled = evaluate(ours, 'pooled')
    rr = ours.runs
    groups = {}
    groups[ours.name], _ = group_row(ctx, ours, mode)

    # single model
    el7 = np.array(eo['seeds']['R2_el7'])
    o.add('NsingleSeeds', ours.n_seeds, str(ours.n_seeds), 'number of seed runs of the main model', rr)
    o.add('RsingleMean', eo['mean']['R2_el7'], f3(eo['mean']['R2_el7']), '7-element mean R2, mean over folds, then over seeds', rr)
    o.add('RsingleLo', el7.min(), f3(el7.min()), 'lowest seed run (7-element mean R2, fold mean)', rr)
    o.add('RsingleHi', el7.max(), f3(el7.max()), 'highest seed run (7-element mean R2, fold mean)', rr)
    o.add('RsingleThree', eo['mean']['R2_mean3'], f3(eo['mean']['R2_mean3']), 'mean R2 of the 3 salts, fold mean, single model', rr)
    salt_macros(o, 'Rsingle', eo, 'single model (fold mean, mean over seeds)', rr, mae_stem='MAEsingle')
    o.add('RsinglePooled', pooled['mean']['R2_el7'], f3(pooled['mean']['R2_el7']), '7-element mean R2 pooled over all out-of-fold droplets, mean over seeds', rr)
    salt_macros(o, 'RsinglePooled', pooled, 'single model pooled over all out-of-fold droplets', rr)
    o.add('AblFull', eo['mean']['R2_el7'], f3(eo['mean']['R2_el7']), '7-element mean R2 of the full model (ablation reference)', rr)
    o.add('AblFullMg', eo['mean']['R2_MgSO4'], f3(eo['mean']['R2_MgSO4']), 'R2 of MgSO4 of the full model', rr)
    five = evaluate(ours.ensemble(), mode)['mean']
    o.add('RsingleEns', five['R2_el7'], f3(five['R2_el7']), f'7-element mean R2 of the mean prediction of the {ours.n_seeds} single-model seeds', rr)
    o.add('RsingleEnsThree', five['R2_mean3'], f3(five['R2_mean3']), f'3-salt mean R2 of the mean prediction of the {ours.n_seeds} single-model seeds', rr)
    h = hard_mean(ours, mode)
    o.add('HardAccSingle', h['accuracy'], pct(h['accuracy']), 'hardness-class accuracy of the single model, mean over seeds', rr)
    # MgSO4 compression of the single model (inline macros ZoomMgPred / ZoomMgTop of the first submission)
    ids, fold, P7, Y7 = pooled_arrays(ours)
    Ps, Ys = np.stack([to_salts(p) for p in P7]), to_salts(Y7)
    by_seed = np.array([[p[np.isclose(Ys[:, MG_J], l), MG_J].mean() for l in LEVELS['MgSO4']] for p in Ps])     # (S, 5)
    lv, factor = by_seed.mean(0), float((by_seed[:, -1] / by_seed[:, 0]).mean())
    o.data['single_mean_MgSO4_prediction_by_level'] = dict(zip(map(str, LEVELS['MgSO4']), lv))
    o.add('ZoomMgPred', factor, f'a factor of {factor:.1f}', 'single model: mean predicted MgSO4 at the 2 mM level over that at the 0.25 mM level, computed per seed, then the mean over seeds (pooled over the folds)', rr)
    o.add('ZoomMgTop', lv[-1] / 2.0, pct(lv[-1] / 2.0), 'single model: mean predicted MgSO4 at the 2 mM level as a share of 2 mM, mean over seeds', rr)

    # train+val single models
    tv = ctx.group('Ours, train+val', tag, ctx.tv, EXPECT_SEEDS['tv'])
    etv = evaluate(tv, mode)
    v = np.array(etv['seeds']['R2_el7'])
    o.add('RtvLo', v.min(), f3(v.min()), f'train+val single models, {tv.n_seeds} seeds: lowest 7-element mean R2', tv.runs)
    o.add('RtvHi', v.max(), f3(v.max()), 'train+val single models: highest 7-element mean R2', tv.runs)
    o.add('RtvMean', v.mean(), f3(v.mean()), 'train+val single models: mean 7-element mean R2', tv.runs)

    # the 7-run ensemble
    spec = ctx.ensembles[ENS7]['recipe']
    g7 = ctx.group(ENS7 + ' members', tag, spec, len(spec))
    if g7.n_seeds != 7: raise Missing(f'{ENS7}: {g7.n_seeds} of 7 members')
    ens = g7.ensemble(ENS7)
    ee, be = eb(ens, mode, R)
    groups[ENS7], _ = group_row(ctx, ens, mode)
    er = g7.runs
    what = '7-run ensemble (mean prediction), fold mean'
    o.add('RensAll', ee['mean']['R2_el7'], f3(ee['mean']['R2_el7']), f'7-element mean R2, {what}', er)
    o.add('RensThree', ee['mean']['R2_mean3'], f3(ee['mean']['R2_mean3']), f'3-salt mean R2, {what}', er)
    salt_macros(o, 'Rens', ee, what, er, mae_stem='MAEens')
    o.add('RensO', ee['mean']['R2_O'], f2(ee['mean']['R2_O']), f'R2 of the element O, {what}', er)
    per_fold = [float(r2_runs(p[:, :, 3:], y[:, 3:]).mean()) for p, y in zip(ens.P, ens.Y)]
    for k, letter in enumerate('ABCDE'):
        o.add(f'Rfold{letter}', per_fold[k], f3(per_fold[k]), f'7-element mean R2 of the 7-run ensemble on fold {k}', er)
    o.data['ensemble_per_fold'] = [dict(fold=k, R2_el7=per_fold[k], R2_salt=dict(zip(SALTS, r2_runs(p[:, :, :3], y[:, :3])[0])))
                                   for k, (p, y) in enumerate(zip(ens.P, ens.Y))]
    # 6-run against 7-run ensemble: without the fourth train+val member
    six_names = [r for r in er if r != spec[-1]]
    if not re.fullmatch(re.escape(ctx.tv) + r'_s3', spec[-1]): o.warnings.append(f'last ensemble member is {spec[-1]}, expected {ctx.tv}_s3')
    six = ctx.group('Ours, 6-run ensemble members', tag, six_names, 6).ensemble('Ours, 6-run ensemble')
    es, bs = eb(six, mode, R)
    for name, metric, label in (('EnsSixDiff', 'R2_el7', '7-element'), ('EnsSixDiffThree', 'R2_mean3', '3-salt')):
        d = difference(ee, be, es, bs, metric)
        o.add(name, d['delta'], f"{d['delta']:+.3f}".replace('-', '$-$'), f'{label} mean R2: 7-run ensemble minus the 6-run ensemble without {spec[-1]}', er)
        o.data[f'six_vs_seven_{metric}'] = d
    he = hard_mean(ens, mode)
    o.add('HardAcc', he['accuracy'], pct(he['accuracy']), 'hardness-class accuracy of the 7-run ensemble (USGS classes, definition A7)', er)
    o.add('HardWithinOne', he['within_one_class'], pct(he['within_one_class']), '7-run ensemble: share of droplets within one hardness class', er)
    o.add('HardMAE', he['MAE_mgL'], f"{he['MAE_mgL']:.0f}", '7-run ensemble: MAE of the hardness value, mg/L as CaCO3', er)

    # recipe level and number of droplets (analysis A3 of scripts/e2e_analysis.py, same random stream)
    ids, fold, M, Y7 = pooled_arrays(g7)
    P = M.mean(0)
    rec = recipe_of(ids)
    A3 = []
    for f in range(N_FOLDS):
        k = fold == f; u = np.unique(rec[k])
        pr = np.stack([P[k][rec[k] == r].mean(0) for r in u]); yr = np.stack([Y7[k][rec[k] == r][0] for r in u])
        A3.append((r2v(pr, yr), r2v(to_salts(pr), to_salts(yr))))
    r_el = float(np.mean([a.mean() for a, _ in A3])); r_salt = np.mean([b for _, b in A3], 0)
    o.add('RensRecipe', r_el, f2(r_el), '7-element mean R2 at recipe level (predictions of the replicate droplets of a recipe averaged), 7-run ensemble', er)
    o.add('RensRecipeThree', r_salt.mean(), f2(r_salt.mean()), '3-salt mean R2 at recipe level, 7-run ensemble', er)
    for j, s in enumerate(SALTS):
        o.add(f'RensRecipe{SK[j]}', r_salt[j], f2(r_salt[j]), f'R2 of {s} at recipe level, 7-run ensemble', er)
    rng = np.random.default_rng(0); curve, curve_salt = {}, {}
    for n in range(1, 6):
        vals, vals3 = [], []
        for _ in range(20):
            sc, sc3 = [], []
            for f in range(N_FOLDS):
                k = fold == f; u = np.unique(rec[k]); pr, yr = [], []
                for r in u:
                    idx = np.where(k & (rec == r))[0]; pick = rng.choice(idx, min(n, len(idx)), replace=False)
                    pr.append(P[pick].mean(0)); yr.append(Y7[idx[0]])
                pr, yr = np.array(pr), np.array(yr)
                sc.append(r2v(pr, yr).mean()); sc3.append(r2v(to_salts(pr), to_salts(yr)))
            vals.append(np.mean(sc)); vals3.append(np.mean(sc3, 0))
        curve[n] = float(np.mean(vals)); curve_salt[n] = np.mean(vals3, 0)
    o.data['droplet_curve'] = {str(n): dict(R2_el7=curve[n], R2_salt=dict(zip(SALTS, curve_salt[n])), R2_mean3=float(np.mean(curve_salt[n]))) for n in curve}
    for n, w in [(1, 'One'), (2, 'Two'), (3, 'Three'), (4, 'Four'), (5, 'Five')]:
        o.add(f'Rrecipe{w}', curve[n], f3(curve[n]), f'7-element mean recipe-level R2 with {n} random droplets per recipe (20 repetitions, seed 0), 7-run ensemble', er)
        o.add(f'RrecipeThreeSalt{w}', np.mean(curve_salt[n]), f3(np.mean(curve_salt[n])), f'3-salt mean recipe-level R2 with {n} droplets per recipe, 7-run ensemble', er)

    # replicate consistency (A4) for the ensemble and the single model
    def icc(Ps_):
        out = []
        for j in range(3):
            g_ = [Ps_[rec == r, j] for r in np.unique(rec)]
            within = np.mean([x.var(ddof=1) for x in g_ if len(x) > 1]); total = Ps_[:, j].var(ddof=1)
            out.append((float(1 - within / total), float(np.sqrt(within))))
        return out
    ic = icc(to_salts(P))
    for j, s in enumerate(SALTS):
        o.add(f'ReplicateICC{SK[j]}', ic[j][0], f2(ic[j][0]), f'between-recipe share of the variance of the predicted {s} (one-way intra-class correlation), 7-run ensemble', er)
        o.add(f'ReplicateSD{SK[j]}', ic[j][1], f2(ic[j][1]), f'within-recipe SD of the predicted {s} in mM, 7-run ensemble', er)
    sid, _, S7, _ = pooled_arrays(ours)
    single_icc = np.mean([icc(to_salts(p)) for p in S7], 0)
    o.data['replicate_consistency'] = dict(ensemble={s: dict(icc=ic[j][0], within_sd_mM=ic[j][1]) for j, s in enumerate(SALTS)},
                                           single={s: dict(icc=single_icc[j, 0], within_sd_mM=single_icc[j, 1]) for j, s in enumerate(SALTS)})
    # ensemble spread against error (A5)
    sm = to_salts(M.reshape(-1, 7)).reshape(M.shape[0], M.shape[1], 3)
    sd, err = sm.std(0), np.abs(to_salts(P) - to_salts(Y7))
    for j, s in enumerate(SALTS):
        rho = float(spearmanr(sd[:, j], err[:, j])[0])
        lo, hi = np.percentile(sm[:, :, j], [5, 95], axis=0)
        cov = float(((to_salts(Y7)[:, j] >= lo) & (to_salts(Y7)[:, j] <= hi)).mean())
        o.add(f'SpreadRho{SK[j]}', rho, f2(rho), f'Spearman correlation of the member SD with the absolute error of {s}, 7-run ensemble', er)
        o.add(f'SpreadCov{SK[j]}', cov, pct(cov), f'share of true {s} inside the 5th-95th percentile range of the 7 members', er)

    # groups for the tables and the baseline macros
    base_eval, base_boot = {}, {}
    for net, spec in ctx.base.items():
        g = ctx.group(LABEL.get(net, net), tag, spec['recipe'], EXPECT_SEEDS['base'])
        groups[g.name], base_eval[net] = group_row(ctx, g, mode)
        base_boot[net] = boot_values(g, mode, R)
        groups[g.name].update(net=net, kind='baseline', ours_minus_this={m: difference(eo, bo, base_eval[net], base_boot[net], m) for m in ('R2_mean3', 'R2_el7', 'R2_CaMg')})
    for net, t in BASE_TAG.items():
        e, d = base_eval[net], groups[LABEL[net]]['ours_minus_this']
        runs = groups[LABEL[net]]['runs']
        note = ' (learning rate 2e-4 in the revision, 3e-5 in the first submission)' if net == 'vit_small_patch16_224' else ''
        o.add(f'Rb{t}', e['mean']['R2_el7'], f3(e['mean']['R2_el7']), f'{LABEL[net]}: 7-element mean R2, fold mean, mean over seeds{note}', runs)
        salt_macros(o, f'Rb{t}', e, f'{LABEL[net]} single models{note}', runs, mae_stem=f'MAEb{t}')
        o.add(f'D{t}', d['R2_el7']['delta'], ci_num(d['R2_el7']), f'7-element mean R2: ours single minus {LABEL[net]}, recipe bootstrap', rr + runs)
        o.add(f'DThree{t}', d['R2_mean3']['delta'], ci_num(d['R2_mean3']), f'3-salt mean R2: ours single minus {LABEL[net]}, recipe bootstrap', rr + runs)
    for name, net in (('RbDino', 'vit_small_patch14_dinov2'), ('RbConvNeXtS', 'convnext_small'), ('RbViTlr', 'vit_small_patch16_224')):
        o.add(name, base_eval[net]['mean']['R2_el7'], f3(base_eval[net]['mean']['R2_el7']),
              f"{LABEL[net]}: 7-element mean R2{' (learning rate 2e-4; the macro name is historical)' if name == 'RbViTlr' else ''}", groups[LABEL[net]]['runs'])
    # train+val baselines and equally built 7-run ensembles
    for net, t in (('tf_efficientnetv2_s', 'EffNet'), ('convnext_tiny', 'ConvNeXt')):
        g = ctx.group(f'{LABEL[net]}, train+val', tag, ctx.base_tv[net], EXPECT_SEEDS['base'])
        groups[g.name], e = group_row(ctx, g, mode)
        o.add(f'Rtv{t}', e['mean']['R2_el7'], f3(e['mean']['R2_el7']), f'{LABEL[net]} train+val single runs ({g.n_seeds} seeds): 7-element mean R2', g.runs)
        en = groups[g.name]['seed_ensemble']
        o.add(f'RtvEns{t}', en['R2_el7'], f3(en['R2_el7']), f'{LABEL[net]}: mean prediction of its {g.n_seeds} train+val runs, 7-element mean R2', g.runs)
    for net, t in TOP_ENS.items():
        label = f'{LABEL[net]}, 7-run ensemble'
        if label not in ctx.ensembles: raise Missing(f'{label} is not configured')
        spec = ctx.ensembles[label]['recipe']
        g = ctx.group(label + ' members', tag, spec, len(spec)).ensemble(label)
        e, b = eb(g, mode, R)
        groups[label], _ = group_row(ctx, g, mode)
        d = difference(ee, be, e, b, 'R2_el7'); d3 = difference(ee, be, e, b, 'R2_mean3')
        groups[label].update(kind='ensemble', ensemble_minus_this={'R2_el7': d, 'R2_mean3': d3})
        o.add(f'RensSeven{t}', e['mean']['R2_el7'], f3(e['mean']['R2_el7']), f'{label} (3 train + 4 train+val runs): 7-element mean R2', spec)
        o.add(f'RensSevenThree{t}', e['mean']['R2_mean3'], f3(e['mean']['R2_mean3']), f'{label}: 3-salt mean R2', spec)
        o.add(f'DensSeven{t}', d['delta'], ci_num(d), f'7-element mean R2: our 7-run ensemble minus the {LABEL[net]} 7-run ensemble', er + spec)
        o.add(f'DensSevenThree{t}', d3['delta'], ci_num(d3), f'3-salt mean R2: our 7-run ensemble minus the {LABEL[net]} 7-run ensemble', er + spec)
    # ablations / controls: X minus full model
    for cid, (label, spec) in ctx.controls.items():
        if cid not in [c for _, items in ABLATIONS for c, _ in items]:
            continue                                         # e.g. the 896-input control: not run, because the main model is 896
        g = ctx.group(label, tag, spec['recipe'], EXPECT_SEEDS['control'])
        groups[label], e = group_row(ctx, g, mode)
        b = boot_values(g, mode, R)
        groups[label].update(kind='control', id=cid, this_minus_ours={m: difference(e, b, eo, bo, m) for m in ('R2_mean3', 'R2_el7')})
    byid = {g['id']: g for g in groups.values() if g.get('kind') == 'control'}
    need = [c for _, items in ABLATIONS for c, _ in items]
    if set(need) - set(byid): raise Missing(f'ablation runs not configured: {sorted(set(need) - set(byid))}')
    for tag_, cid in (('Conc', 'conconly'), ('NoMap', 'nomap'), ('NoCry', 'nocrystal'), ('Disk', 'fixeddisk'), ('Cell', 'cellpose'), ('NoRad', 'noradial')):
        g = byid[cid]; d = g['this_minus_ours']['R2_el7']
        o.add(f'Abl{tag_}', g['mean']['R2_el7'], f3(g['mean']['R2_el7']), f"ablation '{NAME[cid]}': 7-element mean R2", g['runs'])
        o.add(f'Abl{tag_}Mg', g['mean']['R2_MgSO4'], f3(g['mean']['R2_MgSO4']), f"ablation '{NAME[cid]}': R2 of MgSO4", g['runs'])
        o.add(f'Abl{tag_}D', d['delta'], ci_num(d), f"7-element mean R2: '{NAME[cid]}' minus the full model, recipe bootstrap", g['runs'] + rr)
    for tag_, cid in (('NoInit', 'noinit'), ('ConcInit', 'conconly_init'), ('NoMapInit', 'nomap_init'), ('NoSem', 'nosem'), ('NoStats', 'nostats'),
                      ('NoConcept', 'noconcept'), ('MeanPool', 'meanpool'), ('Iters', 'iters1')):
        g = byid[cid]; d = g['this_minus_ours']['R2_el7']
        o.add(f'Abl{tag_}', g['mean']['R2_el7'], f3(g['mean']['R2_el7']), f"ablation '{NAME[cid]}': 7-element mean R2", g['runs'])
        o.add(f'Abl{tag_}D', d['delta'], ci_auto(d), f"7-element mean R2: '{NAME[cid]}' minus the full model, recipe bootstrap", g['runs'] + rr)
    drop = eo['mean']['R2_el7'] - byid['conconly']['mean']['R2_el7']
    o.add('AblDropConc', drop, f3(drop), 'full model minus the concentration-loss-only model without initialisation, 7-element mean R2', rr + byid['conconly']['runs'])
    o.data['groups'] = groups
    return o.result()


# ---------------------------------------------------------------- section: session split (days held out)
def session_inputs(ctx):
    return ctx.files([ctx.ours['session']] + [v['session'] for v in ctx.base.values()] + [v['session'] for _, v in ctx.controls.values() if 'session' in v])


def session_section(ctx):
    o = Out('session')
    tag, mode = 'session', 'pooled'
    ours = ctx.group('Ours (single model)', tag, ctx.ours['session'], EXPECT_SEEDS['ours'])
    R = recipe_resamples(ours.ids, ctx.a.n_boot)
    eo, bo = eb(ours, mode, R)
    rr = ours.runs
    n = int(sum(map(len, ours.ids)))
    groups = {}
    groups[ours.name], _ = group_row(ctx, ours, mode)
    o.add('SessN', n, str(n), 'held-out droplets of the session split (all five folds)')

    def put(stem, g, e, what):
        o.add(stem, e['mean']['R2_el7'], f3(e['mean']['R2_el7']), f'{what}: 7-element mean R2, pooled over the held-out droplets, mean over seeds', g.runs)
        salt_macros(o, stem, e, f'{what}, days held out (pooled)', g.runs, mae_stem=f'MAE{stem}')
    put('SessFull', ours, eo, 'full model')
    o.add('SessFullThree', eo['mean']['R2_mean3'], f3(eo['mean']['R2_mean3']), 'full model, days held out: 3-salt mean R2, pooled', rr)

    others = {}
    for net, spec in ctx.base.items():
        g = ctx.group(LABEL.get(net, net), tag, spec['session'], EXPECT_SEEDS['base'])
        others[net] = (g, *eb(g, mode, R))
        groups[g.name], _ = group_row(ctx, g, mode)
        groups[g.name].update(net=net, kind='baseline')
    byid = {}
    for cid, (label, spec) in ctx.controls.items():
        if 'session' not in spec or cid not in [c for _, items in ABLATIONS for c, _ in items]:
            continue
        try:
            g = ctx.group(label, tag, spec['session'], EXPECT_SEEDS.get(spec['session'], EXPECT_SEEDS['control']))
        except Missing:
            if cid in ('conconly', 'conconly_init', 'noinit', 'nosem', 'nocrystal', 'noglobal', 'noglobal_detach'):
                raise
            continue
        byid[cid] = (g, *eb(g, mode, R))
        groups[g.name], _ = group_row(ctx, g, mode)
        groups[g.name].update(kind='control', id=cid)
    diff = {}
    for key, (g, e, b) in list(others.items()) + list(byid.items()):
        diff[key] = {m: difference(eo, bo, e, b, m) for m in ('R2_el7', 'R2_mean3', 'R2_CaMg', 'R2_NaHCO3', 'R2_CaCl2', 'R2_MgSO4')}
        groups[g.name]['ours_minus_this'] = diff[key]

    for stem, cid, what in (('SessConc', 'conconly', 'concentration loss only (no step losses, no init)'), ('SessNoCry', 'nocrystal', 'no crystal branch')):
        g, e, _ = byid[cid]; put(stem, g, e, what)
    for stem, net in (('SessConvNeXt', 'convnext_tiny'), ('SessEffNet', 'tf_efficientnetv2_s'), ('SessResNet', 'resnet50')):
        g, e, _ = others[net]; put(stem, g, e, LABEL[net])
    for name, key in (('SessDConvNeXt', 'convnext_tiny'), ('SessDEffNet', 'tf_efficientnetv2_s'), ('SessDResNet', 'resnet50'), ('SessDConc', 'conconly'), ('SessDNoCry', 'nocrystal')):
        o.add(name, diff[key]['R2_el7']['delta'], ci_num(diff[key]['R2_el7']), f'7-element mean R2, days held out: full model minus {LABEL.get(key) or NAME[key]}, recipe bootstrap', rr)
    for stem, cid in (('ConcInit', 'conconly_init'), ('NoInit', 'noinit'), ('NoSem', 'nosem')):
        g, e, _ = byid[cid]
        o.add(f'Sess{stem}', e['mean']['R2_el7'], f3(e['mean']['R2_el7']), f'{NAME[cid]}, days held out: 7-element mean R2, pooled', g.runs)
        o.add(f'SessD{stem}', diff[cid]['R2_el7']['delta'], ci_auto(diff[cid]['R2_el7']), f'7-element mean R2, days held out: full model minus {NAME[cid]}', rr + g.runs)
        o.add(f'Sess{stem}Seeds', g.n_seeds, str(g.n_seeds), f'seed runs of {NAME[cid]} on the session split', g.runs)
        salt_macros(o, f'Sess{stem}Salt', e, f'{NAME[cid]}, days held out', g.runs)

    r2 = {net: e['mean']['R2_el7'] for net, (g, e, b) in others.items()}
    order = sorted(r2, key=r2.get, reverse=True)
    best = order[0]
    o.add('SessBest', r2[best], f3(r2[best]), f'highest 7-element mean R2 of the {len(r2)} baselines, days held out ({LABEL[best]})', others[best][0].runs)
    o.add('SessBestName', LABEL[best], LABEL[best], 'baseline with the highest 7-element mean R2, days held out')
    o.add('SessBaseLo', min(r2.values()), f3(min(r2.values())), 'lowest 7-element mean R2 of the baselines, days held out')
    o.add('SessBaseHi', r2[order[1]], f3(r2[order[1]]), f'second-highest 7-element mean R2 of the baselines, days held out ({LABEL[order[1]]}; the highest is SessBest)')
    d = {net: diff[net]['R2_el7'] for net in others}
    lo, hi = min(x['delta'] for x in d.values()), max(x['delta'] for x in d.values())
    o.add('SessDRange', [lo, hi], f'{lo:.2f} to {hi:.2f}'.replace('-', '$-$'), 'range over the baselines of (full model minus baseline), 7-element mean R2, days held out')
    worst = max(d, key=lambda k: d[k]['delta'])
    o.add('SessDWorst', d[worst]['delta'], ci_auto(d[worst]), f'full model minus the baseline with the largest difference ({LABEL[worst]})')
    nsig = sum(x['ci95'][0] > 0 for x in d.values())
    o.add('SessNsig', nsig, str(nsig), 'baselines whose interval of (full model minus baseline) lies above 0')
    o.add('SessNbase', len(d), str(len(d)), 'number of baselines on the session split')
    for name, value, what in (('SessGainBest', diff[best]['R2_el7']['delta'], f'over the baseline with the highest 7-element mean R2 ({LABEL[best]})'),
                              ('SessGainConc', diff['conconly']['R2_el7']['delta'], 'over the concentration-loss-only model'),
                              ('SessGainInit', diff['noinit']['R2_el7']['delta'], 'of the EDS-pretrained initialisation (full minus no init)'),
                              ('SessGainSteps', diff['conconly_init']['R2_el7']['delta'], 'of the step losses with the initialisation kept')):
        o.add(name, value, f2(value), f'gain in 7-element mean R2, days held out, {what}; rounded to two decimals')
        if value < 0: o.warnings.append(f'{name} is negative ({value:+.3f}): the sentence that calls it a gain must be rewritten')
    o.data['groups'] = groups
    o.data['strongest_by_R2_el7'] = best
    return o.result()


# ---------------------------------------------------------------- section: acquisition batch (SpearAug*, Mode*, numbers_aug22)
def acquisition_inputs(ctx):
    return ctx.files([ctx.ensembles[ENS7]['recipe'], ctx.ours['recipe'], ctx.ours['session'], ctx.base['convnext_tiny']['session']])


def acquisition_section(ctx):
    o = Out('acquisition')
    spec = ctx.ensembles[ENS7]['recipe']
    ens = ctx.group(ENS7 + ' members', 'recipe', spec, len(spec)).ensemble(ENS7)
    ids, P, Y = ens.pooled()
    Ps, Ys = P[0, :, :3], Y[:, :3]
    day = ctx.meta.col(ids, 'sem_date'); table = ctx.meta.col(ids, 'table'); mode = ctx.meta.col(ids, 'sem_signal')
    two = {d: float(spearmanr(Ps[day == d, NA_J], Ys[day == d, NA_J])[0]) for d in sorted(set(day)) if len(set(table[day == d])) > 1}
    o.data['within_day_spearman_NaHCO3'] = two
    for d, w in (('2021-08-16', 'Sixteen'), ('2021-08-19', 'Nineteen'), ('2021-08-23', 'Twentythree')):
        if d not in two:
            o.warnings.append(f'SpearAug{w}: {d} does not contain two recipe tables in these predictions'); continue
        o.add(f'SpearAug{w}', two[d], f2(two[d]), f'Spearman correlation of predicted and true NaHCO3 within {d}, 7-run ensemble, recipe split', spec)
    for m in ('SEI', 'BEC'):
        k = mode == m
        r = r2v(Ps[k], Ys[k])
        for j, key in enumerate(['na', 'ca', 'mg']):
            o.add(f'Mode{m}{key}', r[j], f2(r[j]), f'R2 of {SALTS[j]} on the {int(k.sum())} droplets imaged in {m} mode, 7-run ensemble, pooled', spec)

    # the fold that holds out 22 August (definitions of scripts/diag_aug22.py)
    split = ctx.splits['session']
    days = [sorted({str(d) for d in ctx.meta.col(f['test'], 'sem_date')}) for f in split.folds]
    k22 = [k for k, d in enumerate(days) if d == ['2021-08-22']]
    if len(k22) != 1:
        if not ctx.a.selftest: raise Missing(f'no unique session fold holding out 2021-08-22: {days}')
        o.warnings.append(f'self-test: no fold holds out exactly 2021-08-22 ({days}); the Aug macros are not computed')
        return o.result()
    k22 = k22[0]
    ses = ctx.group('Ours (single model)', 'session', ctx.ours['session'], EXPECT_SEEDS['ours'])
    rec = ctx.group('Ours (single model)', 'recipe', ctx.ours['recipe'], EXPECT_SEEDS['ours'])
    cnx = ctx.group(LABEL['convnext_tiny'], 'session', ctx.base['convnext_tiny']['session'], EXPECT_SEEDS['base'])

    def fold_stats(g, f):
        p, y = g.P[f][:, :, MG_J], g.Y[f][:, MG_J]
        out = [(np.abs(x - y).mean(), spearmanr(x, y)[0], r2v(x[:, None], y[:, None])[0], y.std()) for x in p]
        return np.mean(out, 0)
    stats = {}
    for tag_, g in (('Full', ses), ('ConvNeXt', cnx)):
        st = {f: fold_stats(g, f) for f in range(N_FOLDS)}
        other = [f for f in range(N_FOLDS) if f != k22]
        stats[tag_] = {f'fold{f}': dict(MAE=st[f][0], spearman=st[f][1], R2=st[f][2], sd_true=st[f][3]) for f in st}
        who = 'ours (single model)' if tag_ == 'Full' else LABEL['convnext_tiny']
        o.add(f'Aug{tag_}MAE', st[k22][0], f2(st[k22][0]), f'MAE of MgSO4 on the fold holding out 22 August, {who}, mean over seeds', g.runs)
        v = np.mean([st[f][0] for f in other])
        o.add(f'Aug{tag_}MAEother', v, f2(v), f'mean MAE of MgSO4 on the four other session folds, {who}', g.runs)
        o.add(f'Aug{tag_}Spear', st[k22][1], f2(st[k22][1]), f'Spearman correlation for MgSO4 on the 22 August fold, {who}', g.runs)
        o.add(f'Aug{tag_}Rsq', st[k22][2], f'{st[k22][2]:.1f}'.replace('-', '$-$'), f'R2 of MgSO4 on the 22 August fold, {who}', g.runs)
    sds = [st[f][3] for f in range(N_FOLDS) if f != k22]
    o.add('AugSd', st[k22][3], f2(st[k22][3]), 'SD of the true MgSO4 on the 22 August fold (mM)')
    o.add('AugSdOther', [min(sds), max(sds)], rng_txt(sds, 2), 'range of the SD of the true MgSO4 on the other session folds (mM)')
    o.data['fold_stats'] = stats

    def residuals(g):
        out = {}
        for f in range(N_FOLDS):
            e = g.P[f][:, :, MG_J].mean(0) - g.Y[f][:, MG_J]
            for sid, y, r in zip(g.ids[f], g.Y[f][:, MG_J], e):
                out.setdefault((str(ctx.meta.rows[str(sid)]['sem_date']), round(float(y), 2)), []).append(float(r))
        return out
    a, b = residuals(ses), residuals(rec)
    have = [l for l in (0.5, 0.75) if ('2021-08-22', l) in a and ('2021-08-22', l) in b]
    if len(have) != 2:
        if not ctx.a.selftest: raise Missing('22 August lacks droplets at 0.5 or 0.75 mM')
        o.warnings.append('self-test: 22 August lacks a level; AugResid macros are not computed')
        return o.result()
    held = float(np.mean([np.mean(a[('2021-08-22', l)]) for l in have]))
    cv = float(np.mean([np.mean(b[('2021-08-22', l)]) for l in have]))
    oth = [x for (d, l), v in a.items() if d != '2021-08-22' and l in (0.5, 0.75) for x in v]
    o.add('AugResidHeld', held, signed(held), 'mean over the 0.5 and 0.75 mM levels of the mean MgSO4 residual on 22 August with the day held out (seed-mean prediction)', ses.runs)
    o.add('AugResidCV', cv, signed(cv), 'the same for the droplets of 22 August under the recipe split (seed-mean prediction of all main_recipe seeds)', rec.runs)
    if oth:
        other = float(np.mean(oth))
        o.add('AugResidOther', other, signed(other), f'droplet mean of the residual of the other held-out days at 0.5 and 0.75 mM ({len(oth)} droplets), session split', ses.runs)
    return o.result()


# ---------------------------------------------------------------- section: reference models
def reference_inputs(ctx):
    return [ctx.extra / 'reference.json'] + ctx.files([ctx.ours['recipe']]) + ctx.files([STAGED_RUNS], ctx.tta, ('pred_test_tta.npz', 'metrics_tta.json'))


def read_json(path):
    if not Path(path).is_file(): raise Missing(f'missing {path}')
    return json.loads(Path(path).read_text())


def reference_section(ctx):
    o = Out('reference')
    ref = read_json(ctx.extra / 'reference.json')
    if not ctx.a.selftest and ref.get('part') != 'test': raise Missing(f"reference.json is a '{ref.get('part')}' output, not the test result")
    src = [str(ctx.extra / 'reference.json')]
    rows = {}
    for key, stem in (('reader', 'Rreader'), ('staged', 'RseqSingle')):
        for suffix, tail, tta in (('', '，8 倍增强', True), ('NoTTA', '，无增强', False)):
            g = ref['groups'].get(REFERENCE_LABELS[key] + tail)
            if g is None: raise Missing(f'reference.json lacks the group {REFERENCE_LABELS[key]}{tail}')
            m = g['mean']
            what = f"{'EDS reader (reads true EDS maps)' if key == 'reader' else 'staged pipeline, mean over 3 seeds'}, {'with' if tta else 'without'} 8-fold augmentation"
            o.add(stem + suffix, m['R2_el7'], f3(m['R2_el7']), f'7-element mean R2, fold mean: {what}', source=src)
            o.add(stem + suffix + 'Three', m['R2_mean3'], f3(m['R2_mean3']), f'3-salt mean R2: {what}', source=src)
            for j, s in enumerate(SALTS):
                o.add(stem + suffix + SK[j], m[f'R2_{s}'], f2(m[f'R2_{s}']), f'R2 of {s}: {what}', source=src)
                o.add(f'MAE{stem[1:]}{suffix}{SK[j]}', m[f'MAE_{s}'], f2(m[f'MAE_{s}']), f'MAE of {s} (mM): {what}', source=src)
            rows[f'{key}{suffix}'] = dict(label=f'{what}', n_seeds=g.get('n_seeds'), mean=m, hardness=dict(accuracy=m.get('hardness_acc')))
            if tta:
                d = ref['ours_minus_reference'][REFERENCE_LABELS[key] + tail]
                rows[key]['ours_minus_this'] = {k: d[k] for k in ('R2_mean3', 'R2_el7') if k in d}
    ours = ctx.group('Ours (single model)', 'recipe', ctx.ours['recipe'], EXPECT_SEEDS['ours'])
    st = ctx.group('Staged pipeline, 8-fold augmentation', 'recipe', STAGED_RUNS, 3, results=ctx.tta, fname='pred_test_tta.npz', marker='metrics_tta.json')
    R = recipe_resamples(ours.ids, ctx.a.n_boot)
    eo, bo = eb(ours, 'fold', R); es, bs = eb(st, 'fold', R)
    for k in ('R2_el7', 'R2_mean3'):
        key = REFERENCE_LABELS['staged'] + '，8 倍增强'
        if abs(es['mean'][k] - ref['groups'][key]['mean'][k]) > 1e-8:
            raise EvalError(f'staged pipeline: {k} recomputed from {ctx.tta} ({es["mean"][k]}) differs from reference.json ({ref["groups"][key]["mean"][k]})')
    sens = evaluate(st.ensemble(), 'fold')['mean']
    o.add('RseqEns', sens['R2_el7'], f3(sens['R2_el7']), 'staged pipeline, mean prediction of its 3 seeds with 8-fold augmentation: 7-element mean R2', st.runs)
    o.add('RseqEnsThree', sens['R2_mean3'], f3(sens['R2_mean3']), 'staged pipeline, 3-seed ensemble: 3-salt mean R2', st.runs)
    for name, k, label in (('DSeq', 'R2_el7', '7-element'), ('DSeqThree', 'R2_mean3', '3-salt')):
        d = difference(eo, bo, es, bs, k)
        o.add(name, d['delta'], ci_num(d), f'{label} mean R2: ours single model minus the staged pipeline (8-fold augmentation), recipe bootstrap', ours.runs + st.runs)
    o.data['rows'] = rows
    return o.result()


# ---------------------------------------------------------------- section: intermediate steps (metrics.json)
def steps_inputs(ctx):
    return ctx.files([ctx.ours['recipe']] + [v['recipe'] for _, v in ctx.controls.values()], fnames=('metrics.json',))


def run_metrics(ctx, spec, expect):
    """metrics.json of every run: mean over the folds that have a value, then mean over the runs."""
    complete, incomplete = discover(ctx.results, spec, 'metrics.json', marker=None)
    if incomplete or not complete: raise Missing(f'{spec}: metrics.json missing (incomplete {incomplete})')
    if expect and len(complete) != expect and not ctx.a.selftest: raise Missing(f'{spec}: {len(complete)} runs, {expect} expected')
    per_run = []
    for _, run in complete:
        ms = [json.loads((ctx.results / run / f'fold{k}' / 'metrics.json').read_text()) for k in range(N_FOLDS)]
        row = {}
        for key, get in STEP_KEYS:
            v = [get(m) for m in ms]
            v = [float(x) for x in v if ok(x)]
            row[key] = float(np.mean(v)) if v else None
        per_run.append(row)
    out = {}
    for key, _ in STEP_KEYS:
        v = [r[key] for r in per_run if r[key] is not None]
        out[key] = float(np.mean(v)) if v else None
    return dict(runs=[n for _, n in complete], mean=out, per_run=per_run)


def steps_section(ctx):
    o = Out('steps')
    M = {'full': run_metrics(ctx, ctx.ours['recipe'], EXPECT_SEEDS['ours'])}
    for _, items in ABLATIONS:
        for cid, _ in items:
            if cid not in ctx.controls: raise Missing(f'ablation {cid} is not configured')
            M[cid] = run_metrics(ctx, ctx.controls[cid][1]['recipe'], EXPECT_SEEDS['control'])

    def put(name, run, key, fmt, what):
        m = M[run]; v = m['mean'][key]
        o.add(name, v, fmt(v), f'{what}; metrics.json of the test folds, mean over folds, then over seeds', m['runs'])
    put('DropIoU', 'full', 'drop_iou', f2, 'droplet IoU of the main model against the training mask')
    put('MapRwhole', 'full', 'r_s4', f3, 'per-image Pearson r of the predicted maps, sigma 4, whole image (own 896 reference pooled to 224)')
    put('MapRin', 'full', 'r_in4', f2, 'per-image Pearson r inside the reference droplet, sigma 4, mean over elements')
    put('MapRraw', 'full', 'r_s0', f3, 'per-image Pearson r without smoothing, whole image')
    put('SeedP', 'full', 'seed_P', f2, 'seed precision of the main model')
    put('SeedR', 'full', 'seed_R', f2, 'seed recall of the main model')
    put('CellP', 'cellpose', 'seed_P', f2, 'seed precision with Cellpose seeds')
    put('CellR', 'cellpose', 'seed_R', f2, 'seed recall with Cellpose seeds')
    put('AreaR', 'full', 'area_r', f2, 'correlation of grown area with reference instance area')
    put('IoUgrown', 'full', 'iou_grown', f2, 'IoU of grown regions with the matched reference instance')
    put('IoUdisk', 'full', 'iou_disk_same_area', f2, 'IoU of a disk of the same area as each grown region (same model; the first submission took the fixed-disk ablation here, now IoUfixed)')
    put('IoUfixed', 'fixeddisk', 'iou_grown', f2, 'IoU of the regions of the fixed-disk ablation (radius 2.5 px at 448)')
    put('CompRgrown', 'full', 'comp_r_grown', f2, 'composition correlation of the grown regions')
    put('CompRdisk', 'full', 'comp_r_disk25', f2, 'composition correlation read from a disk of radius 2.5 (same model; the first submission took the fixed-disk ablation here, now CompRfixed)')
    put('CompRfixed', 'fixeddisk', 'comp_r_grown', f2, 'composition correlation of the regions of the fixed-disk ablation')
    put('PhaseBacc', 'full', 'phase_bacc', f2, 'phase balanced accuracy of the main model')
    put('PhaseProto', 'full', 'phase_proto', f2, 'balanced accuracy of the nearest-prototype rule on the same regions')
    extras = {'Conc': ('conconly', [('IoU', 'drop_iou', f2), ('MapR', 'r_s4', f2), ('SeedP', 'seed_P', f2), ('Area', 'area_r', f2), ('Phase', 'phase_bacc', f2)]),
              'NoMap': ('nomap', [('IoU', 'drop_iou', f2), ('SeedP', 'seed_P', f2), ('Area', 'area_r', f2), ('Phase', 'phase_bacc', f2)]),
              'NoCry': ('nocrystal', [('MapR', 'r_s4', f3), ('SeedP', 'seed_P', f2)]),
              'Disk': ('fixeddisk', [('MapR', 'r_s4', f3), ('SeedP', 'seed_P', f2), ('Area', 'area_r', f2), ('Phase', 'phase_bacc', f2)]),
              'Cell': ('cellpose', [('MapR', 'r_s4', f3), ('SeedP', 'seed_P', f2), ('Area', 'area_r', f2)]),
              'NoRad': ('noradial', [('MapR', 'r_s4', f3), ('Area', 'area_r', f2), ('Phase', 'phase_bacc', f2)]),
              'ConcInit': ('conconly_init', [('IoU', 'drop_iou', f2), ('Phase', 'phase_bacc', f2), ('SeedP', 'seed_P', f2), ('Area', 'area_r', f2), ('MapR', 'r_s4', f2)]),
              'NoInit': ('noinit', [('MapR', 'r_s4', f2), ('MapRin', 'r_in4', f2)]),
              'NoMapInit': ('nomap_init', [('MapR', 'r_s4', f2)])}
    keyword = dict(IoU='droplet IoU', MapR='map correlation (sigma 4, whole image)', MapRin='map correlation inside the droplet', SeedP='seed precision',
                   Area='area correlation', Phase='phase balanced accuracy')
    for tag, (run, items) in extras.items():
        for suffix, key, fmt in items:
            put(f'Abl{tag}{suffix}', run, key, fmt, f"{keyword[suffix]} of the ablation '{NAME[run]}'")
    put('AblNoMapR', 'nomap', 'r_s4', f2, f"map correlation (sigma 4, whole image) of the ablation '{NAME['nomap']}'")
    o.data['metrics'] = M
    return o.result()


# ---------------------------------------------------------------- section: identity outputs (iv_run.py)
def identity_runs(ctx):
    return [f"{ctx.ours['recipe']}_s{i}" for i in range(EXPECT_SEEDS['ours'])] if ctx.a.identity_runs is None else ctx.a.identity_runs


def identity_inputs(ctx):
    return [ctx.iv / r / f'fold{k}' / f for r in identity_runs(ctx) for k in range(N_FOLDS) for f in ('identity.npz', 'done.json')]


def load_identity(ctx, run):
    """per-droplet quantities of one run over its test folds."""
    split = ctx.splits['recipe']
    got = {k: [] for k in ('ids', 'n', 'frac', 'att', 'pos', 'prof_pred', 'prof_ref')}
    folds = []
    for k in range(N_FOLDS):
        d = ctx.iv / run / f'fold{k}'
        if not (d / 'identity.npz').is_file() or not (d / 'done.json').is_file():
            if ctx.a.selftest: continue
            raise Missing(f'{d}: identity.npz / done.json missing (iv_run.py)')
        done = json.loads((d / 'done.json').read_text())
        if not ctx.a.selftest and (done.get('part') != 'test' or not done.get('whole_fold') or not done.get('repro', {}).get('passed')):
            raise Missing(f'{d}: not a complete, reproduced test output of iv_run.py')
        with np.load(d / 'identity.npz') as z:
            Z = {x: z[x] for x in ('sample_ids', 'offsets', 'n_crystals', 'phase_frac', 'prof_pred', 'prof_ref', 'pi', 'r', 'area', 'att')}
        ids = [str(i) for i in Z['sample_ids']]
        if ctx.a.selftest:                                        # a subset of the test or validation droplets of the fold
            if not set(ids) <= set(split.folds[k]['test']) | set(split.folds[k]['val']): raise EvalError(f'{d}: droplets not in fold {k}')
        elif ids != split.folds[k]['test']:
            raise EvalError(f'{d}: droplets differ from the test fold {k}')
        off = Z['offsets']
        if len(off) != len(ids) + 1 or off[-1] != len(Z['att']) or not np.array_equal(np.diff(off), Z['n_crystals']):
            raise EvalError(f'{d}: crystal offsets inconsistent')
        att = np.full((len(ids), 3), np.nan); pos = np.full((len(ids), 3), np.nan)
        for i in range(len(ids)):
            s = slice(off[i], off[i + 1])
            if off[i + 1] == off[i]:
                continue
            pi, a_, r_, w = Z['pi'][s].astype(np.float64), Z['area'][s].astype(np.float64), Z['r'][s].astype(np.float64), Z['att'][s].astype(np.float64)
            att[i] = (w[:, None] * pi).sum(0)
            den = (a_[:, None] * pi).sum(0)
            pos[i] = np.where(den > 1e-6, (a_[:, None] * pi * r_[:, None]).sum(0) / np.maximum(den, 1e-6), np.nan)
        for key, v in (('ids', np.array(ids)), ('n', Z['n_crystals'].astype(np.float64)), ('frac', Z['phase_frac'].astype(np.float64)), ('att', att),
                       ('pos', pos), ('prof_pred', Z['prof_pred'].astype(np.float64)), ('prof_ref', Z['prof_ref'].astype(np.float64))):
            got[key].append(v)
        folds.append(k)
    if not folds: raise Missing(f'{ctx.iv}/{run}: no identity output')
    return {k: np.concatenate(v) for k, v in got.items()}, folds


def radial_r(pp, pt):
    """(N,10),(N,10): Pearson r per droplet of the two profiles, each divided by its mean over the 10 bins."""
    a = pp / np.maximum(pp.mean(1, keepdims=True), 1e-6); b = pt / np.maximum(pt.mean(1, keepdims=True), 1e-6)
    return np.array([pearsonr(x, y)[0] for x, y in zip(a, b) if x.std() > 0 and y.std() > 0])


def identity_stats(D, meta):
    Ys = meta.salts(D['ids'])
    out = {}
    out['radial_median_r'] = {e: float(np.median(radial_r(D['prof_pred'][:, i], D['prof_ref'][:, i]))) for i, e in enumerate(ELEMENTS)}
    out['phase_salt_spearman'] = {PHASES[k]: {s: float(spearmanr(Ys[:, j], D['frac'][:, k])[0]) for j, s in enumerate(SALTS)} for k in range(3)}
    pos = {}
    for k, ph in enumerate(PHASES):
        v = D['pos'][:, k]; v = v[np.isfinite(v)]
        q = np.percentile(v, [25, 50, 75]) if len(v) else [np.nan] * 3
        pos[ph] = dict(q25=float(q[0]), median=float(q[1]), q75=float(q[2]), n=int(len(v)))
    out['radial_position'] = pos
    out['seeds'] = dict(mean=float(D['n'].mean()), median=float(np.median(D['n'])), droplets_without_seed=int((D['n'] == 0).sum()))
    have = np.isfinite(D['att']).all(1)
    out['attention_by_phase'] = {ph: float(D['att'][have, k].mean()) for k, ph in enumerate(PHASES)}
    by = {}
    for j, s in enumerate(SALTS):
        by[s] = {}
        for level in LEVELS[s]:
            m = np.isclose(Ys[:, j], level)
            if not m.any(): continue
            a = m & have
            by[s][f'{level:g}'] = dict(n=int(m.sum()), seeds=float(D['n'][m].mean()),
                                       attention={ph: float(D['att'][a, k].mean()) if a.any() else float('nan') for k, ph in enumerate(PHASES)},
                                       phase_area_percent={ph: float(100 * D['frac'][m, k].mean()) for k, ph in enumerate(PHASES)})
    out['by_level'] = by
    return out


def tree_mean(trees):
    """mean over seeds of nested dicts of numbers."""
    t0 = trees[0]
    if isinstance(t0, dict):
        return {k: tree_mean([t[k] for t in trees]) for k in t0}
    return float(np.mean(trees))


def identity_section(ctx):
    o = Out('identity')
    runs = identity_runs(ctx)
    per, covered, ids0 = [], None, None
    for run in runs:
        D, folds = load_identity(ctx, run)
        if ids0 is None: ids0, covered = D['ids'], folds
        elif not np.array_equal(ids0, D['ids']): raise EvalError(f'{run}: other droplets than {runs[0]}')
        per.append(identity_stats(D, ctx.meta))
    st = tree_mean(per)
    o.data.update(runs=runs, n_droplets=int(len(ids0)), folds=covered, mean_over_seeds=st, per_seed=per)
    n = f'{len(ids0)} test droplets, identity forward pass, per seed, then mean over seeds'
    for e in ['Ca', 'S', 'Cl', 'O', 'Na', 'Mg', 'C']:
        v = st['radial_median_r'][e]
        o.add(f'Rad{e}', v, f2(v), f'median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS {e} maps (EDS smoothed sigma 2 at 448); {n}', runs)
    for name, ph, s in (('PhaseGypCa', 'gypsum', 'CaCl2'), ('PhaseHalNa', 'halite', 'NaHCO3'), ('PhaseGypNa', 'gypsum', 'NaHCO3')):
        v = st['phase_salt_spearman'][ph][s]
        o.add(name, v, f2(v), f'Spearman correlation of the predicted {ph} area share (sum of area x probability over the soft droplet area, the head input) with the {s} level; {n}', runs)
    for name, ph in (('AttGyp', 'gypsum'), ('AttHal', 'halite'), ('AttOther', 'other')):
        v = st['attention_by_phase'][ph]
        o.add(name, v, pct(v), f'attention mass on {ph} (sum of attention x phase probability), mean over droplets with crystals; {n}', runs)
    for stem, ph in (('ZoomRgyp', 'gypsum'), ('ZoomRhal', 'halite'), ('PosOther', 'other')):
        p = st['radial_position'][ph]
        o.add(stem, p['median'], f2(p['median']), f'median over droplets of the area-weighted radial position of predicted {ph}; {n}', runs)
        o.add(f'{stem}IQR', [p['q25'], p['q75']], f"{p['q25']:.2f}--{p['q75']:.2f}", f'interquartile range of that position, {ph}; {n}', runs)
    o.add('SeedsMean', st['seeds']['mean'], f"{st['seeds']['mean']:.0f}", f'mean number of seeds per droplet; {n}', runs)
    o.add('SeedsMedian', st['seeds']['median'], f"{st['seeds']['median']:.0f}", f'median number of seeds per droplet; {n}', runs)
    by = st['by_level']

    def at(salt, level, *key):
        node = by[salt].get(f'{level:g}')
        if node is None: raise Missing(f'no droplet at {salt} {level} mM in the identity outputs')
        for k in key: node = node[k]
        return node

    def endpoints(stem, salt, fmt, what, *key):
        lo, hi = LEVELS[salt][0], LEVELS[salt][-1]
        for suffix, level in (('Lo', lo), ('Hi', hi)):
            v = at(salt, level, *key)
            o.add(stem + suffix, v, fmt(v), f'{what} at {salt} = {level} mM; {n}', runs)
    try:
        endpoints('ZoomSeedCa', 'CaCl2', lambda v: f'{v:.0f}', 'mean seeds per droplet', 'seeds')
        endpoints('ZoomAttCa', 'CaCl2', f2, 'mean attention mass on gypsum', 'attention', 'gypsum')
        endpoints('ZoomAttMg', 'MgSO4', f2, 'mean attention mass on gypsum', 'attention', 'gypsum')
        pf = lambda v: f'{v:.1f}\\%'
        endpoints('ZoomGypCa', 'CaCl2', pf, 'mean predicted gypsum area (% of the soft droplet area)', 'phase_area_percent', 'gypsum')
        endpoints('ZoomGypMg', 'MgSO4', pf, 'mean predicted gypsum area (% of the soft droplet area)', 'phase_area_percent', 'gypsum')
        endpoints('ZoomHalNa', 'NaHCO3', pf, 'mean predicted halite area (% of the soft droplet area)', 'phase_area_percent', 'halite')
        endpoints('ZoomGypNa', 'NaHCO3', pf, 'mean predicted gypsum area (% of the soft droplet area)', 'phase_area_percent', 'gypsum')
        seeds_mg = [v['seeds'] for v in by['MgSO4'].values()]
        o.add('ZoomSeedMgLo', min(seeds_mg), f'{min(seeds_mg):.0f}', f'smallest of the seed-averaged mean seed counts over the five MgSO4 levels; {n}', runs)
        o.add('ZoomSeedMgHi', max(seeds_mg), f'{max(seeds_mg):.0f}', f'largest of the seed-averaged mean seed counts over the five MgSO4 levels; {n}', runs)
    except Missing as e:
        if not ctx.a.selftest: raise
        o.warnings.append(f'self-test: {e}')
    return o.result()


# ---------------------------------------------------------------- sections: results of other amendment-14 scripts
def fidelity_inputs(ctx):
    return [ctx.extra / 'map_fidelity.json']


def fidelity_section(ctx):
    o = Out('fidelity')
    path = ctx.extra / 'map_fidelity.json'
    d = read_json(path)
    if not ctx.a.selftest and (d.get('part') != 'test' or d.get('limit') or d.get('folds') != list(range(N_FOLDS)) or d.get('old_check_passed') is False):
        raise Missing(f'{path}: not the complete test result with a passed old-algorithm check')
    G = d['groups']
    avg = lambda g, key: float(np.mean([G[g][key][e]['S4']['mean'] for e in ELEMENTS]))
    src = [str(path)]
    for name, g, key, what in (('MapRwholeCommon', 'main', 'r_full', 'main model, whole image'), ('MapRinCommon', 'main', 'r_in', 'main model, inside the droplet'),
                               ('MapRstand', 'pre896', 'r_full', 'map-only pretraining model (896), whole image'),
                               ('MapRstandIn', 'pre896', 'r_in', 'map-only pretraining model (896), inside the droplet'),
                               ('MapRstandSmall', 'pre448', 'r_full', 'map-only pretraining model (448), whole image'),
                               ('MapRstandSmallIn', 'pre448', 'r_in', 'map-only pretraining model (448), inside the droplet')):
        if g not in G:
            if not ctx.a.selftest: raise Missing(f'{path}: group {g} missing')
            o.warnings.append(f'self-test: {path} has no group {g}'); continue
        v = avg(g, key)
        o.add(name, v, f3(v), f'per-image Pearson r, sigma 4, mean over elements, against the common 448-px reference pooled to 224 (protocol 3.3); {what}', source=src)
    o.data['sigma4'] = {g: {k: {e: G[g][k][e]['S4'] for e in ELEMENTS} for k in ('r_full', 'r_in')} for g in G}
    return o.result()


def levels_inputs(ctx):
    return [ctx.extra / 'levels.json']


def levels_section(ctx):
    o = Out('levels')
    path = ctx.extra / 'levels.json'
    d = read_json(path)
    if not ctx.a.selftest and (d.get('selftest') or d.get('part') != 'test' or d.get('n_boot') != N_BOOT):
        raise Missing(f'{path}: not the formal test result')
    objs = d['splits']['recipe']['objects']
    if 'ours_ens' not in objs: raise Missing(f'{path}: no 7-run ensemble')
    e = objs['ours_ens']
    cov = e['coverage']['droplet']['90']
    src = [str(path)]
    for j, s in enumerate(SALTS):
        v = cov[s]['width_mM'] / 2
        o.add(f'Conf{SK[j]}', v, f2(v), f'half width (mM) of the 90% cross-fold split-conformal interval of {s}, single droplets, 7-run ensemble (protocol 3.2)', e['runs'], src)
    c = [cov[s]['coverage'] for s in SALTS]
    o.add('ConfCov', [min(c), max(c)], rng_txt(c, 2), 'range over the salts of the empirical coverage of the 90% intervals, 7-run ensemble', e['runs'], src)
    for name, salt, level, sign, what in (('BiasMgTop', 'MgSO4', '2', -1, 'under-estimation (true minus predicted) at 2 mM'),
                                          ('BiasCaTop', 'CaCl2', '2', -1, 'under-estimation (true minus predicted) at 2 mM'),
                                          ('BiasMgLow', 'MgSO4', '0.25', 1, 'over-estimation (predicted minus true) at 0.25 mM')):
        node = e['levels'][salt].get(level)
        if node is None:
            if not ctx.a.selftest: raise Missing(f'{path}: no level {level} of {salt}')
            continue
        v = sign * node['bias']
        o.add(name, v, f2(v), f'7-run ensemble, {salt}: mean {what}', e['runs'], src)
        if v < 0: o.warnings.append(f'{name} is negative ({v:+.3f}): the direction of the bias in the text must be rewritten')
    o.data.update(ensemble_R2=e['R2'], ensemble_levels=e['levels'], ensemble_coverage=e['coverage'])
    return o.result()


def cost_inputs(ctx):
    return [ctx.extra / 'cost_rev.json']


def cost_section(ctx):
    o = Out('cost')
    path = ctx.extra / 'cost_rev.json'
    d = read_json(path)
    if not ctx.a.selftest and d.get('selftest'): raise Missing(f'{path}: a self-test output (CPU), not the timing on the GPU')
    T = {r['key']: r for r in d['timing']}
    busy = sorted(k for k, r in T.items() if r.get('gpu_busy_before'))
    if busy: o.warnings.append(f'{len(busy)} timings were taken while the GPU was not idle (protocol 4.4 asks for an exclusive GPU), e.g. {busy[:3]}')
    src = [str(path)]
    gpu = T['main_single'].get('settings', {}).get('gpu')
    m = T['main_single']
    o.add('ParamsM', m['params']['total'] / 1e6, f"{m['params']['total'] / 1e6:.1f}", 'parameters of one main model (millions)', source=src)
    o.add('ParamsUnet', m['params']['unet'] / 1e6, f"{m['params']['unet'] / 1e6:.1f}", 'parameters of its U-Net (millions)', source=src)
    o.add('ParamsSem', m['params']['sem_backbone'] / 1e6, f"{m['params']['sem_backbone'] / 1e6:.1f}", 'parameters of the SEM-branch backbone (millions)', source=src)
    o.add('InferMs', m['ms']['median'], f"{m['ms']['median']:.0f}", f'median ms per image, one model, one forward pass at 896, batch 1, {gpu}', source=src)
    o.add('InferMsTta', T['main_tta8']['ms']['median'], f"{T['main_tta8']['ms']['median']:.0f}", 'median ms per image, one model with 8-fold augmentation (as evaluated)', source=src)
    for name, key, what in (('InferEnsS', 'ensemble7_single', 'without augmentation'), ('InferEnsSTta', 'ensemble7_tta8', 'with 8-fold augmentation (as evaluated)')):
        o.add(name, T[key]['ms']['median'] / 1000, f"{T[key]['ms']['median'] / 1000:.2f}", f'median s per image, 7-run ensemble run one member after another, {what}', source=src)
    bs = [r for k, r in T.items() if k.startswith('base_') and k.endswith('_single')]
    if len(bs) != 11 and not ctx.a.selftest: raise Missing(f'{path}: {len(bs)} of 11 baselines timed')
    p = [r['params']['total'] / 1e6 for r in bs]; ms = [r['ms']['median'] for r in bs]
    o.add('BaseParams', [min(p), max(p)], rng_txt(p), f'range of the parameters (millions) of the {len(bs)} SEM-only baselines', source=src)
    o.add('BaseMs', [min(ms), max(ms)], rng_txt(ms), f'range of the median ms per image (one forward pass) of the {len(bs)} baselines', source=src)
    tr = {r['group']: r for r in d['training']['table']}
    g = tr.get('本模型，按配方')
    if not g or not g.get('n_fold_runs'):
        if not ctx.a.selftest: raise Missing(f'{path}: no training times of the main model')
        o.warnings.append('self-test: no training times of the main model')
    else:
        jobs = g.get('jobs_on_card')
        note = f"; median {jobs['median']:.1f} jobs shared the card" if jobs else ''
        o.add('TrainMin', g['train_minutes_per_fold']['median'], f"{g['train_minutes_per_fold']['median']:.0f}", f'median minutes per fold of the main model from train.log{note}', source=src)
        o.add('EpochSec', g['seconds_per_epoch']['median'], f"{g['seconds_per_epoch']['median']:.0f}", f'median seconds per epoch of the main model{note}', source=src)
        if jobs:
            o.add('TrainShared', jobs['median'], f"{jobs['median']:.1f}", 'median number of training jobs on the same card while a fold of the main model trained', source=src)
    o.data['timing'] = {k: dict(params=r['params'], ms=r['ms']) for k, r in T.items()}
    return o.result()


def primary_inputs(ctx):
    return [ctx.eval / 'primary.json']


def primary_section(ctx):
    o = Out('primary')
    path = ctx.eval / 'primary.json'
    if not path.is_file() and ctx.a.selftest: path = ctx.eval / 'primary_provisional.json'
    d = read_json(path)
    if d.get('provisional') and not ctx.a.selftest: raise Missing(f'{path} is provisional: {d["provisional"]}')
    src = [str(path)]
    for tag, T in (('recipe', 'Recipe'), ('session', 'Session')):
        e = d['splits'].get(tag, {})
        if 'primary' not in e: raise Missing(f'{path}: split {tag} was skipped')
        use_nested = e['reported']['source'] == 'nested'
        node = e['nested'] if use_nested else e
        diff = node['difference'] if use_nested else e['primary']
        sb = e['baselines'][e['strongest']]
        o.add(f'PrimOurs{T}', node['ours']['mean']['R2_mean3'], f3(node['ours']['mean']['R2_mean3']),
              f"primary comparison, {tag}: 3-salt mean R2 of our single model ({'nested per-fold selection' if use_nested else 'global selection'})", source=src)
        o.add(f'PrimBase{T}', sb['mean']['R2_mean3'], f3(sb['mean']['R2_mean3']), f"primary comparison, {tag}: strongest baseline on the test set ({e['strongest_label']})", source=src)
        o.add(f'PrimName{T}', e['strongest_label'], e['strongest_label'], f'primary comparison, {tag}: name of the strongest baseline', source=src)
        o.add(f'PrimD{T}', diff['delta'], ci_num(diff), f'primary comparison, {tag}: ours minus strongest baseline, 3-salt mean R2, 95% recipe bootstrap', source=src)
        o.add(f'PrimClaim{T}', e['reported']['claim'], e['reported']['claim'], f'primary comparison, {tag}: claim of the protocol table (section 4)', source=src)
        for j, s in enumerate(SALTS):
            o.add(f'Strong{T}{SK[j]}', sb['mean'][f'R2_{s}'], f2(sb['mean'][f'R2_{s}']), f'R2 of {s} of the strongest baseline, {tag}', source=src)
            o.add(f'MAEstrong{T}{SK[j]}', sb['mean'][f'MAE_{s}'], f2(sb['mean'][f'MAE_{s}']), f'MAE of {s} of the strongest baseline, {tag}', source=src)
        o.data[tag] = dict(strongest=e['strongest'], ours_R2_mean3=e['ours']['mean']['R2_mean3'], reported=e['reported'])
    return o.result()


def shape_inputs(ctx):
    return sorted(ctx.targets.glob('*.npz'))


def shape_section(ctx):
    import cv2
    o = Out('shape')
    files = sorted(ctx.targets.glob('*.npz'))
    if len(files) != 625: raise Missing(f'{ctx.targets}: {len(files)} droplet targets, 625 expected')
    n = 0
    for f in files:
        with np.load(f) as z:
            m = (z['drop_hull'] > 0).astype(np.uint8)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnt: continue
        c = max(cnt, key=cv2.contourArea); A, Pm = cv2.contourArea(c), cv2.arcLength(c, True)
        (w, h) = cv2.minAreaRect(c)[1]
        circ = 4 * np.pi * A / max(Pm, 1) ** 2; ar = min(w, h) / max(max(w, h), 1)
        n += bool(circ >= 0.85 and ar >= 0.92)
    o.add('NRound', n, str(n), 'droplets of the 625 with circularity >= 0.85 and aspect >= 0.92 of the training droplet mask (definition of scripts/droplet_shape.py, revision masks)', source=[str(ctx.targets)])
    return o.result()


def extra_inputs(ctx):
    if not ctx.a.extra_macros: return []
    path = Path(ctx.a.extra_macros).resolve()
    spec = json.loads(path.read_text())
    return [path] + sorted({(ROOT / e['file']).resolve() for e in spec})


def pick(node, path, where):
    for step in path:
        if isinstance(step, dict):                             # select the one list entry with these field values
            hit = [x for x in node if all(x.get(k) == v for k, v in step.items())]
            if len(hit) != 1: raise EvalError(f'{where}: {len(hit)} entries match {step}')
            node = hit[0]
        elif isinstance(node, list):
            node = node[int(step)]
        else:
            if step not in node: raise EvalError(f'{where}: key {step!r} not found (have {list(node)[:12]})')
            node = node[step]
    return node


EXTRA_FORMATS = {'f2': f2, 'f3': f3, 'int': lambda v: f'{v:.0f}', 'pct0': pct, 'pct1': lambda v: pct(v, 1), 'str': str,
                 'signed2': signed, 'signed3': lambda v: signed(v, 3)}


def extra_section(ctx):
    """--extra_macros file: [{"name": "IvGCaMg", "file": "results/rev_eval_extra/interventions.json",
    "path": ["swap", "main_recipe", "leakage", "G_CaMg"], "format": "ci3", "definition": "..."}]. path elements are keys,
    list indices or {field: value} selectors of one list entry; format ci3 takes a dict with value or delta and ci95."""
    o = Out('extra')
    if not ctx.a.extra_macros: return o.result()
    for e in json.loads(Path(ctx.a.extra_macros).read_text()):
        f = (ROOT / e['file']).resolve()
        d = read_json(f)
        if d.get('provisional') and not ctx.a.selftest: raise Missing(f'{f} is marked provisional')
        v = pick(d, e['path'], f"{e['name']} ({f.name})")
        if e['format'] in ('ci3', 'ci2'):
            k = int(e['format'][-1])
            point = v['delta'] if 'delta' in v else v['value']
            tex = f"{point:.{k}f} [{v['ci95'][0]:.{k}f}, {v['ci95'][1]:.{k}f}]".replace('-', '$-$')
        else:
            tex = EXTRA_FORMATS[e['format']](v)
        o.add(e['name'], v, tex, e['definition'], source=[str(f), json.dumps(e['path'], ensure_ascii=False)])
    return o.result()


SECTIONS = [('recipe', recipe_inputs, recipe_section), ('session', session_inputs, session_section), ('acquisition', acquisition_inputs, acquisition_section),
            ('reference', reference_inputs, reference_section), ('steps', steps_inputs, steps_section), ('identity', identity_inputs, identity_section),
            ('fidelity', fidelity_inputs, fidelity_section), ('levels', levels_inputs, levels_section), ('cost', cost_inputs, cost_section),
            ('primary', primary_inputs, primary_section), ('shape', shape_inputs, shape_section), ('extra', extra_inputs, extra_section)]


def signature(ctx, name, files):
    stat = []
    for f in files:
        try:
            s = os.stat(f); stat.append((str(f), s.st_size, s.st_mtime_ns))
        except FileNotFoundError:
            stat.append((str(f), None, None))
    opts = dict(n_boot=ctx.a.n_boot, selftest=ctx.a.selftest, split={t: [str(s.path), sha256(s.path)] for t, s in ctx.splits.items()},
                meta=str(ctx.meta.path), identity_runs=ctx.a.identity_runs, config=ctx.cfg)
    blob = json.dumps([sha256(__file__), sha256(ROOT / 'scripts/rev/eval_common.py'), name, opts, stat], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------- macro files of the manuscript
def brace_body(text, i):
    """text[i] == '{' -> (content, index after the closing brace)."""
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c == '{' and text[j - 1] != '\\': depth += 1
        elif c == '}' and text[j - 1] != '\\':
            depth -= 1
            if depth == 0: return text[i + 1:j], j + 1
    raise EvalError(f'unbalanced braces near {text[i:i + 40]!r}')


def strip_comments(text):
    return '\n'.join(re.sub(r'(?<!\\)%.*', '', l) for l in text.splitlines())


DEF = re.compile(r'\\(newcommand|renewcommand|providecommand|DeclareRobustCommand)\*?\s*(?:\{\s*\\([A-Za-z@]+)\s*\}|\\([A-Za-z@]+))\s*(?:\[\d\])?(?:\[[^\]]*\])?\s*(?=\{)')
DEF2 = re.compile(r'\\(def|edef|gdef|xdef)\s*\\([A-Za-z@]+)(?![A-Za-z@])[^{}\n]*(?=\{)')      # \def\name<parameters>{body}
LET = re.compile(r'\\(let)\s*\\([A-Za-z@]+)(?![A-Za-z@])\s*=?\s*(\\[A-Za-z@]+|[^\s\\])')


def definitions(text):
    """[(kind, name, body)] of the macro definitions in a (comment-free) TeX source."""
    out = []
    for m in DEF.finditer(text):
        body, _ = brace_body(text, m.end())
        out.append((m.group(1), m.group(2) or m.group(3), body))
    for m in DEF2.finditer(text):
        body, _ = brace_body(text, m.end())
        out.append((m.group(1), m.group(2), body))
    out += [(m.group(1), m.group(2), m.group(3)) for m in LET.finditer(text)]
    return out


def old_macros(manuscript):
    """every macro of the three number files and the inline Zoom macros of main.tex -> [(file, name, tex)]."""
    out = []
    for f in OLD_FILES:
        p = manuscript / f
        if not p.is_file(): raise Missing(f'old macro file {p} not found')
        out += [(f, name, body) for _, name, body in definitions(strip_comments(p.read_text()))]
    main = manuscript / 'main.tex'
    if not main.is_file(): raise Missing(f'{main} not found')
    out += [('main.tex (inline)', name, body) for kind, name, body in definitions(strip_comments(main.read_text())) if name.startswith('Zoom')]
    return out


def inventory(ctx, macros):
    rows, unresolved = [], []
    for f, name, body in old_macros(ctx.manuscript):
        r = dict(macro=name, file=f, old=body)
        inline = f.startswith('main.tex')
        if name == 'pend':
            r.update(status='format', note='layout macro, not a number; written unchanged into numbers_rev.tex and already defined in main.tex')
        elif name in macros:
            r.update(status='new', new=macros[name]['tex'], source=macros[name]['source']['definition'], section=macros[name]['source']['section'])
            if inline: r['note'] = 'the inline definition must be removed from main.tex; numbers_rev.tex defines the macro'
        elif name in (INLINE_DELETED if inline else DELETED):
            r.update(status='deleted', note=(INLINE_DELETED if inline else DELETED)[name])
        else:
            r.update(status='UNRESOLVED', note='no new source was produced for this macro')
            unresolved.append(f'{f}: \\{name}')
        rows.append(r)
    clash = sorted(n for n in set(macros) & (set(DELETED) | set(INLINE_DELETED))
                   if not (n in REVIVABLE and macros[n]['source']['section'] == 'extra'))
    if clash: unresolved.append(f'macros both produced and listed as deleted: {clash}')
    return rows, unresolved


def inventory_md(rows):
    n = {s: sum(r['status'] == s for r in rows) for s in ('new', 'deleted', 'format', 'UNRESOLVED')}
    md = ['# 宏清点（第一次投稿稿件的每个数据宏）', '',
          f"共 {len(rows)} 个宏：有新来源 {n['new']} 个，删除 {n['deleted']} 个，排版宏 {n['format']} 个，尚无来源 {n['UNRESOLVED']} 个。", '']
    for f in OLD_FILES + ['main.tex (inline)']:
        sub = [r for r in rows if r['file'] == f]
        md += [f'## {f}（{len(sub)} 个）', '', md_table(['宏', '旧值', '处理', '新值', '新来源或删除理由'],
               [[f"`\\{r['macro']}`", (r['old'] or '').replace('|', '\\|'), {'new': '新来源', 'deleted': '删除', 'format': '保留（排版）', 'UNRESOLVED': '缺来源'}[r['status']],
                 (r.get('new') or '').replace('|', '\\|'), (r.get('source') or r.get('note') or '').replace('|', '\\|')] for r in sub])]
    return '\n'.join(md) + '\n'


# ---------------------------------------------------------------- check of the revised manuscript
COMMON_TEX = """documentclass usepackage input include begin end section subsection subsubsection paragraph subparagraph title author date
maketitle label ref eqref pageref cite citet citep nocite bibliography bibliographystyle appendix item itemize enumerate caption captionof
includegraphics centering raggedright raggedleft small footnotesize scriptsize tiny normalsize large Large LARGE huge Huge textbf textit
texttt textsc textrm textsf emph underline mathrm mathbf mathit mathsf mathcal mathbb boldsymbol bm text textsuperscript textsubscript
frac dfrac tfrac sum prod int partial nabla infty alpha beta gamma delta epsilon varepsilon zeta eta theta iota kappa lambda mu nu xi pi rho
sigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega pm mp times div cdot cdots ldots dots le leq ge
geq ll gg ne neq approx sim simeq equiv propto to rightarrow leftarrow leftrightarrow Rightarrow longrightarrow mapsto uparrow downarrow in
notin subset cup cap forall exists max min arg log exp ln sin cos tan lim sup inf det Pr hat bar tilde vec dot overline underbrace overbrace
left right big Big bigl bigr Bigl Bigr biggl biggr langle rangle lVert rVert lvert rvert Vert vert mid parallel circ prime degree qquad quad
hspace vspace smallskip medskip bigskip noindent indent par newline linebreak pagebreak newpage clearpage hline cline toprule midrule
bottomrule cmidrule multicolumn multirow tabcolsep arraystretch resizebox scalebox textwidth linewidth columnwidth paperwidth textheight
setlength addtolength renewcommand newcommand providecommand newenvironment def let makeatletter makeatother color textcolor definecolor
url href hyperref footnote footnotemark footnotetext thanks and item bibitem protect ensuremath mbox hbox vbox fbox parbox minipage
checkmark dagger ddagger star ast S P copyright textregistered texttimes textpm textminus textdegree LaTeX TeX today thepage pagenumbering
topfraction dbltopfraction textfraction floatpagefraction dblfloatpagefraction fontsize selectfont flushfloats multicols
displaystyle textstyle scriptstyle nonumber notag tag intertext substack operatorname limits nolimits stackrel overset underset sqrt
widehat widetilde phantom vphantom hphantom rule strut sloppy emergencystretch looseness abstract keywords firstletter""".split()


def tex_sources(main):
    """main.tex and everything it inputs (relative to its folder) -> {path: comment-free text}, list of input names."""
    seen, inputs, todo = {}, [], [Path(main).resolve()]
    base = Path(main).resolve().parent
    while todo:
        p = todo.pop()
        if p in seen: continue
        text = strip_comments(p.read_text())
        seen[p] = text
        for m in re.finditer(r'\\(?:input|include)\s*\{([^}]+)\}', text):
            name = m.group(1).strip()
            inputs.append(name)
            q = base / (name if name.endswith('.tex') else name + '.tex')
            if Path(name).name.replace('.tex', '') == 'numbers_rev':
                continue                                       # the generated file itself
            if not q.is_file(): raise EvalError(f'{p}: input file {q} not found')
            todo.append(q.resolve())
    return seen, inputs


def check_revised(revised, macros, old_names, manuscript, known_extra=()):
    """-> (errors, warnings) of the revised manuscript: every number macro it uses must come from numbers_rev."""
    sources, inputs = tex_sources(revised)
    errors, warnings = [], []
    for name in inputs:
        if Path(name).name.replace('.tex', '') in [f[:-4] for f in OLD_FILES]:
            errors.append(f'the revised manuscript inputs {name}: first-submission numbers; use numbers_rev')
    if not any(Path(n).name.replace('.tex', '') == 'numbers_rev' for n in inputs):
        errors.append('the revised manuscript does not \\input{numbers_rev}')
    # the tables of the first submission hold typed numbers: neither their generated files nor copies of their content may be input
    old_tables = {''.join(strip_comments((Path(manuscript) / f).read_text()).split()) for f in OLD_TABLES if (Path(manuscript) / f).is_file()}
    for p, text in sources.items():
        if p != Path(revised).resolve() and p.name not in OLD_FILES and (OLD_GENERATED.search(p.read_text()) or ''.join(text.split()) in old_tables):
            errors.append(f'the revised manuscript inputs {p.name}: a table or number file of the first submission; use tab_*_rev.tex and numbers_rev.tex')
    # commands the first-submission manuscript compiles with are LaTeX / class commands (its number macros excluded)
    known = set(COMMON_TEX) | set(known_extra)
    for p in sorted(Path(manuscript).glob('*.tex')):
        if p.name not in OLD_FILES: known |= set(re.findall(r'\\([A-Za-z@]+)', strip_comments(p.read_text())))
    known -= set(old_names) - {'pend'}
    local = {}
    for p, text in sources.items():
        if p.name in OLD_FILES or p.name == 'numbers_rev.tex': continue
        for kind, name, body in definitions(text):
            local.setdefault(name, []).append((p.name, kind, body))
    for name, defs in local.items():
        for fname, kind, body in defs:
            if name == 'pend': continue
            if kind in ('renewcommand', 'def', 'edef', 'gdef', 'xdef', 'let'):
                if name in macros or name in old_names:
                    errors.append(f'{fname}: \\{name} is redefined locally (\\{kind}); number macros come from numbers_rev.tex only')
                    continue
                if name in known: continue                       # layout settings of LaTeX / the class, e.g. \topfraction
            elif name in macros and kind != 'providecommand':
                errors.append(f'{fname}: \\{name} is defined locally and also by numbers_rev.tex')
                continue
            rest = re.sub(r'\\(?:ensuremath|mathrm)\s*\{(?:[^{}]|\{[^{}]*\})*\}', '', body or '')
            rest = re.sub(r'[\^_]\{?-?\d+\}?|#\d', '', rest)
            if re.search(r'\d', rest):
                errors.append(f'{fname}: \\{name} = {{{body}}} is a number typed by hand; it has no source')
    used = {}
    for p, text in sources.items():
        if p.name in OLD_FILES: continue
        for m in re.finditer(r'(?<!\\)(?:\\\\)*\\([A-Za-z@]+)', text):
            used.setdefault(m.group(1), set()).add(p.name)
    for name, where in sorted(used.items()):
        if name in macros and missing_value(macros[name]['tex']):
            errors.append(f'\\{name} (used in {", ".join(sorted(where))}) has a source but no value ({macros[name]["tex"]})')
        if name in macros or name == 'pend': continue
        loc = ', '.join(sorted(where))
        if name in old_names:
            errors.append(f'\\{name} (used in {loc}) is a first-submission number macro without a new source')
        elif name not in local and name not in known:
            errors.append(f'\\{name} (used in {loc}) has no source: not in numbers_rev, not defined in the manuscript, not a known LaTeX command (add real commands with --known)')
    unused = sorted(n for n in macros if n not in used)
    warnings.append(f'{len(macros) - len(unused)} of {len(macros)} generated macros are used by the revised manuscript')
    return errors, warnings


# ---------------------------------------------------------------- tables
def tables(S, macros):
    """LaTeX bodies and a markdown version of the main, session, step and ablation tables."""
    out, md = {}, ['# 修订稿表格（由 manuscript_numbers.py 生成，勿手改）', '']
    head = ['model', 'seeds'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS] + ['R2 3 salts', 'Δ R2 3 salts, row − ours [95% CI]', 'R2 7 el.', 'hardness acc.']
    cost = S.get('cost', {}).get('data', {}).get('timing', {})
    tex_label = lambda s: s.replace('_', '\\_').replace('&', '\\&')
    for tag, key, fname in (('recipe', 'recipe', 'tab_main_rev.tex'), ('session', 'session', 'tab_session_rev.tex')):
        if key not in S: continue
        G = S[key]['data']['groups']
        rows = []
        ours = G['Ours (single model)']
        base = sorted([g for g in G.values() if g.get('kind') == 'baseline'], key=lambda g: -g['mean']['R2_mean3'])
        block = [('SEM-only regressors', [(g['label'], g) for g in base])]
        if tag == 'recipe' and 'reference' in S:
            r = S['reference']['data']['rows']
            block.append(('EDS-supervised during training', [('Staged U-Net $\\to$ regressor', r['staged']), ('Ours, single model', ours)]))
            block.append(('Reference that reads true EDS maps at test time', [('EDS reader', r['reader'])]))
        else:
            ctr = [g for g in G.values() if g.get('kind') == 'control']
            block.append(('Ours and controls', [(g['label'], g) for g in ctr] + [('Ours, single model', ours)]))
        ens = [g for g in G.values() if 'ensemble' in g['label'].lower() and 'train+val' not in g['label']]
        if tag == 'recipe' and ens:
            block.append(('7-run ensembles (3 train + 4 train+val)', [(g['label'], g) for g in ens]))
        tex = []
        for title, items in block:
            tex.append('\\midrule\n\\multicolumn{%d}{@{}l}{\\emph{%s}}\\\\' % (14 if tag == 'recipe' else 12, title))
            for lab, g in items:
                m = g['mean']
                d = g.get('ours_minus_this') or g.get('ensemble_minus_this')
                dtxt = ci_auto(flip(d['R2_mean3'])) if d else '--'
                acc = (g.get('hardness') or {}).get('accuracy')
                cells = [str(g.get('n_seeds') or '--') if 'ensemble' not in lab.lower() else '7 runs'] + [f2(m[f'R2_{s}']) for s in SALTS] + [f2(m[f'MAE_{s}']) for s in SALTS] + \
                        [f3(m['R2_mean3']), dtxt, f3(m['R2_el7']), '--' if not ok(acc) else f'{100 * acc:.0f}']
                rows.append([f'{tag}: {lab}'] + cells)
                if tag == 'recipe':
                    net = g.get('net')
                    key_ = f'base_{net}_single' if net else ('main_single' if lab == 'Ours, single model' else ('staged_single' if lab.startswith('Staged') else None))
                    c = cost.get(key_) if key_ else None
                    cells += [f"{c['params']['total'] / 1e6:.0f}", f"{c['ms']['median']:.0f}"] if c else ['--', '--']
                name = tex_label(lab) if '$' not in lab else lab
                tex.append(' & '.join([name] + cells) + '\\\\')
        extra_h = ' & params (M) & ms/img' if tag == 'recipe' else ''
        salts_h = ' & '.join(['\\nahco{}', '\\cacl{}', '\\mgso{}'] * 2)
        hdr = ('Model & seeds & \\multicolumn{3}{c}{\\Rsq{} per salt} & \\multicolumn{3}{c}{MAE (mM)} & \\Rsq{} 3 salts '
               '& $\\Delta$ \\Rsq{} 3 salts [95\\% CI] & \\Rsq{} 7 el. & hard.\\ \\%' + extra_h + '\\\\\n'
               '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n & & ' + salts_h + ' & ' * (6 if tag == 'recipe' else 4) + '\\\\')
        cols = 'lc' + 'ccc' * 2 + 'cccc' + ('rr' if tag == 'recipe' else '')
        note = ('% Delta is the row minus our single model, with the 95% recipe-bootstrap interval; in the ensemble block it is the row minus our 7-run ensemble.\n'
                '% All R2 and MAE are with 8-fold test-time augmentation; ms/img is one forward pass without augmentation.\n')
        out[fname] = ('% generated by scripts/rev_extra/manuscript_numbers.py -- do not edit\n' + note + f'\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n' + hdr + '\n' + '\n'.join(tex) + '\n\\bottomrule\n\\end{tabular}\n')
        md += [f'## {tag} split', '', md_table(head, rows)]
    if 'steps' in S and 'recipe' in S:
        M = S['steps']['data']['metrics']; G = S['recipe']['data']['groups']
        byid = {g['id']: g for g in G.values() if g.get('kind') == 'control'}
        cols = [('drop_iou', f2), ('r_s4', f2), ('r_in4', f2), ('seed_P', f2), ('seed_R', f2), ('iou_grown', f2), ('area_r', f2), ('comp_r_grown', f2), ('phase_bacc', f2)]
        own_cols = {'threshold': {'seed_P', 'seed_R', 'iou_grown', 'area_r', 'comp_r_grown', 'phase_bacc'}, 'radius': {'iou_grown', 'area_r', 'comp_r_grown', 'phase_bacc'}}
        tex, rows = [], []

        def line(name, g, m, d, cid=None):
            dd = '--' if d is None else ci_auto(d)
            if d is not None and (d['ci95'][0] > 0 or d['ci95'][1] < 0): dd = '\\textbf{' + dd + '}'
            cells = [f3(g['mean']['R2_mean3']), dd] + [f2(g['mean'][f'R2_{s}']) for s in SALTS] + [f3(g['mean']['R2_el7'])]
            own = own_cols.get(OWN_REF.get(cid), set())
            cells += [fm(m['mean'][k]) + ('$^\\dagger$' if k in own else '') if ok(m['mean'][k]) else '--' for k, fm in cols]
            tex.append(' & '.join([name + ('$^\\dagger$' if cid in OWN_REF else '')] + cells) + '\\\\')
            rows.append([name + (' †' if cid in OWN_REF else ''), g['n_seeds']] + [c.replace('$-$', '-').replace('\\textbf{', '').replace('}', '').replace('$^\\dagger$', ' †') for c in cells])
        line('\\textbf{Full model}', G['Ours (single model)'], M['full'], None)
        for title, items in ABLATIONS:
            tex.append('\\midrule\n\\multicolumn{16}{@{}l}{\\emph{%s}}\\\\' % title)
            for cid, name in items:
                line(name, byid[cid], M[cid], byid[cid]['this_minus_ours']['R2_mean3'], cid)
        top = (' & \\multicolumn{6}{c}{Concentration \\Rsq{}} & 1 Droplet & \\multicolumn{2}{c}{2 Maps ($r_{\\sigma4}$)} & \\multicolumn{2}{c}{3a Seeds} '
               '& \\multicolumn{3}{c}{3b Regions} & 3c Phase\\\\\n\\cmidrule(lr){2-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-15}\\cmidrule(l){16-16}\n')
        hdr = ('Setting & 3 salts & $\\Delta$ [95\\% CI] & \\nahco{} & \\cacl{} & \\mgso{} & 7 el. & IoU & image & inside & prec. & rec. & IoU & area $r$ & comp.\\ $r$ & bal.\\ acc.\\\\')
        note = ('% $^\\dagger$ radius and threshold ablations: the marked intermediate metrics are computed against the reference of that setting '
                '(own window radius / own hot-spot threshold) and are not comparable across rows\n')
        out['tab_ablation_rev.tex'] = ('% generated by scripts/rev_extra/manuscript_numbers.py -- do not edit\n' + note + '\\begin{tabular}{@{}l' + 'c' * 15 + '@{}}\n\\toprule\n' + top + hdr + '\n\\midrule\n' +
                                       '\n'.join(tex) + '\n\\bottomrule\n\\end{tabular}\n')
        md += ['## Ablations (recipe split)', '', md_table(['setting', 'seeds', 'R2 3 salts', 'Δ 3 salts [95% CI]'] + [f'R2 {s}' for s in SALTS] + ['R2 7 el.', 'drop IoU', 'map r', 'map r inside', 'seed P', 'seed R', 'region IoU', 'area r', 'comp r', 'phase bacc'], rows),
               '† 半径与阈值消融：带 † 的中间指标按该设置自己的参考（自己的窗口半径或热点阈值）计算，不能跨行直接比较。', '']
        # step table (tab:steps)
        u = lambda n: f'\\{n}{{}}' if n in macros else '--'
        steps = [('1 Droplet', 'IoU', u('DropIoU'), u('AblConcIoU') + ' (conc.\\ loss only)'),
                 ('2 Maps', '$r_{\\sigma4}$, whole image$^{a}$', u('MapRwholeCommon'), u('MapRstand') + ' (map-only model)'),
                 ('', '$r_{\\sigma4}$, inside droplet$^{a}$', u('MapRinCommon'), u('MapRstandIn') + ' (map-only model)'),
                 ('3a Seeds', 'precision / recall', u('SeedP') + ' / ' + u('SeedR'), u('CellP') + ' / ' + u('CellR') + ' (Cellpose)'),
                 ('3b Regions', 'area correlation', u('AreaR'), u('AblDiskArea') + ' (fixed disks)'),
                 ('', 'IoU with instance', u('IoUgrown'), u('IoUdisk') + ' (same-area disk)'),
                 ('', 'composition $r$', u('CompRgrown'), u('CompRdisk') + ' (disk, $r{=}2.5$)'),
                 ('3c Phase', 'balanced accuracy', u('PhaseBacc'), u('PhaseProto') + ' (nearest prototype)')]
        out['tab_steps_rev.tex'] = ('% generated by scripts/rev_extra/manuscript_numbers.py -- do not edit\n% a: against the common 448-px reference of protocol 3.3\n'
                                    '\\begin{tabular}{@{}llcc@{}}\n\\toprule\nStep & Metric & Ours & Comparison\\\\\n\\midrule\n' +
                                    '\n'.join(' & '.join(r) + '\\\\' for r in steps) + '\n\\bottomrule\n\\end{tabular}\n')
        md += ['## Intermediate steps', '', md_table(['step', 'metric', 'ours', 'comparison'],
               [[a, b, *(re.sub(r'\\([A-Za-z]+)\{\}', lambda m: macros[m.group(1)]['tex'], x) for x in (c, d))] for a, b, c, d in steps])]
    return out, '\n'.join(md) + '\n'


# ---------------------------------------------------------------- assembly
def atomic_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(text); os.replace(tmp, path)


def tex_from_json(path):
    d = json.loads(Path(path).read_text())
    lines = ['% generated by scripts/rev_extra/manuscript_numbers.py from numbers_rev.json -- do not edit',
             f"% created {d['created']}" + ('  PROVISIONAL / SELF-TEST: not for the paper' if d['provisional'] else ''),
             '\\providecommand{\\pend}[1]{\\textcolor{red}{[#1]}}']
    for name, m in d['macros'].items():
        note = ' '.join(m['source']['definition'].split())
        lines.append(f"\\newcommand{{\\{name}}}{{{m['tex']}}}   % {note}".replace('\n', ' '))
    return '\n'.join(lines) + '\n'


def cross_check(S, ctx, macros):
    """the groups recomputed here must equal secondary.json and primary.json of the formal evaluation."""
    path = ctx.eval / 'secondary.json'
    if not path.is_file(): raise Missing(f'missing {path} (needed for the cross-check)')
    sec = json.loads(path.read_text())
    if sec.get('provisional') and not ctx.a.selftest: raise Missing(f'{path} is provisional')
    n, bad, absent = 0, [], []
    for tag in ('recipe', 'session'):
        if tag not in S: continue
        G = S[tag]['data']['groups']
        for label, e in sec['splits'].get(tag, {}).items():
            if label not in G:
                absent.append(f'{tag}: {label}'); continue
            for k in ('R2_mean3', 'R2_el7', 'MAE_mean3'):
                n += 1
                if abs(G[label]['mean'][k] - e['mean'][k]) > 1e-8: bad.append(f'{tag} {label} {k}: here {G[label]["mean"][k]:.10f}, secondary.json {e["mean"][k]:.10f}')
    if bad: raise EvalError('numbers differ from secondary.json:\n  ' + '\n  '.join(bad[:10]))
    if not n: raise EvalError('cross-check with secondary.json compared nothing')
    if 'primary' in S and 'recipe' in S:
        for tag in ('recipe', 'session'):
            if tag in S and tag in S['primary']['data']:
                a = S[tag]['data']['groups']['Ours (single model)']['mean']['R2_mean3']; b = S['primary']['data'][tag]['ours_R2_mean3']
                if abs(a - b) > 1e-8: raise EvalError(f'primary.json and the recomputed single model differ ({tag}): {b} vs {a}')
                n += 1
    if 'levels' in S and 'recipe' in S:
        a = S['recipe']['data']['groups'][ENS7]['mean']; b = S['levels']['data']['ensemble_R2']
        for s in SALTS:
            n += 1
            if abs(a[f'R2_{s}'] - b[s]) > 1e-8: raise EvalError(f'levels.json was not computed from these ensemble predictions: R2 {s} {b[s]} vs {a[f"R2_{s}"]}')
    return dict(n_values_compared=n, groups_of_secondary_not_recomputed=absent)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default='results/cv5'); ap.add_argument('--tta', default='results/cv5_tta')
    ap.add_argument('--iv', default='results/rev_extra', help='directory with the identity outputs of iv_run.py')
    ap.add_argument('--eval', default='results/rev_eval', help='primary.json and secondary.json')
    ap.add_argument('--extra', default='results/rev_eval_extra', help='reference / map_fidelity / levels / cost_rev json')
    ap.add_argument('--targets', default='../droplet_mask/e2e_targets_v2')
    ap.add_argument('--manuscript', default='../../manuscript/first_submission', help='first-submission manuscript (old macros)')
    ap.add_argument('--revised', help='main.tex of the revised manuscript to check')
    ap.add_argument('--known', nargs='*', default=[], help='further real LaTeX commands the revised manuscript uses')
    ap.add_argument('--check_only', action='store_true', help='only check --revised against the existing numbers_rev.json')
    ap.add_argument('--extra_macros', help='json list of further macros read from result files')
    ap.add_argument('--out', default='results/rev_eval_extra'); ap.add_argument('--rows', default='results/rev_extra/numbers_parts')
    ap.add_argument('--config'); ap.add_argument('--meta'); ap.add_argument('--split', action='append', default=[], metavar='TAG=PATH')
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--only', nargs='*', help='compute (and cache) only these sections; nothing else is written')
    ap.add_argument('--overwrite', action='store_true', help='recompute cached sections')
    ap.add_argument('--allow_missing', action='store_true', help='write a provisional result when a source is missing')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--identity_runs', nargs='*', help='self-test only: runs whose identity outputs are read')
    a = ap.parse_args(argv)
    out, rows = (ROOT / a.out).resolve(), (ROOT / a.rows).resolve()
    if a.selftest:
        for p in (a.results, a.tta, a.iv, a.eval, a.extra, a.out, a.rows):
            if not (ROOT / p).resolve().is_relative_to(SELFTEST): ap.error(f'--selftest reads results and writes only below {SELFTEST}, not {p}')
        guard_selftest()
    elif a.identity_runs is not None or a.split or a.n_boot != N_BOOT or a.config:
        ap.error('--identity_runs, --split, --config and --n_boot are self-test options')
    elif (ROOT / a.results).resolve() != (ROOT / 'results/cv5').resolve():
        ap.error('the formal numbers come from results/cv5')

    if a.check_only:
        if not a.revised: ap.error('--check_only needs --revised')
        d = json.loads((out / 'numbers_rev.json').read_text())
        old = [m['macro'] for m in d['inventory']]
        errors, warns = check_revised((ROOT / a.revised).resolve(), d['macros'], old, (ROOT / a.manuscript).resolve(), a.known)
        for w in warns: print('note:', w)
        for e in errors: print('ERROR:', e)
        print(f'{len(errors)} errors in the revised manuscript')
        if errors: sys.exit(1)
        return d

    if not a.selftest:
        require_lock(ROOT / 'results/rev_eval', None, None, False)
    ctx = Ctx(a)
    S, missing = {}, []
    for name, inputs, compute in SECTIONS:
        if a.only and name not in a.only: continue
        f = rows / f'{name}.json'
        try:
            sig = signature(ctx, name, inputs(ctx))
            if f.is_file() and not a.overwrite:
                old = json.loads(f.read_text())
                if old.get('signature') == sig:
                    S[name] = old; print(f'section {name}: reused {f.name} ({len(old["macros"])} macros)', flush=True); continue
            t = datetime.datetime.now()
            res = compute(ctx)
            res.update(signature=sig, created=t.astimezone().isoformat(timespec='seconds'))
            write_json(f, res)
            S[name] = json.loads(f.read_text())
            print(f'section {name}: {len(res["macros"])} macros in {(datetime.datetime.now() - t).total_seconds():.0f}s', flush=True)
        except (Missing, EvalError, FileNotFoundError, KeyError) as e:
            msg = f'{name}: {type(e).__name__}: {e}'
            missing.append(msg); print('NOT AVAILABLE', msg, flush=True)
            if not a.allow_missing and not isinstance(e, Missing): raise
    if a.only:
        print('--only: sections cached, no summary written'); return S
    if missing and not a.allow_missing:
        fail('sources missing (use --allow_missing for a provisional result):\n  ' + '\n  '.join(missing))

    macros = {}
    for name, _, _ in SECTIONS:
        for k, v in S.get(name, {}).get('macros', {}).items():
            if k in macros: fail(f'macro {k} produced by two sections')
            macros[k] = v
    warnings = [f'{n}: {w}' for n in S for w in S[n].get('warnings', [])]
    warnings += [f'\\{k} has no value ({v["tex"]}); the text must not quote it' for k, v in macros.items() if missing_value(v['tex'])]
    provisional = (['self-test'] if a.selftest else []) + missing
    try:
        check = cross_check(S, ctx, macros)
    except Missing as e:
        if not a.allow_missing: raise EvalError(str(e))
        check = dict(not_done=str(e)); provisional.append(str(e))
    inv, unresolved = inventory(ctx, macros)
    if unresolved:
        if not a.allow_missing: fail('old macros without a new source and not marked deleted:\n  ' + '\n  '.join(unresolved))
        provisional.append(f'{len(unresolved)} old macros without a source')
    tabs, tab_md = tables(S, macros)
    errors = []
    if a.revised:
        errors, warns = check_revised((ROOT / a.revised).resolve(), macros, [r['macro'] for r in inv], ctx.manuscript, a.known)
        warnings += warns
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), script_sha256=sha256(__file__),
               selftest=a.selftest, provisional=provisional, n_macros=len(macros), warnings=warnings, cross_check=check, unresolved=unresolved,
               revised_check=None if not a.revised else dict(manuscript=str(a.revised), errors=errors), macros=macros, inventory=inv,
               data={n: S[n].get('data') for n in S}, inputs=dict(results=str(ctx.results), tta=str(ctx.tta), identity=str(ctx.iv), evaluation=str(ctx.eval),
                                                                  extra=str(ctx.extra), targets=str(ctx.targets), manuscript=str(ctx.manuscript)))
    write_json(out / 'numbers_rev.json', res)
    atomic_text(out / 'numbers_rev.tex', tex_from_json(out / 'numbers_rev.json'))
    write_json(out / 'macro_inventory.json', inv)
    atomic_text(out / 'macro_inventory.md', inventory_md(inv))
    for fname, text in tabs.items():
        atomic_text(out / fname, text)
    atomic_text(out / 'tables_rev.md', tab_md)
    n = {s: sum(r['status'] == s for r in inv) for s in ('new', 'deleted', 'format', 'UNRESOLVED')}
    print(f'{len(macros)} macros; old macros: {n}; cross-check: {check.get("n_values_compared", check)} values')
    for w in warnings: print('note:', w)
    for p in provisional: print('PROVISIONAL', p)
    print(f'wrote {out}/numbers_rev.json, numbers_rev.tex, macro_inventory.md, {", ".join(tabs)}, tables_rev.md')
    if errors:
        for e in errors: print('ERROR:', e)
        print(f'{len(errors)} errors in the revised manuscript'); sys.exit(1)
    return res


def guard_selftest():
    """this process cannot open any file below the real result directories."""
    roots = [str((ROOT / 'results').resolve()) + os.sep, str((ROOT / '../../results').resolve()) + os.sep]

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.realpath(os.fsdecode(args[0]))
            if any(path.startswith(r) for r in roots):
                raise PermissionError(f'self-test: reading {path} is not allowed')
    sys.addaudithook(hook)


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
