#!/usr/bin/env python
"""Writes extra_macros.json (input of rev_extra/manuscript_numbers.py --extra_macros) and derived.json: every result number
the revised manuscript and its supplement quote that numbers_rev.tex does not provide by itself.

Every number is read from a result file. A macro either points straight at one value of a result file, or at an entry of
derived.json, which this script computes from result files (signed differences with their interval, ranges, counts,
percentages) and which records the files it came from. Deterministic: no time stamps, no random numbers.

usage (cwd = revision/work):
  python scripts/rev_ms/make_extra_macros.py --out ../manuscript_rev/numbers
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

E = 'results/rev_eval/'
X = 'results/rev_eval_extra/'
DM = '../droplet_mask/'
CM = '../crystal_manual/review/'
IMG = '../manuscript_rev/figures/img_data/'

SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']
S = {'NaHCO3': 'Na', 'CaCl2': 'Ca', 'MgSO4': 'Mg', 'CaMg': 'CaMg', 'mean3': 'Three'}
ELS = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
LV = {'0.25': 'Quarter', '0.5': 'Half', '0.75': 'ThreeQ', '1': 'One', '1.5': 'OneHalf', '2': 'Two'}
SIGMA = {'S0': 'Szero', 'S1': 'Sone', 'S2': 'Stwo', 'S4': 'Sfour', 'S8': 'Seight', 'S16': 'Ssixteen'}
BANDS = {'B0-1': 'Bone', 'B1-2': 'Btwo', 'B2-4': 'Bfour', 'B4-8': 'Beight', 'B8-16': 'Bsixteen'}
MODEL_TAG = [('Swin-T', 'Swin'), ('EfficientNetV2-S', 'EffNet'), ('ConvNeXt-T', 'ConvNeXt'), ('DenseNet-121', 'DenseNet'),
             ('ConvNeXt-S', 'ConvNeXtS'), ('DINOv2 ViT-S/14', 'Dino'), ('RegNetY-3.2GF', 'RegNet'), ('ViT-S/16', 'ViT'),
             ('ResNet-101', 'ResNetBig'), ('ResNet-50', 'ResNet'), ('EfficientNet-B4', 'EffBfour')]
# id used in the ablation table -> (label in secondary.json, macro tag)
ABL = [('noinit', 'No EDS-pretrained init', 'NoInit'), ('conconly_init', 'Step losses off, init kept', 'NoStep'),
       ('conconly', 'Step losses off, no init', 'NoStepNoInit'), ('nomap_init', 'No map loss, init kept', 'NoMap'),
       ('nomap', 'No map loss', 'NoMapNoInit'), ('nosem', 'No SEM branch', 'NoSem'), ('nostats', 'No ring statistics', 'NoStats'),
       ('noconcept', 'No concept CNN', 'NoCnn'), ('meanpool', 'Mean pooling', 'MeanPool'), ('noglobal', 'No global bypass', 'NoByp'),
       ('noglobal_detach', 'No global bypass, concept gradient cut', 'GradCut'), ('nocrystal', 'No crystal branch', 'NoCry'),
       ('fixeddisk', 'Fixed disks', 'Disk'), ('iters1', 'One growth round', 'OneRound'), ('cellpose', 'Cellpose seeds', 'Cellpose'),
       ('noradial', 'No radial prior', 'NoRad'), ('r6', 'Window radius 6', 'RadSix'), ('r15', 'Window radius 15', 'RadFifteen'),
       ('r20', 'Window radius 20', 'RadTwenty'), ('z3', 'Hot-spot threshold z=3', 'ZThree'), ('z5', 'Hot-spot threshold z=5', 'ZFive')]
ABL_NAME = {'noinit': 'No EDS init', 'conconly_init': 'No step losses', 'conconly': 'No step losses, no init',
            'nomap_init': 'No map loss', 'nomap': 'No map loss, no init'}


# ---------------------------------------------------------------- formatting (identical to manuscript_numbers.py)
def finite(x):
    return x is not None and not (isinstance(x, float) and not math.isfinite(x))


def f1(x): return f'{x:.1f}'.replace('-', '$-$')
def f2(x): return f'{x:.2f}'.replace('-', '$-$')
def f3(x): return f'{x:.3f}'.replace('-', '$-$')
def f4(x): return f'{x:.4f}'.replace('-', '$-$')
def f5(x): return f'{x:.5f}'.replace('-', '$-$')
def pct(x, d=0): return f'{100 * x:.{d}f}\\%'.replace('-', '$-$')
def sgn(x, d=3): return f'{x:+.{d}f}'.replace('-', '$-$')
def num(x): return f'{int(round(x)):,}'.replace(',', '{,}')
def rng(lo, hi, d=2): return f'{lo:.{d}f}--{hi:.{d}f}'.replace('-0.', '$-$0.') if lo < 0 or hi < 0 else f'{lo:.{d}f}--{hi:.{d}f}'


def sci(delta, ci, d=3):
    """signed difference with its 95% interval, as numbers_rev.tex writes differences."""
    return f'{delta:+.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]'.replace('-', '$-$')


def vci(value, ci, d=3):
    return f'{value:.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]'.replace('-', '$-$')


FORMATS = {'f2': f2, 'f3': f3, 'int': lambda v: f'{v:.0f}', 'pct0': pct, 'pct1': lambda v: pct(v, 1), 'str': str,
           'signed2': lambda v: sgn(v, 2), 'signed3': sgn}


class Builder:
    def __init__(self, root, derived_rel):
        self.root, self.derived_rel = Path(root), derived_rel
        self.entries, self.derived, self.cache, self.seen = [], {}, {}, set()

    def json(self, rel):
        if rel not in self.cache:
            self.cache[rel] = json.loads((self.root / rel).read_text())
        return self.cache[rel]

    def get(self, rel, path):
        """same selection rule as manuscript_numbers.pick()."""
        node = self.json(rel)
        for step in path:
            if isinstance(step, dict):
                hit = [x for x in node if all(x.get(k) == v for k, v in step.items())]
                if len(hit) != 1: raise SystemExit(f'{rel} {path}: {len(hit)} entries match {step}')
                node = hit[0]
            elif isinstance(node, list):
                node = node[int(step)]
            else:
                if step not in node: raise SystemExit(f'{rel} {path}: key {step!r} not found (have {list(node)[:20]})')
                node = node[step]
        return node

    def _name(self, name):
        if not re.fullmatch(r'[A-Za-z]+', name): raise SystemExit(f'macro name {name!r}: letters only')
        if name in self.seen: raise SystemExit(f'macro {name} defined twice')
        self.seen.add(name)

    def direct(self, name, rel, path, fmt, definition):
        self._name(name)
        v = self.get(rel, path)
        if fmt in ('ci3', 'ci2'):
            point = v['delta'] if 'delta' in v else v['value']
            if not (finite(point) and all(finite(c) for c in v['ci95'])): raise SystemExit(f'{name}: no value in {rel} {path}')
        else:
            if v is None or (fmt != 'str' and not finite(v)): raise SystemExit(f'{name}: no value in {rel} {path}')
            FORMATS[fmt](v)
        self.entries.append(dict(name=name, file=rel, path=path, format=fmt, definition=definition))

    def put(self, name, value, tex, definition, sources):
        """a computed number: stored in derived.json, quoted from there."""
        self._name(name)
        if tex.strip() in ('', '--') or re.search(r'(?<![A-Za-z])nan(?![A-Za-z])', tex): raise SystemExit(f'{name}: no value')
        self.derived[name] = dict(value=value, tex=tex, definition=definition, sources=sources)
        self.entries.append(dict(name=name, file=self.derived_rel, path=[name, 'tex'], format='str',
                                 definition=f'{definition} [computed from {"; ".join(sources)}]'))

    # short forms ---------------------------------------------------
    def v(self, name, rel, path, definition, fmt=f3):
        x = self.get(rel, path)
        if not finite(x): raise SystemExit(f'{name}: no value in {rel} {path}')
        self.put(name, x, fmt(x), definition, [src(rel, path)])

    def d(self, name, rel, path, definition, dec=3, flip=False):
        """signed difference with interval; the node holds delta (or value) and ci95 (or ci)."""
        node = self.get(rel, path)
        delta = node['delta'] if 'delta' in node else node['value']
        ci = node['ci95'] if 'ci95' in node else node['ci']
        if flip: delta, ci = -delta, [-ci[1], -ci[0]]
        if not (finite(delta) and all(finite(c) for c in ci)): raise SystemExit(f'{name}: no value in {rel} {path}')
        self.put(name, dict(delta=delta, ci95=ci), sci(delta, ci, dec), definition, [src(rel, path)])

    def c(self, name, rel, path, definition, dec=3):
        """value with interval, no plus sign."""
        node = self.get(rel, path)
        value = node['delta'] if 'delta' in node else node['value'] if 'value' in node else node['mean']
        ci = node['ci95'] if 'ci95' in node else node['ci']
        self.put(name, dict(value=value, ci95=ci), vci(value, ci, dec), definition, [src(rel, path)])


def src(rel, path):
    return f'{rel}:{json.dumps(path, ensure_ascii=False)}'


# ---------------------------------------------------------------- sections
def primary(b):
    f = E + 'primary.json'
    for tag, T in (('recipe', 'Rec'), ('session', 'Day')):
        split = 'recipe-grouped folds' if tag == 'recipe' else 'days held out'
        base = b.get(f, ['splits', tag, 'strongest_label'])
        for key, stem in (('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg'), ('MAE_NaHCO3', 'MAENa'), ('MAE_CaCl2', 'MAECa'),
                          ('MAE_MgSO4', 'MAEMg'), ('MAE_mean3', 'MAEThree'), ('R2_el7', 'Seven')):
            b.d(f'Pdiff{T}{stem}', f, ['splits', tag, 'secondary_vs_strongest', key],
                f'ours single model minus {base}, {key}, {split}, 95% recipe bootstrap (secondary; MAE: negative = ours better)')
        for who, wt, p_ in (('ours single model', 'Ours', ['splits', tag, 'ours', 'mean']), (base, 'Base', None)):
            for metric, stem in (('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg'), ('MAE_NaHCO3', 'MAENa'), ('MAE_CaCl2', 'MAECa'), ('MAE_MgSO4', 'MAEMg')):
                path = p_ + [metric] if p_ else ['splits', tag, base, 'mean', metric]
                b.v(f'Pval{T}{wt}{stem}', f if p_ else E + 'secondary.json', path, f'{metric} of {who} to three decimals, {split} (primary comparison, per salt)')
        node = b.get(f, ['splits', tag, 'primary'])
        for end, i in (('Lo', 0), ('Hi', 1)):
            b.put(f'Pdiff{T}ThreeExact{end}', node['ci95'][i], f5(node['ci95'][i]), f'{"lower" if i == 0 else "upper"} 95% bound of the primary 3-salt difference to five decimals, {split}',
                  [src(f, ['splits', tag, 'primary', 'ci95', i])])
        b.d(f'Pdiff{T}CaMg', E + 'secondary.json', ['splits', tag, base, 'ours_minus_this', 'R2_CaMg'],
            f'ours single model minus {base}, mean R2 of CaCl2 and MgSO4, {split} (secondary)')
    b.d('PdiffRecPooled', f, ['splits', 'recipe', 'pooled_sensitivity'], 'primary 3-salt difference on pooled out-of-fold droplets (sensitivity), recipe split')
    n = ['splits', 'recipe', 'nested']
    for key, stem in (('R2_mean3', 'Three'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg')):
        b.v(f'NestOurs{stem}', f, n + ['ours', 'mean', key], f'nested per-fold selection, our single model, {key}, recipe split')
    b.d('NestDiffThree', f, n + ['difference'], 'nested per-fold selection: ours minus Swin-T, 3-salt mean R2, recipe split')
    ch = b.get(f, n + ['choice'])
    b.put('NestChoice', ch, ', '.join(ch), 'candidate chosen in outer folds 0-4 by the nested selection', [src(f, n + ['choice'])])
    miss = sorted(b.get(f, ['splits', 'recipe', 'nested_combos_missing']))
    b.put('NestMissingFolds', miss, ' and '.join(miss), 'outer folds whose eligible combination had not been trained (best single candidate used)', [src(f, ['splits', 'recipe', 'nested_combos_missing'])])


def development(b):
    f = E + 'selection.json'
    W = dict(C0='Czero', C1='Cone', C2='Ctwo', C3='Cthree', C4='Cfour', C5='Cfive')
    b.v('DevThreshold', f, ['rule', 'threshold'], 'development gain in P a candidate needed to be eligible')
    b.v('DevMaxDrop', f, ['rule', 'no_degradation'], 'largest loss allowed on either development set', f2)
    for c, w in W.items():
        base = ['families', 'ours', 'candidates', c]
        b.v(f'DevP{w}', f, base + ['P'], f'development metric P (mean of recipe- and day-development 3-salt R2), our model, candidate {c}', f4)
        if c != 'C0':
            b.v(f'DevdP{w}', f, base + ['dP'], f'P of candidate {c} minus P of C0, our model', lambda v: sgn(v, 4))
        b.v(f'DevRecMg{w}', f, base + ['recipe', 'R2', 'MgSO4'], f'recipe-development (validation) R2 of MgSO4, candidate {c}')
        b.v(f'DevDayMg{w}', f, base + ['sessiondev', 'R2', 'MgSO4'], f'day-development R2 of MgSO4, candidate {c}')
    for fam, tag in (('swin_tiny_patch4_window7_224', 'Swin'), ('convnext_tiny', 'ConvNeXt'), ('vit_small_patch14_dinov2', 'Dino')):
        for c in ('C3', 'C5'):
            b.v(f'DevdP{tag}{W[c]}', f, ['families', fam, 'candidates', c, 'dP'], f'P of candidate {c} minus P of C0, baseline {tag}', lambda v: sgn(v, 4))


def baselines(b):
    f = E + 'secondary.json'
    for tag, T in (('recipe', 'Rec'), ('session', 'Day')):
        split = 'recipe split' if tag == 'recipe' else 'days held out'
        vals, above = [], 0
        for label, m in MODEL_TAG:
            b.v(f'Bthree{m}{T}', f, ['splits', tag, label, 'mean', 'R2_mean3'], f'3-salt mean R2 of {label}, {split}, 5 seeds')
            b.d(f'Bdiff{m}{T}', f, ['splits', tag, label, 'ours_minus_this', 'R2_mean3'], f'ours single model minus {label}, 3-salt mean R2, {split} (secondary)')
            above += b.get(f, ['splits', tag, label, 'ours_minus_this', 'R2_mean3', 'ci95'])[0] > 0
            vals.append(b.get(f, ['splits', tag, label, 'mean', 'R2_mean3']))
        b.put(f'BaseNAbove{T}', int(above), str(int(above)), f'baselines (of 11) whose 3-salt difference interval lies above 0, {split}', [src(f, ['splits', tag, '*', 'ours_minus_this', 'R2_mean3'])])
    b.put('BaseN', len(MODEL_TAG), str(len(MODEL_TAG)), 'number of SEM-only baselines', [src(f, ['splits', 'recipe'])])
    # diverged EfficientNet-B4 seed, days held out
    p = ['splits', 'session', 'EfficientNet-B4', 'seeds', 'R2_mean3']
    seeds = b.get(f, p)
    k = min(range(len(seeds)), key=lambda i: seeds[i])
    rest = [s for i, s in enumerate(seeds) if i != k]
    med = sorted(seeds)[len(seeds) // 2]
    b.put('EffBfourDivSeed', k, str(k), 'seed index of the diverged EfficientNet-B4 run, days held out', [src(f, p)])
    b.put('EffBfourDivR', seeds[k], f2(seeds[k]), '3-salt R2 of the diverged EfficientNet-B4 seed, days held out', [src(f, p)])
    b.put('EffBfourMedian', med, f3(med), 'median over the 5 seeds of the 3-salt R2 of EfficientNet-B4, days held out', [src(f, p)])
    b.put('EffBfourRestRange', [min(rest), max(rest)], rng(min(rest), max(rest)), 'range of the 3-salt R2 of the other four EfficientNet-B4 seeds, days held out', [src(f, p)])
    b.v('EffBfourMean', f, ['splits', 'session', 'EfficientNet-B4', 'mean', 'R2_mean3'], '5-seed mean 3-salt R2 of EfficientNet-B4, days held out (contains the diverged seed)')
    # ensembles
    b.d('EnsMinusSingleThree', f, ['splits', 'recipe', 'Ours, 7-run ensemble', 'ours_minus_this', 'R2_mean3'], 'our 7-run ensemble minus our single model, 3-salt mean R2', flip=True)
    ens = ['Swin-T', 'ConvNeXt-T', 'EfficientNetV2-S', 'DINOv2 ViT-S/14']
    vals = [b.get(f, ['splits', 'recipe', f'{x}, 7-run ensemble', 'mean', 'R2_mean3']) for x in ens]
    GN = b.json(X + 'numbers_rev.json')['data']['recipe']['groups']
    diffs, los = [], []
    for x in ens:
        v = GN[f'{x}, 7-run ensemble']['ensemble_minus_this']['R2_mean3']; diffs.append(v['delta']); los.append(v['ci95'][0])
    s1 = [src(f, ['splits', 'recipe', '<baseline>, 7-run ensemble', 'mean', 'R2_mean3'])]
    s2 = [X + 'numbers_rev.json:data.recipe.groups.<baseline>, 7-run ensemble.ensemble_minus_this.R2_mean3']
    b.put('EnsBaseThreeRange', [min(vals), max(vals)], rng(min(vals), max(vals), 3), 'range of the 3-salt R2 of the four baseline 7-run ensembles', s1)
    b.put('EnsDiffThreeRange', [min(diffs), max(diffs)], rng(min(diffs), max(diffs), 3), 'range of (our ensemble minus baseline ensemble), 3-salt R2', s2)
    b.put('EnsDiffThreeLoRange', [min(los), max(los)], rng(min(los), max(los), 3), 'range of the lower 95% bounds of those four differences', s2)
    # hardness
    G = b.json(X + 'numbers_rev.json')['data']['recipe']['groups']
    single = [g['hardness']['accuracy'] for g in G.values() if g.get('kind') == 'baseline']
    ensh = [g['hardness']['accuracy'] for g in G.values() if g.get('kind') == 'ensemble']
    s = [X + 'numbers_rev.json:data.recipe.groups.*.hardness.accuracy']
    b.put('HardBaseRange', [min(single), max(single)], f'{100 * min(single):.0f}--{100 * max(single):.0f}\\%', 'range of the hardness-class accuracy of the 11 single baselines, recipe split', s)
    b.put('HardBaseEnsRange', [min(ensh), max(ensh)], f'{100 * min(ensh):.0f}--{100 * max(ensh):.0f}\\%', 'range of the hardness-class accuracy of the four baseline 7-run ensembles', s)
    key = '读真实 EDS 图的读出器，8 倍增强'
    b.v('HardReader', X + 'reference.json', ['groups', key, 'mean', 'hardness_acc'], 'hardness-class accuracy of the EDS reader (augmented)', pct)


def reference(b):
    f = X + 'reference.json'
    for key, tag, what in (('读真实 EDS 图的读出器，8 倍增强', 'Reader', 'EDS reader'), ('分阶段流程，8 倍增强', 'Staged', 'staged pipeline')):
        for m, stem in (('R2_mean3', 'Three'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg'), ('R2_CaMg', 'CaMg')):
            b.d(f'RefmDiff{tag}{stem}', f, ['ours_minus_reference', key, m], f'ours single model minus the {what} (8-fold augmentation), {m}, recipe split')
    read = b.get(f, ['groups', '读真实 EDS 图的读出器，8 倍增强', 'mean', 'R2_NaHCO3'])
    sec = b.json(E + 'secondary.json')['splits']['recipe']
    above = [x for x, _ in MODEL_TAG if sec[x]['mean']['R2_NaHCO3'] > read]
    s = [src(f, ['groups', 'reader', 'R2_NaHCO3']), E + 'secondary.json:splits.recipe.<baseline>.mean.R2_NaHCO3']
    b.put('RefmNAboveReaderNa', len(above), str(len(above)), 'baselines (of 11) whose NaHCO3 R2 exceeds that of the EDS reader', s)
    for x, m in (('ResNet-50', 'ResNet'), ('ResNet-101', 'ResNetBig'), ('EfficientNet-B4', 'EffBfour')):
        b.v(f'RefmBelow{m}Na', E + 'secondary.json', ['splits', 'recipe', x, 'mean', 'R2_NaHCO3'], f'NaHCO3 R2 of {x}, recipe split (below the EDS reader)')


def ablations(b):
    f = E + 'secondary.json'
    N = X + 'numbers_rev.json'
    for cid, label, t in ABL:
        name = ABL_NAME.get(cid, label)
        b.v(f'AblT{t}Rec', f, ['splits', 'recipe', label, 'mean', 'R2_mean3'], f"3-salt mean R2 of '{name}' (abl_{cid}), recipe split, 3 seeds")
        b.d(f'AblT{t}RecD', f, ['splits', 'recipe', label, 'ours_minus_this', 'R2_mean3'], f"'{name}' (abl_{cid}) minus the full model, 3-salt mean R2, recipe split", flip=True)
        b.d(f'AblT{t}RecCaMgD', f, ['splits', 'recipe', label, 'ours_minus_this', 'R2_CaMg'], f"'{name}' minus the full model, CaCl2/MgSO4 mean R2, recipe split", flip=True)
        b.v(f'AblT{t}RecMg', f, ['splits', 'recipe', label, 'mean', 'R2_MgSO4'], f"R2 of MgSO4 of '{name}', recipe split")
        if label in b.json(f)['splits']['session']:
            n = b.get(f, ['splits', 'session', label, 'n_seeds'])
            b.v(f'AblT{t}Day', f, ['splits', 'session', label, 'mean', 'R2_mean3'], f"3-salt mean R2 of '{name}', days held out, {n} seeds")
            b.d(f'AblT{t}DayD', f, ['splits', 'session', label, 'ours_minus_this', 'R2_mean3'], f"'{name}' minus the full model, 3-salt mean R2, days held out", flip=True)
            b.d(f'AblT{t}DayCaMgD', f, ['splits', 'session', label, 'ours_minus_this', 'R2_CaMg'], f"'{name}' minus the full model, CaCl2/MgSO4 mean R2, days held out", flip=True)
        for key, stem in (('drop_iou', 'IoU'), ('r_s4', 'MapR'), ('r_in4', 'MapIn'), ('seed_P', 'SeedP'), ('seed_R', 'SeedR'),
                          ('iou_grown', 'RegIoU'), ('area_r', 'Area'), ('comp_r_grown', 'Comp'), ('phase_bacc', 'Phase')):
            if b.get(N, ['data', 'steps', 'metrics', cid, 'mean', key]) is None: continue
            own = cid in ('r6', 'r15', 'r20') and key in ('iou_grown', 'area_r', 'comp_r_grown', 'phase_bacc') or \
                cid in ('z3', 'z5') and key in ('seed_P', 'seed_R', 'iou_grown', 'area_r', 'comp_r_grown', 'phase_bacc')
            note = '; scored against the reference of this setting, not comparable across rows' if own else ''
            b.v(f'AblS{t}{stem}', N, ['data', 'steps', 'metrics', cid, 'mean', key], f"step metric {key} of '{name}' (abl_{cid}), recipe test folds, own reference{note}", f2)
    for key, stem in (('drop_iou', 'IoU'), ('r_s4', 'MapR'), ('r_in4', 'MapIn'), ('seed_P', 'SeedP'), ('seed_R', 'SeedR'),
                      ('iou_grown', 'RegIoU'), ('area_r', 'Area'), ('comp_r_grown', 'Comp'), ('phase_bacc', 'Phase')):
        b.v(f'AblSFull{stem}', N, ['data', 'steps', 'metrics', 'full', 'mean', key], f'step metric {key} of the full model (5 seeds), recipe test folds', f2)


NODES = [('D', 'Drop', 'droplet'), ('S', 'Seed', 'seeds'), ('A', 'Reg', 'regions'), ('P', 'Phase', 'phase probabilities'),
         ('M', 'Map', 'all seven element maps')]


def interventions(b):
    f = X + 'interventions.json'
    main = ['node', 'main_recipe']
    contrasts = [(f'{n}_ref', t, w) for n, t, w in NODES] + [('M_refMgS', 'MapMgS', 'Mg and S maps only'), ('R_ref', 'Ring', 'ring statistics (reference minus unmodified)'),
                                                             ('REF_ALL', 'All', 'all nodes together (REF-ALL minus CTL-ALL)')]
    destr = [('D_destr', 'Drop', 'droplet shrunk to half area'), ('S_destr', 'Seed', 'random seed positions'), ('A_destr', 'Reg', 'seed cores only'),
             ('P_destr', 'Phase', 'gypsum and halite probabilities swapped'), ('R_donor', 'Ring', 'ring statistics of a donor')]
    hard = [('D_ctl', 'Drop'), ('S_ctl', 'Seed'), ('A_ctl', 'Reg'), ('P_ctl', 'Phase'), ('M_ctl', 'Map'), ('M_ctlMgS', 'MapMgS'), ('H', 'All')]
    salts = [('R2_CaMg', 'CaMg'), ('R2_mean3', 'Three'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg')]
    for m, S_ in salts:
        for a, t, w in contrasts:
            b.d(f'IvRefCtl{t}{S_}', f, main + ['contrast_reference_minus_control', {'a': a}, 'difference', m],
                f'node intervention, main model (recipe split, 5 seeds): reference minus same-form control, {w}, change of {m}')
        for a, t, w in destr:
            b.d(f'IvDst{t}{S_}', f, main + ['destructive_minus_orig', {'a': a}, 'difference', m],
                f'node intervention, main model: destructive control minus original, {w}, change of {m}')
        for a, t in hard:
            b.d(f'IvHrd{t}{S_}', f, main + ['hardening_minus_orig', {'a': a}, 'difference', m],
                f'node intervention, main model: hardening cost ({a} minus original), change of {m}')
    for cond, t in (('orig', 'Orig'), ('REF_ALL', 'RefAll'), ('CTL_ALL', 'CtlAll'), ('M_ref', 'MapRef'), ('M_refMgS', 'MapRefMgS'), ('H', 'Hard')):
        for m, S_ in salts:
            b.v(f'IvR{t}{S_}', f, main + ['conditions', cond, 'metrics', m], f'{m} of condition {cond}, main model, node interventions (recipe split)')
    for grp, g, what in (('noglobal', 'Nb', 'no-global-bypass model (3 seeds)'), ('noglobal_detach', 'Gc', 'no-global-bypass model with concept gradient cut (3 seeds)')):
        for m, S_ in salts:
            b.d(f'Iv{g}HrdAll{S_}', f, ['node', grp, 'hardening_minus_orig', {'a': 'H'}, 'difference', m], f'{what}: H (all hardened) minus original, change of {m}')
            b.d(f'Iv{g}RefCtlAll{S_}', f, ['node', grp, 'contrast_reference_minus_control', {'a': 'REF_ALL'}, 'difference', m], f'{what}: REF-ALL minus CTL-ALL, change of {m}')
            for cond, t in (('orig', 'Orig'), ('REF_ALL', 'RefAll'), ('CTL_ALL', 'CtlAll'), ('H', 'Hard')):
                b.v(f'Iv{g}R{t}{S_}', f, ['node', grp, 'conditions', cond, 'metrics', m], f'{what}: {m} of condition {cond}')
    dg = main + ['diagnostics']
    b.direct('IvNdroplets', f, dg + ['droplets'], 'int', 'droplets probed by node interventions')
    b.direct('IvNoRefDroplets', f, dg + ['droplets_without_reference_instance'], 'int', 'droplets without a reference instance')
    b.v('IvRefInstMean', f, dg + ['reference_instances_mean'], 'mean number of reference crystal instances per droplet (node interventions)', f1)
    b.v('IvMatchedFrac', f, dg + ['conditions', 'A_ref', 'matched_fraction_mean'], 'mean fraction of predicted seeds matched to a reference instance', pct)
    b.v('IvLabelledFrac', f, dg + ['conditions', 'A_ref', 'labelled_fraction_mean'], 'mean fraction of predicted seeds with a reference phase label', pct)
    b.v('IvSeedsOrig', f, dg + ['conditions', 'orig', 'seeds_mean'], 'mean seeds per droplet, unmodified forward pass', lambda v: f'{v:.0f}')
    rows = b.get(f, main + ['phase_direction', 'rows'])
    for i, r in enumerate(rows):
        dom = 'Gyp' if r['larger_phase'] == 'gypsum' else 'Hal'
        s_ = S[r['salt']]
        b.put(f'IvDir{dom}{s_}', dict(delta=r['mean_change_mM'], ci95=r['ci95']), sci(r['mean_change_mM'], r['ci95']),
              f'phase-swap direction check: mean change of predicted {r["salt"]} (mM) in {r["larger_phase"]}-dominant droplets (expected {"decrease" if r["expected"] == "下降" else "increase"})',
              [src(f, main + ['phase_direction', 'rows', i])])
        if r['salt'] == 'CaCl2':
            n = r['n_droplets_per_seed']
            b.put(f'IvDirN{dom}', n, f'{sum(n) / len(n):.0f}', f'{r["larger_phase"]}-dominant droplets (mean over the 5 seeds)', [src(f, main + ['phase_direction', 'rows', i, 'n_droplets_per_seed'])])
    met = sum(r['verdict'] == '符合预期' for r in rows)
    b.put('IvDirNmet', met, str(met), 'of the four expected directions, number met with an interval excluding 0', [src(f, main + ['phase_direction', 'rows'])])


SWAPC = [('X_C', 'C', 'concept path'), ('X_B', 'B', 'global bypass'), ('X_full', 'Full', 'whole head input'), ('X_glob', 'Glob', 'U-Net global vector'),
         ('X_sem', 'Sem', 'SEM-branch vector'), ('X_cnn', 'Cnn', 'concept CNN'), ('X_tok', 'Tok', 'crystal-token pool'),
         ('X_stats', 'Stats', 'phase fractions and seed count'), ('X_ring', 'Ring', 'ring statistics')]


def swaps(b):
    f = X + 'interventions.json'
    row = lambda grp, cond, st, tb='all': ['swap', grp, 'rows', {'condition': cond, 'set': st, 'donor_table': tb}, 'salts']
    for grp, T, what in (('main_recipe', 'Rec', 'recipe split, 5 seeds'), ('main_session', 'Day', 'days held out, 5 seeds')):
        conds = SWAPC
        for cond, c, w in conds:
            for s in SALTS:
                b.c(f'SwTau{T}{c}{S[s]}', f, row(grp, cond, 'R10') + [s, 'tau'], f'transfer coefficient tau of {s} when the {w} is swapped (R10 donors, {what})')
        for cond, c in (('X_C', 'C'), ('X_B', 'B')):
            for s in SALTS:
                b.c(f'SwRho{T}{c}{S[s]}', f, row(grp, cond, 'R10') + [s, 'rho'], f'tau({cond}) / tau(full swap), {s}, R10 donors, {what}')
        lk = ['swap', grp, 'leakage']
        b.c(f'SwG{T}', f, lk + ['G_CaMg'], f'leakage indicator G = [sum tau(X-C) - sum tau(X-B)] / sum tau(full), CaCl2 and MgSO4, {what}')
        for path, stem, w in (('bypass_share', 'Byp', 'bypass share'), ('concept_share', 'Con', 'concept-path share'), ('remainder_1_minus_both', 'Rem', '1 - bypass share - concept share')):
            for s in ('CaMg',) + tuple(SALTS):
                b.c(f'Sw{stem}{T}{S[s]}', f, lk + [path, s], f'{w} of the full-swap transfer, {s}, R10 donors, {what}')
        # element-map swap (R5, seeds 0-2) with the full swap on the same donors
        for s in SALTS:
            b.c(f'SwMap{T}Tau{S[s]}', f, row(grp, 'X_M', 'R5') + [s, 'tau'], f'tau of {s} under the aligned element-map swap (R5 donors, seeds 0-2, {what.split(",")[0]})')
            b.c(f'SwMap{T}Rho{S[s]}', f, row(grp, 'X_M', 'R5') + [s, 'rho'], f'aligned element-map swap: share of the full-swap tau of {s} (R5, seeds 0-2, {what.split(",")[0]})')
            b.c(f'SwMap{T}Full{S[s]}', f, row(grp, 'X_M', 'R5') + [s, 'tau_full'], f'full-swap tau of {s} on the donors and seeds of the element-map swap ({what.split(",")[0]})')
            for cond, c in (('X_C', 'C'), ('X_M', 'Map')):
                b.c(f'SwSame{T}{c}Abs{S[s]}', f, row(grp, cond, 'SR') + [s, 'abs_change'], f'mean absolute change of predicted {s} (mM) with same-recipe donors under {cond} ({what.split(",")[0]})')
        n = b.get(f, ['swap', grp, 'n_pairs'])
        for k, w in (('R10', 'Ten'), ('R5', 'Five'), ('SR', 'Same')):
            b.put(f'SwNpairs{T}{w}', n[k], num(n[k]), f'recipient-donor pairs of donor set {k}, {what.split(",")[0]}', [src(f, ['swap', grp, 'n_pairs', k])])
    # NaHCO3: donors of another recipe table
    for cond, c, w in (('X_M', 'Map', 'aligned element-map swap'), ('X_M_unaligned', 'MapU', 'unaligned element-map swap (seed 0)'),
                       ('X_full', 'Full', 'full swap'), ('X_C', 'C', 'concept path'), ('X_B', 'B', 'bypass')):
        b.c(f'SwNaOther{c}Tau', f, row('main_recipe', cond, 'R5', 'other') + ['NaHCO3', 'tau'], f'NaHCO3, donors from another recipe table (R5): tau, {w}')
        if cond.startswith('X_M'):
            b.c(f'SwNaOther{c}Rho', f, row('main_recipe', cond, 'R5', 'other') + ['NaHCO3', 'rho'], f'NaHCO3, donors from another recipe table (R5): share of the full-swap tau, {w}')
    npo = b.get(f, ['swap', 'main_recipe', 'rows', {'condition': 'X_M', 'set': 'R5', 'donor_table': 'other'}, 'n_pairs'])
    b.put('SwNpairsOther', npo, num(npo), 'recipient-donor pairs with a donor from another recipe table (R5)', [src(f, ['swap', 'main_recipe', 'rows', 'X_M/R5/other', 'n_pairs'])])
    for cond, c in (('X_M_unaligned', 'MapU'),):
        for s in ('CaCl2', 'MgSO4'):
            b.c(f'SwUnalignedTau{S[s]}', f, row('main_recipe', cond, 'R5') + [s, 'tau'], f'tau of {s}, unaligned element-map swap (R5, seed 0)')
            b.c(f'SwUnalignedRho{S[s]}', f, row('main_recipe', cond, 'R5') + [s, 'rho'], f'share of the full-swap tau of {s}, unaligned element-map swap (R5, seed 0)')
    o = ['original_swap_pairs', 'total']
    b.direct('OldSwapN', f, o + ['n'], 'int', 'pairs of the first-submission map-swap experiment')
    b.direct('OldSwapSameRecipe', f, o + ['same_recipe'], 'int', 'of those, pairs whose donor was a replicate of the same recipe')
    b.direct('OldSwapSameNa', f, o + ['same_NaHCO3'], 'int', 'of those, pairs with the same NaHCO3 level')


def tradeoff(b):
    f = X + 'tradeoff.json'
    rows = [('baseline', 'Base'), ('main', 'MainThree'), ('main_all', 'MainAll'), ('noglobal', 'NoByp'), ('noglobal_detach', 'GradCut'), ('conconly_init', 'NoStep')]
    for split, T in (('recipe', 'Rec'), ('session', 'Day')):
        for r, t in rows:
            lab = {'baseline': 'strongest baseline', 'main': 'main model, seeds 0-2', 'main_all': 'main model, all 5 seeds', 'noglobal': 'no global bypass',
                   'noglobal_detach': 'no global bypass, gradient cut', 'conconly_init': 'no step losses (init kept)'}[r]
            for m, st in (('R2_mean3', 'Three'), ('R2_CaMg', 'CaMg'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg')):
                b.v(f'Trade{t}{T}{st}', f, ['splits', split, 'rows', r, 'accuracy', m], f'trade-off table: {m} of {lab}, {split} split')
            inter = b.get(f, ['splits', split, 'rows', r, 'intermediate'])
            if inter:
                for m, st in (('drop_iou', 'IoU'), ('map_r_in4', 'MapIn'), ('seed_recall', 'SeedR'), ('seed_precision', 'SeedP'), ('region_iou', 'RegIoU'),
                              ('region_comp_r', 'Comp'), ('phase_bacc', 'Phase')):
                    if inter.get(m) is None: continue
                    b.v(f'Trade{t}{T}{st}', f, ['splits', split, 'rows', r, 'intermediate', m], f'trade-off table: {m} of {lab}, {split} split')
        for i, (pt, what) in enumerate((('Byp', 'main model minus no global bypass'), ('Cut', 'no global bypass minus no global bypass with gradient cut'),
                                        ('Step', 'main model minus no step losses'))):
            for m, st in (('R2_mean3', 'Three'), ('R2_CaMg', 'CaMg'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg')):
                b.d(f'TradeD{pt}{T}{st}', f, ['splits', split, 'differences', i, 'accuracy', m], f'pre-specified paired difference (seeds 0-2), {what}, {m}, {split} split')
            for m, st in (('drop_iou', 'IoU'), ('map_r_in4', 'MapIn'), ('seed_recall', 'SeedR'), ('seed_precision', 'SeedP'), ('region_iou', 'RegIoU'),
                          ('region_comp_r', 'Comp'), ('phase_bacc', 'Phase')):
                x = b.get(f, ['splits', split, 'differences', i, 'intermediate', m])
                if x is None: continue
                b.v(f'TradeD{pt}{T}{st}', f, ['splits', split, 'differences', i, 'intermediate', m], f'paired difference of the step metric {m}, {what}, {split} split', sgn)


def droplet_ref(b):
    f = E + 'd7.json'
    b.direct('DrefN', f, ['n'], 'int', 'droplets of the second droplet reference (AI-traced, one-author-reviewed)')
    ch = b.get(f, ['changed_by_author']); ns = b.get(f, ['not_seen'])
    b.put('DrefChanged', len(ch), str(len(ch)), 'outlines the author changed', [src(f, ['changed_by_author'])])
    b.put('DrefNotSeen', len(ns), str(len(ns)), 'outlines the author did not open', [src(f, ['not_seen'])])
    for path, t, what in ((['model', 'model_iou'], 'Model', 'our model (mean over 5 recipe-split seeds)'), (['model', 'model_iou_seed0'], 'Seed', 'our model, seed 0'), (['training_mask'], 'Train', 'the training mask')):
        for k, st in (('median', 'Med'), ('mean', 'Mean'), ('min', 'Min')):
            b.v(f'Dref{t}IoU{st}', f, path + [k], f'{k} IoU of {what} with the second droplet reference')
        b.direct(f'Dref{t}Below', f, path + ['below_0_9'], 'int', f'droplets with IoU below 0.9, {what}')
    for key, t, what in (('model_dist', 'Model', 'our model (mean over seeds)'), ('model_dist_seed0', 'Seed', 'our model, seed 0'), ('train_dist', 'Train', 'the training mask')):
        for k, st in (('mean', ''), ('median', 'Med')):
            b.v(f'Dref{t}Dist{st}', f, ['boundary_px', key, k], f'{k} over droplets of the mean boundary distance (native px) of {what} to the second reference', f1)


CMETRIC = [('detection, all', 'DetAll', True), ('detection, large', 'DetLarge', True), ('detection, medium', 'DetMed', True), ('detection, gypsum', 'DetGyp', True),
           ('detection, halite', 'DetHal', True), ('detection, other', 'DetOth', True), ('detection, large gypsum', 'DetLgGyp', True),
           ('detection, large halite', 'DetLgHal', True), ('detection, large other', 'DetLgOth', True), ('precision', 'Prec', True),
           ('matched at IoU 0.3, all', 'MatchAll', True), ('matched at IoU 0.3, large', 'MatchLarge', True),
           ('mean IoU of matched pairs, all', 'IoUAll', False), ('mean IoU of matched pairs, large', 'IoULarge', False)]
CSETS = [('main windows, certain particles', 'Main', '16 main windows, certain particles'), ('main windows, including uncertain', 'Unc', '16 main windows, certain and uncertain particles'),
         ('supplementary windows, certain particles', 'Sup', '4 supplementary windows, certain particles')]


def crystal_reference(b):
    f = E + 'crystal.json'
    for key, T, what in CSETS:
        for k, st in (('all', 'All'), ('large', 'Large'), ('medium', 'Med'), ('gypsum', 'Gyp'), ('halite', 'Hal'), ('other', 'Oth')):
            n = b.get(f, ['tables', key, 'counts', k])
            b.put(f'CrysN{T}{st}', n, num(n), f'AI-assisted crystal reference, {what}: number of {k} particles', [src(f, ['tables', key, 'counts', k])])
        for m, mt, as_pct in CMETRIC:
            for who, w in (('model', 'Model'), ('eds_z3', 'Zthree'), ('eds_z4', 'Zfour'), ('eds_z5', 'Zfive')):
                node = b.get(f, ['tables', key, 'metrics', m, who])
                if not finite(node['value']): continue
                v, ci = node['value'], node['ci']
                what_m = f'{m} of {"the model (mean of 5 seeds)" if who == "model" else "EDS hot spots z=" + who[-1]}, {what}'
                path = ['tables', key, 'metrics', m, who]
                if as_pct:
                    b.put(f'Crys{T}{w}{mt}', v, pct(v), what_m, [src(f, path + ['value'])])
                    b.put(f'Crys{T}{w}{mt}CI', ci, f'{100 * ci[0]:.0f}--{100 * ci[1]:.0f}\\%', '95% window-bootstrap interval of ' + what_m, [src(f, path + ['ci'])])
                else:
                    b.put(f'Crys{T}{w}{mt}', v, f2(v), what_m, [src(f, path + ['value'])])
                    b.put(f'Crys{T}{w}{mt}CI', ci, f'{ci[0]:.2f}--{ci[1]:.2f}', '95% window-bootstrap interval of ' + what_m, [src(f, path + ['ci'])])
    # large particles per phase (main windows, certain)
    W = b.get(f, ['windows'])
    mains = sorted(w for w in W if w.startswith('A'))
    refs = [r for w in mains for r in W[w]['refs'] if not r['uncertain']]
    if len(refs) != b.get(f, ['tables', 'main windows, certain particles', 'counts', 'all']): raise SystemExit('certain particles of the main windows do not add up')
    for ph, st in (('gypsum', 'Gyp'), ('halite', 'Hal'), ('other', 'Oth')):
        n = sum(r['tier'] == 'L' and r['phase'] == ph for r in refs)
        b.put(f'CrysNMainLg{st}', n, str(n), f'large certain {ph} particles in the 16 main windows', [src(f, ['windows', 'A*', 'refs'])])
    rim_oth = sum(r['tier'] == 'L' and r['phase'] == 'other' for w in mains if W[w]['kind'] == 'rim' for r in W[w]['refs'] if not r['uncertain'])
    b.put('CrysNMainRimLgOth', rim_oth, str(rim_oth), "large certain 'other' particles in the main rim windows", [src(f, ['windows', 'A*', 'refs'])])
    for k, n_ in (('rim', 'Rim'), ('interior', 'Interior')):
        n = sum(W[w]['kind'] == k for w in mains)
        b.put(f'CrysNwin{n_}', n, str(n), f'main windows of kind {k}', [src(f, ['windows', 'A*', 'kind'])])
    b.put('CrysNwinMain', len(mains), str(len(mains)), 'main windows', [src(f, ['windows'])])
    b.put('CrysNwinSup', len(W) - len(mains), str(len(W) - len(mains)), 'supplementary windows', [src(f, ['windows'])])
    tabs = sorted({W[w]['sid'].split('_')[0] for w in mains})
    b.put('CrysNtablesMain', len(tabs), str(len(tabs)), 'recipe tables covered by the main windows', [src(f, ['windows', 'A*', 'sid'])])
    for rkey, rt in (('review_round1', 'RevOne'), ('review', 'RevTwo')):
        for k, st in (('windows', 'Windows'), ('ai_total', 'Loaded'), ('removed', 'Removed'), ('added', 'Added'), ('added_in_scope', 'AddedScope'), ('retagged', 'Retagged'),
                      ('kept_second_pass_additions', 'KeptSecond'), ('outlines', 'Outlines'), ('outlines_in_scope', 'InScope')):
            n = b.get(f, [rkey, k])
            b.put(f'Crys{rt}{st}', n, num(n), f'author review of the AI crystal outlines, {"first" if rt == "RevOne" else "second"} review: {k}', [src(f, [rkey, k])])
    added = {}
    for fn in ('review_main_2026-11-28.json', 'review_extra_2026-11-28.json'):
        for w, v in b.json(CM + fn)['windows'].items():
            added[w[0]] = added.get(w[0], 0) + sum('aid' not in it for it in v['items'])
    if sum(added.values()) != b.get(f, ['review_round1', 'added']): raise SystemExit('first-review additions do not add up')
    for k, st, w in (('A', 'Main', 'main'), ('B', 'Sup', 'supplementary')):
        b.put(f'CrysRevOneAdded{st}', added.get(k, 0), str(added.get(k, 0)), f'outlines the author added in the first review, {w} windows', [CM + 'review_main_2026-11-28.json', CM + 'review_extra_2026-11-28.json'])
    b.direct('CrysNlargeCertain', f, ['certain_large_main'], 'str', 'certain large particles in the main windows (protocol minimum 60)')


def strata(b):
    f = X + 'crystal_strata.json'
    for z, zt in (('z3', 'Zthree'), ('z4', 'Zfour'), ('z5', 'Zfive')):
        n = b.get(f, ['reference_counts', f'{z}_min3', 'overall|all'])
        b.put(f'StrataNinst{zt}', n, num(n), f'EDS-derived reference instances (>= 3 px at 448), threshold {z}', [src(f, ['reference_counts', f'{z}_min3', 'overall|all'])])
    base = ['groups', 'main', 'variants', 'z4_min3']
    for k, st, w in (('overall|all', 'All', 'all instances'), ('area|3-4', 'Aone', 'area 3-4 px'), ('area|5-9', 'Atwo', 'area 5-9 px'), ('area|10-19', 'Athree', 'area 10-19 px'),
                     ('area|20-49', 'Afour', 'area 20-49 px'), ('area|>=50', 'Afive', 'area >= 50 px'), ('phase|gypsum', 'Gyp', 'gypsum-like'), ('phase|halite', 'Hal', 'halite-like'),
                     ('phase|other', 'Oth', 'other'), ('phase|unlabelled', 'Unl', 'unlabelled (area < 5 px)')):
        node = b.get(f, base + ['pooled', k])
        n = node['n_instances']
        b.put(f'StrataN{st}', n, num(n), f'reference instances, {w} (z=4, >= 3 px, 448 grid)', [src(f, base + ['pooled', k, 'n_instances'])])
        for m, mt, fmt in (('recall', 'Rec', f2), ('iou_window', 'IoUwin', f2), ('iou_full', 'IoUfull', f2), ('coverage', 'Cov', f2),
                           ('beyond_window_pairs', 'BeyondPairs', pct), ('beyond_window_instances', 'BeyondInst', pct), ('phase_window_bacc', 'Bacc', f2)):
            if not finite(node.get(m)): continue
            if m == 'phase_window_bacc' and k == 'phase|unlabelled': continue
            b.put(f'Strata{st}{mt}', node[m], fmt(node[m]), f'main model (5 seeds, pooled), {w}: {m} (EDS-derived reference z=4)', [src(f, base + ['pooled', k, m])])
        if k.startswith('area') and finite(node.get('recall')):
            b.put(f'Strata{st}RecPct', node['recall'], pct(node['recall'], 1), f'seed recall in percent, {w}', [src(f, base + ['pooled', k, 'recall'])])
    b.v('StrataAllPrec', f, base + ['pooled', 'overall|all', 'precision'], 'main model: pooled seed precision (z=4)', f2)
    for ph, st in (('gypsum', 'Gyp'), ('halite', 'Hal'), ('other', 'Oth')):
        b.v(f'Strata{st}ClassRec', f, base + ['pooled', 'overall|all', f'phase_window_recall_{ph}'], f'main model: share of matched {ph} reference instances classified as {ph} (window label, all matched pairs)', f2)
        b.v(f'Strata{st}ClassRecFull', f, base + ['pooled', 'overall|all', f'phase_full_recall_{ph}'], f'same with the label of the whole instance', f2)
        b.v(f'StrataPrecPred{st}', f, base + ['pooled', f'predicted_phase|{ph}', 'precision'], f'main model: seed precision of seeds predicted {ph}', f2)
    for m, st in (('seed_recall', 'SeedR'), ('seed_precision', 'SeedP'), ('region_iou', 'IoUwin'), ('region_iou_full', 'IoUfull'), ('phase_bacc', 'Bacc'), ('phase_bacc_nearest_proto', 'Proto')):
        b.v(f'StrataDrop{st}', f, base + ['droplet_average', m], f'main model, droplet average (steps-table convention): {m}', f2)
    for z, zt in (('z3', 'Zthree'), ('z4', 'Zfour'), ('z5', 'Zfive')):
        for mn, st in (('min3', 'Mthree'), ('min12', 'Mtwelve'), ('min50', 'Mfifty')):
            b.v(f'StrataRec{zt}{st}', f, ['groups', 'main', 'variants', f'{z}_{mn}', 'droplet_average', 'seed_recall'], f'main model seed recall, droplet average, reference {z}, minimum area {mn[3:]} px')
    # confusion of matched pairs: share of 'other'
    c = b.get(f, base + ['confusion_mean_over_seeds', 'phase_window', 'overall|all'])
    tot = sum(map(sum, c)); share = sum(c[2]) / tot
    b.put('StrataMatchedOtherShare', share, pct(share), "share of 'other' among the matched, labelled seed-instance pairs (window label, counts averaged over seeds)",
          [src(f, base + ['confusion_mean_over_seeds', 'phase_window', 'overall|all'])])
    n = b.get(f, ['reference_counts', 'z4_min3'])
    lab = n['overall|all'] - n['phase|unlabelled']
    b.put('StrataNlabelled', lab, num(lab), 'reference instances with a phase label (area >= 5 px), z=4', [src(f, ['reference_counts', 'z4_min3'])])
    sh = n['phase|other'] / lab
    b.put('StrataOtherShare', sh, pct(sh), "share of 'other' among the labelled reference instances", [src(f, ['reference_counts', 'z4_min3'])])
    # sensitivity models minus main model (seeds 0-2)
    for cid, t, what in (('r6', 'RadSix', 'window radius 6'), ('r15', 'RadFifteen', 'window radius 15'), ('r20', 'RadTwenty', 'window radius 20'),
                         ('z3', 'ZThree', 'threshold z=3'), ('z5', 'ZFive', 'threshold z=5')):
        p = ['differences', f'{cid} - main_s012 @ z4_min3', 'droplet_average']
        for m, st in (('seed_recall', 'SeedR'), ('seed_precision', 'SeedP'), ('region_iou', 'IoUwin'), ('region_iou_full', 'IoUfull'), ('phase_bacc', 'Bacc')):
            b.d(f'Sens{t}D{st}', f, p + [m], f'{what} minus main model (seeds 0-2), {m}, droplet average, common reference z=4, recipe bootstrap')
        for m, st in (('seed_recall', 'SeedR'), ('seed_precision', 'SeedP'), ('region_iou', 'IoUwin'), ('region_iou_full', 'IoUfull'), ('phase_bacc', 'Bacc')):
            b.v(f'Sens{t}{st}', f, ['groups', cid, 'variants', 'z4_min3', 'droplet_average', m], f'{what} model, {m}, droplet average, common reference z=4', f2)
    for cid, t in (('z3', 'ZThree'), ('z5', 'ZFive')):
        for who, w in ((cid, 'Own'), ('main_s012', 'MainOn')):
            for m, st in (('seed_recall', 'SeedR'), ('seed_precision', 'SeedP'), ('region_iou', 'IoUwin')):
                b.v(f'Sens{t}{w}{st}', f, ['groups', who, 'variants', f'{cid}_min3', 'droplet_average', m],
                    f'{"model trained at " + cid if w == "Own" else "main model (seeds 0-2)"} on the {cid} reference: {m}, droplet average')
    # AI-assisted reference
    g = X + 'crystal_sens.json'
    tab = ['tables', 'main windows, certain particles', 'metrics']
    for m, st in (('detection, all', 'DetAll'), ('detection, large', 'DetLarge'), ('precision', 'Prec')):
        b.v(f'SensMainAI{st}', g, tab + [m, 'main', 'value'], f'main model (seeds 0-2) on the AI-assisted reference, main windows: {m}', pct)
        for cid, t in (('r6', 'RadSix'), ('r15', 'RadFifteen'), ('r20', 'RadTwenty'), ('z3', 'ZThree'), ('z5', 'ZFive')):
            b.v(f'Sens{t}AI{st}', g, tab + [m, cid, 'value'], f'{cid} model on the AI-assisted reference, main windows: {m}', pct)
            b.d(f'Sens{t}AID{st}', g, tab + [m, cid, 'difference_from_main'], f'{cid} model minus main model on the AI-assisted reference (main windows): {m}, window bootstrap')


def fidelity(b):
    f = X + 'map_fidelity.json'
    for el in ('Mg', 'S', 'Ca', 'Cl'):
        for lv, lt in list(SIGMA.items()) + (list(BANDS.items()) if el in ('Mg', 'S') else []):
            b.v(f'FidIn{el}{lt}', f, ['groups', 'main', 'r_in', el, lv, 'mean'], f'main model, correlation inside the droplet of the {el} map, scale {lv} (224 grid)', f2)
            node = b.get(f, ['groups', 'main', 'r_in', el, lv])
            b.put(f'FidIn{el}{lt}CI', node['ci95'], rng(*node['ci95']), f'95% recipe-bootstrap interval of FidIn{el}{lt}', [src(f, ['groups', 'main', 'r_in', el, lv, 'ci95'])])
            if lv in ('S2', 'S4', 'S8', 'S16', 'B2-4', 'B4-8', 'B8-16'):
                b.v(f'FidCeil{el}{lt}', f, ['ceiling', 'block4', 'in', el, lv, 'mean'], f'ceiling (sqrt split-half reliability) of the {el} reference inside the droplet, scale {lv}', f2)
        for lv, lt in SIGMA.items():
            b.d(f'FidDIn{el}{lt}', f, ['main_minus_C0', 'r_in', el, lv], f'main (896) minus C0 (448), correlation inside the droplet, {el}, {lv}', dec=3)
        b.v(f'FidWhole{el}Sfour', f, ['groups', 'main', 'r_full', el, 'S4', 'mean'], f'main model, whole-image correlation, {el}, sigma 4', f2)
        for g, gt in (('C0', 'Czero'), ('pre896', 'PreBig'), ('pre448', 'PreSmall')):
            b.v(f'Fid{gt}In{el}Sfour', f, ['groups', g, 'r_in', el, 'S4', 'mean'], f'{g}: correlation inside the droplet, {el}, sigma 4', f2)
    for el in ('Mg', 'S'):
        for lv, lt in BANDS.items():
            b.d(f'FidDIn{el}{lt}', f, ['main_minus_C0', 'r_in', el, lv], f'main (896) minus C0 (448), correlation inside the droplet, {el}, band {lv}')
        for lv in ('S0', 'S1', 'S2', 'S4', 'S8', 'S16'):
            b.v(f'FidAmp{el}{SIGMA[lv]}', f, ['groups', 'main', 'amplitude_ratio_in', el, lv, 'mean'], f'main model, amplitude ratio inside the droplet (sd prediction / reliability-corrected sd reference), {el}, {lv}', f2)
        for lev in ('0.25', '0.5', '0.75', '1', '2'):
            b.v(f'FidMeanRatio{el}{LV[lev]}', f, ['groups', 'main', 'mean_ratio', 'MgSO4', lev, el, 'median'], f'main model: median over droplets of predicted / reference in-droplet mean of {el} at {lev} mM MgSO4', f2)
    px = b.get(f, ['pixel_224_um'])
    b.put('FidPxH', px['horizontal_median'], f2(px['horizontal_median']), 'median horizontal size of a 224-grid pixel (um, nominal)', [src(f, ['pixel_224_um', 'horizontal_median'])])
    b.put('FidPxV', px['vertical_median'], f2(px['vertical_median']), 'median vertical size of a 224-grid pixel (um, nominal)', [src(f, ['pixel_224_um', 'vertical_median'])])


def resolution(b):
    f = X + 'resolution.json'
    for g, t in (('main', 'Main'), ('C0', 'Czero'), ('C2', 'Ctwo')):
        for m, st, fm in (('R2_mean3', 'Three', f3), ('R2_NaHCO3', 'Na', f3), ('R2_CaCl2', 'Ca', f3), ('R2_MgSO4', 'Mg', f3), ('R2_CaMg', 'CaMg', f3),
                          ('MAE_NaHCO3', 'MAENa', f3), ('MAE_CaCl2', 'MAECa', f3), ('MAE_MgSO4', 'MAEMg', f3), ('bias_MgSO4_2mM', 'BiasMgTwo', sgn)):
            b.v(f'Res{t}{st}', f, ['concentration', g, 'mean', m], f'resolution comparison, {g} ({"896" if g == "main" else "448"} input), {m}, recipe test folds, 5 seeds', fm)
        b.v(f'Res{t}PredMgTwo', f, ['concentration', g, 'mean_prediction_2mM'], f'{g}: mean predicted MgSO4 (mM) at the 2 mM level')
    for pair, pt, what in (('main_minus_C0', 'Main', 'main (896) minus C0 (448)'), ('C2_minus_C0', 'Ctwo', 'C2 (448 + substrate statistics) minus C0')):
        for m, st in (('R2_mean3', 'Three'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg'), ('R2_CaMg', 'CaMg'), ('MAE_MgSO4', 'MAEMg'), ('bias_MgSO4_2mM', 'BiasMgTwo')):
            b.d(f'ResD{pt}{st}', f, ['pairs', pair, 'metrics', m], f'resolution comparison: {what}, {m}, paired recipe bootstrap')
    w, h = map(int, list(b.get(X + 'disclosure.json', ['sizes', 'metadata', 'sem_size']))[0].split('x'))
    s = [src(X + 'disclosure.json', ['sizes', 'metadata', 'sem_size'])]
    b.put('ResDownH', w / 896, f1(w / 896), 'horizontal reduction factor from the native SEM width to 896 px', s)
    b.put('ResDownV', h / 896, f1(h / 896), 'vertical reduction factor from the native SEM height to 896 px', s)


def calibration(b):
    f = X + 'levels.json'
    rec = ['splits', 'recipe', 'objects']
    objs = [('ours', 'Ours', 'our single model'), ('ours_ens', 'Ens', 'our 7-run ensemble'), ('base:swin_tiny_patch4_window7_224', 'Swin', 'Swin-T single'),
            ('reader', 'Reader', 'EDS reader (augmented)'), ('C0', 'Czero', 'C0 (448)')]
    for o, t, what in objs:
        for lev in ('0.25', '0.5', '0.75', '1', '2'):
            b.v(f'Cal{t}BiasMg{LV[lev]}', f, rec + [o, 'levels', 'MgSO4', lev, 'bias'], f'{what}: signed bias (predicted - true, mM) of MgSO4 at {lev} mM, recipe split', lambda v: sgn(v, 2))
        for s in ('NaHCO3', 'CaCl2'):
            b.v(f'Cal{t}Bias{S[s]}Two', f, rec + [o, 'bias_2mM', s], f'{what}: signed bias of {s} at 2 mM (mM), recipe split', lambda v: sgn(v, 2))
        for s in SALTS:
            b.v(f'Cal{t}Slope{S[s]}', f, rec + [o, 'slopes', s, 'pred_on_true', 'slope'], f'{what}: slope of predicted on true {s}', f2)
        b.v(f'Cal{t}SlopeInvMg', f, rec + [o, 'slopes', 'MgSO4', 'true_on_pred', 'slope'], f'{what}: slope of true on predicted MgSO4', f2)
    day = ['splits', 'session', 'objects']
    for o, t, what in (('ours', 'DayOurs', 'our single model, days held out'), ('base:tf_efficientnetv2_s', 'DayEff', 'EfficientNetV2-S, days held out')):
        for lev in ('0.25', '0.5', '0.75', '1', '2'):
            b.v(f'Cal{t}BiasMg{LV[lev]}', f, day + [o, 'levels', 'MgSO4', lev, 'bias'], f'{what}: signed bias of MgSO4 at {lev} mM', lambda v: sgn(v, 2))
    for i, (a, bb) in enumerate((('ours', 'reader'), ('ours', 'base:swin_tiny_patch4_window7_224'), ('ours', 'reader_noTTA'), ('ours_ens', 'base_ens:swin_tiny_patch4_window7_224'))):
        d = ['splits', 'recipe', 'differences', {'a': a, 'b': bb}]
        t = {0: 'Reader', 1: 'Swin', 2: 'ReaderNoTTA', 3: 'EnsSwin'}[i]
        b.d(f'CalD{t}RMg', f, d + ['R2_MgSO4'], f'{a} minus {bb}: R2 of MgSO4, recipe split')
        b.d(f'CalD{t}BiasMgTwo', f, d + ['bias_2mM_MgSO4'], f'{a} minus {bb}: bias of MgSO4 at 2 mM (positive = smaller under-estimate)')
    d = ['splits', 'session', 'differences', {'a': 'ours', 'b': 'base:tf_efficientnetv2_s'}]
    b.d('CalDDayEffRMg', f, d + ['R2_MgSO4'], 'ours minus EfficientNetV2-S, days held out: R2 of MgSO4')
    b.d('CalDDayEffBiasMgTwo', f, d + ['bias_2mM_MgSO4'], 'ours minus EfficientNetV2-S, days held out: bias of MgSO4 at 2 mM')
    # conformal coverage
    for o, t, what in (('ours_ens', 'Ens', '7-run ensemble'), ('ours', 'Ours', 'single model')):
        for lvl, L in (('80', 'Eighty'), ('90', 'Ninety'), ('95', 'NinetyFive')):
            if o == 'ours' and lvl != '90': continue
            for s in SALTS:
                p = rec + [o, 'coverage', 'droplet', lvl, s]
                b.v(f'Cal{t}Cov{L}{S[s]}', f, p + ['coverage'], f'{what}: split-conformal coverage at nominal {lvl}%, {s}, single droplets', pct if lvl != '95' else lambda v: pct(v, 1))
                if lvl == '90':
                    b.v(f'Cal{t}CovTop{S[s]}', f, p + ['by_true_level', '2', 'coverage'], f'{what}: coverage of the nominal 90% interval at the 2 mM level of {s}', pct)
                    b.v(f'Cal{t}Half{S[s]}', f, p + ['width_mM'], f'{what}: width (mM) of the nominal 90% interval of {s}', f2)
    for s in SALTS:
        p = day + ['ours', 'coverage', 'droplet', '90', s]
        b.v(f'CalDayCov{S[s]}', f, p + ['coverage'], f'our single model, days held out (descriptive): coverage at nominal 90%, {s}', pct)
        b.v(f'CalDayCovTop{S[s]}', f, p + ['by_true_level', '2', 'coverage'], f'days held out: coverage at 2 mM of {s} (descriptive)', pct)
    # recalibration
    for method, mt in (('none', 'None'), ('linear', 'Linear'), ('inverse', 'Inverse'), ('isotonic', 'Isotonic')):
        for s in SALTS:
            p = rec + ['ours', 'recalibration', method, s]
            b.v(f'CalRecal{mt}R{S[s]}', f, p + ['R2'], f'post-hoc recalibration ({method}) on validation predictions, our single model: test R2 of {s}', f3)
            b.v(f'CalRecal{mt}BiasTwo{S[s]}', f, p + ['bias_2mM'], f'recalibration ({method}): bias of {s} at 2 mM', lambda v: sgn(v, 2))
    # residual structure
    rs = ['splits', 'recipe', 'residual_structure']
    for bb, t in (('Swin-T [7-run ensemble]', 'Swin'), ('EDS reader [augmented]', 'Reader')):
        p = rs + ['correlation', {'a': 'ours [7-run ensemble]', 'b': bb}]
        b.v(f'CalResidCorr{t}', f, p + ['r_raw'], f'correlation of the MgSO4 residuals of our ensemble and {bb}', f2)
        b.v(f'CalResidCorr{t}Level', f, p + ['r_level_removed'], f'same after removing the level means', f2)
    for key, t in (('ours [7-run ensemble]', 'Ens'), ('ours [single models]', 'Ours'), ('Swin-T [7-run ensemble]', 'SwinEns'), ('Swin-T [single models]', 'Swin'), ('EDS reader [augmented]', 'Reader')):
        b.v(f'CalShared{t}', f, rs + ['shared_within_recipe', key, 'shared_share'], f'share of the squared MgSO4 error common to the replicates of a recipe, {key}', pct)
    b.v('CalSharedIndep', f, rs + ['shared_within_recipe', 'ours [7-run ensemble]', 'share_if_replicate_errors_were_independent'], 'share expected for independent replicate errors', pct)
    gb = rec + ['ours', 'grouped_bias']
    for mode in ('BEC', 'SEI'):
        b.v(f'CalBiasMode{mode}Mg', f, gb + ['detector mode', mode, 'bias_MgSO4'], f'our single model: signed MgSO4 bias in {mode} images, recipe split', sgn)
    days = b.get(f, gb + ['imaging day'])
    for s in ('MgSO4', 'CaCl2'):
        lo = min(days, key=lambda k: days[k][f'bias_{s}']); hi = max(days, key=lambda k: days[k][f'bias_{s}'])
        for k, st in ((lo, 'Lo'), (hi, 'Hi')):
            b.v(f'CalBiasDay{st}{S[s]}', f, gb + ['imaging day', k, f'bias_{s}'], f'{"most negative" if st == "Lo" else "most positive"} imaging-day bias of {s} (day {k}), our single model', sgn)
            b.put(f'CalBiasDay{st}{S[s]}Date', k, f'{int(k[-2:])}~August', f'imaging day of CalBiasDay{st}{S[s]}', [src(f, gb + ['imaging day'])])
    lv = rec + ['ours', 'grouped_bias', 'CaCl2 level (mM)']
    for lev in ('0.5', '0.75', '1', '1.5', '2'):
        b.v(f'CalBiasMgAtCa{LV[lev]}', f, lv + [lev, 'bias_MgSO4'], f'MgSO4 bias of our single model at {lev} mM CaCl2', sgn)
    # 22 August
    for key, t in (('Swin-T (single model)', 'Swin'), ('EfficientNetV2-S (single model)', 'Eff')):
        for k, st, w in (('held_out', 'Held', 'day held out'), ('recipe_split_same_droplets', 'CV', 'same droplets, recipe split'), ('other_held_out_days', 'Other', 'other held-out days')):
            b.v(f'CalAug{t}{st}', f, ['aug22', key, k], f'{key}: mean MgSO4 residual at 0.5 and 0.75 mM on 22 August, {w}', lambda v: sgn(v, 2))
    N = X + 'numbers_rev.json'
    folds = ['data', 'acquisition', 'fold_stats', 'Full']
    S_ = b.get(N, folds)
    k22 = min(S_, key=lambda k: S_[k]['sd_true'])
    others = sorted(k for k in S_ if k != k22)
    vals = [S_[k]['MAE'] for k in others]
    b.put('CalAugOtherFoldMAEs', vals, ', '.join(f2(v) for v in sorted(vals)), 'MgSO4 MAE of our single model on each of the four other day folds (sorted)', [src(N, folds)])
    ratios = [(S_[k]['sd_true'] / S_[k22]['sd_true']) ** 2 for k in others]
    b.put('CalAugVarRatio', [min(ratios), max(ratios)], f'{min(ratios):.1f}--{max(ratios):.1f}', 'variance of the true MgSO4 on the other day folds over that on the 22 August fold (range)', [src(N, folds)])


def probes(b):
    f = X + 'mg_probes.json'
    for fs, ft in (('inside', 'In'), ('ratio', 'Ratio'), ('outside', 'Out')):
        for sr, st in (('reference', 'Ref'), ('predicted', 'Pred')):
            for s in SALTS:
                b.v(f'Prb{ft}{st}{S[s]}', f, ['probes', 'summary', fs, sr, s], f'ridge probe R2 of {s} from {fs} features of the {"reference EDS maps" if sr == "reference" else "predicted maps (mean over seeds)"}', f2)
    for el in ('Mg', 'S', 'Ca', 'Cl', 'Na'):
        b.v(f'PrbRatioCorr{el}', f, ['probes', 'ratio_correlation', el, 'r'], f'correlation of predicted and reference inside/outside log ratio, {el}', f2)
    b.v('PrbReaderOrigMg', f, ['reader', 'conditions', 'original', 'R2_MgSO4'], 'EDS reader, original maps: R2 of MgSO4')
    for c, t in (('blur1', 'BlurOne'), ('blur2', 'BlurTwo'), ('blur4', 'BlurFour'), ('blur8', 'BlurEight'), ('flat_Mg', 'FlatMg'), ('flat_S', 'FlatS'), ('flat_Mg_S', 'FlatBoth')):
        b.d(f'PrbReader{t}D', f, ['reader', 'conditions', c, 'minus_original'], f'EDS reader, perturbed maps ({c}) minus original: R2 of MgSO4')
    conds = b.get(f, ['reader', 'conditions'])
    worst = min((c for c in conds if c != 'original'), key=lambda c: conds[c]['minus_original']['delta'])
    w = -conds[worst]['minus_original']['delta']
    b.put('PrbReaderMaxDrop', w, f3(w), f'largest drop of the reader R2 of MgSO4 over the seven perturbations ({worst})', [src(f, ['reader', 'conditions'])])


def sem_only(b):
    f = X + 'sem_only_check.json'
    b.direct('SocN', f, ['images', 'n'], 'int', 'raw SEM images regenerated (SEM-only inference check)')
    b.v('SocGreyMean', f, ['images', 'mean_abs_grey_diff'], 'mean absolute grey difference between regenerated and project inputs', f4)
    b.v('SocGreyWorstImage', f, ['images', 'largest_droplet_mean'], 'largest per-image mean grey difference', f3)
    b.direct('SocGreyMax', f, ['images', 'max_abs_grey_diff'], 'int', 'largest single-pixel grey difference')
    b.direct('SocNidentical', f, ['images', 'n_identical'], 'int', 'images identical after decoding')
    p = ['predictions', 'overall']
    b.v('SocPredMeanSD', f, p + ['mean_abs_diff_std'], 'mean absolute prediction difference in training-SD units (main_recipe_s0)', f5)
    b.v('SocPredMaxSD', f, p + ['max_abs_diff_std'], 'maximum absolute prediction difference in training-SD units', f3)
    b.v('SocPredMaxMM', f, p + ['max_abs_diff_element_mM'], 'maximum absolute difference of an element concentration (mM)', f3)
    b.v('SocPredMeanMM', f, p + ['mean_abs_diff_element_mM'], 'mean absolute difference of the element concentrations (mM)', f4)
    for s in SALTS:
        b.v(f'SocR{S[s]}', f, p + ['R2_sem_only', s], f'R2 of {s} from the regenerated inputs (seed 0, 8-fold augmentation)', f4)
        b.v(f'SocRstored{S[s]}', f, p + ['R2_stored', s], f'R2 of {s} of the stored predictions of seed 0', f4)


def disclosure(b):
    f = X + 'disclosure.json'
    m = ['md5', 'data', 'summary']
    for k, st in (('n_files', 'Nfiles'), ('n_groups', 'Ngroups'), ('n_files_in_groups', 'NfilesDup'), ('groups_across_droplets', 'NgroupsAcross'),
                  ('groups_within_one_droplet', 'NgroupsWithin'), ('groups_of_sem_files', 'NgroupsSem'), ('groups_crossing_train_and_test_recipe', 'NgroupsCross'),
                  ('groups_crossing_train_and_test_session', 'NgroupsCrossDay')):
        n = b.get(f, m + [k])
        b.put(f'Disc{st}', n, num(n), f'byte-identical files: {k}', [src(f, m + [k])])
    for mag, st in (('40', 'Forty'), ('43', 'FortyThree'), ('45', 'FortyFive'), ('50', 'Fifty'), ('55', 'FiftyFive')):
        b.direct(f'DiscMag{st}', f, ['sizes', 'magnification', 'all', mag], 'int', f'droplets imaged at {mag}x')
    sizes = {}
    for el in ELS:
        for k, n in b.get(f, ['sizes', 'file_sizes_data', f'{el}.jpeg']).items():
            sizes[k] = sizes.get(k, 0) + n
    dims = sorted(sizes, key=lambda k: int(k.split('x')[0]) * int(k.split('x')[1]))
    s = [src(f, ['sizes', 'file_sizes_data'])]
    for k, st, w in ((dims[0], 'Min', 'smallest'), (dims[-1], 'Max', 'largest')):
        a, c = k.split('x')
        b.put(f'DiscEdsSize{st}', k, f'${a}\\times{c}$', f'{w} exported EDS image (width x height, pixels)', s)
    big = b.get(f, ['sizes', 'metadata', 'eds_export', '1048x786'])
    b.put('DiscEdsNlarge', big, str(big), 'droplets with a 1048 x 786 EDS export (metadata)', [src(f, ['sizes', 'metadata', 'eds_export'])])
    r = ['registration']
    b.direct('DiscRegFallback', f, r + ['n_fallback'], 'int', 'droplets registered with the median transform')
    b.v('DiscRegScale', f, r + ['median_all_droplets', 's'], 'median scale of the accepted registration fits (all droplets)')
    b.v('DiscRegShiftX', f, r + ['median_all_droplets', 'tx'], 'median horizontal shift (grid px)', lambda v: sgn(v, 0))
    b.v('DiscRegShiftY', f, r + ['median_all_droplets', 'ty'], 'median vertical shift (grid px)', lambda v: sgn(v, 0))
    for key, st in (('s', 'Scale'), ('tx', 'ShiftX'), ('ty', 'ShiftY')):
        vals = [b.get(f, r + ['splits', sp, 'max_abs_change', key]) for sp in ('recipe', 'session', 'sessiondev')]
        b.put(f'DiscRegMaxChange{st}', max(vals), f3(max(vals)) if key == 's' else f'{max(vals):.0f}', f'largest change of the median {key} when fitted on training droplets only (all splits and folds)', [src(f, r + ['splits', '*', 'max_abs_change', key])])
    o = ['overlap', 'first_submission', 'total']
    for k, st in (('test', 'Test'), ('in_pretraining_train', 'Train'), ('in_pretraining_val', 'Val'), ('never_seen', 'Never')):
        b.direct(f'DiscOldOverlap{st}', f, o + [k], 'int', f'first submission, day-held-out test droplets: {k}')
    seen = b.get(f, o + ['in_pretraining_train']) + b.get(f, o + ['in_pretraining_val'])
    b.put('DiscOldOverlapSeen', seen, str(seen), 'first-submission day-held-out test droplets in the pretraining training or validation set', [src(f, o)])
    rv = ['overlap', 'revision', 'summary']
    for k, st in (('n_runs', 'Runs'), ('n_formal_runs', 'FormalRuns'), ('n_formal_runs_with_init', 'RunsInit'), ('n_formal_fold_checkpoints', 'Checkpoints'),
                  ('total_test_droplets_in_pretraining_train_or_val', 'Overlap')):
        b.direct(f'DiscNew{st}', f, rv + [k], 'int', f'revision runs checked for pretraining overlap: {k}')
    ph = ['phases', 'folds']
    for sp, st, n in (('recipe', 'Rec', 5), ('session', 'Day', 5)):
        c = [b.get(f, ph + [f'{sp}_fold{k}', 'n_fit_crystals']) for k in range(n)]
        s = [src(f, ph + [f'{sp}_fold*', 'n_fit_crystals'])]
        b.put(f'DiscPhaseNfit{st}', [min(c), max(c)], f'{num(min(c))}--{num(max(c))}', f'crystals used to fit the phase centroids per {sp} fold (range)', s)
    for key, st in (('all_data_new_masks', 'All'), ('all_data_first_submission', 'Old')):
        n = b.get(f, ['phases', 'full_data_fits', key, 'n'])
        b.put(f'DiscPhaseNfit{st}', n, num(n), f'crystals of the all-droplet centroid fit ({key})', [src(f, ['phases', 'full_data_fits', key, 'n'])])
    for ref, rt, w in (('changed_against_all_data_new_masks', 'New', 'all-droplet centroids on the new masks'), ('changed_against_all_data_first_submission', 'Old', 'first-submission centroids')):
        for sps, st in ((('recipe',), 'Rec'), (('session',), 'Day'), (('recipe', 'session', 'sessiondev'), 'All')):
            c = [b.get(f, ph + [f'{sp}_fold{k}', 'training_reference_crystals', 'all_droplets', ref]) for sp in sps for k in range(5)]
            b.put(f'DiscPhaseChange{rt}{st}', [min(c), max(c)], f'{100 * min(c):.1f}--{100 * max(c):.1f}\\%',
                  f'share of labelled reference crystals changing label against {w}, range over {"/".join(sps)} folds', [src(f, ph + ['*', 'training_reference_crystals', 'all_droplets', ref])])
    els = b.get(f, ['phases', 'elements']); phs = b.get(f, ['phases', 'phases'])
    for sp, st in (('recipe', 'Rec'), ('session', 'Day')):
        cents = [b.get(f, ph + [f'{sp}_fold{k}', 'centroids']) for k in range(5)]
        for p, pel in (('gypsum', ('Ca', 'S', 'O')), ('halite', ('Cl', 'Na')), ('other', ('Ca', 'Cl', 'S'))):
            for e in pel:
                c = [x[phs.index(p)][els.index(e)] for x in cents]
                b.put(f'DiscEnrich{st}{p.capitalize()}{e}', [min(c), max(c)], f'{min(c):.1f}--{max(c):.1f}', f'enrichment of {e} at the {p} centroid, range over the {sp} folds', [src(f, ph + [f'{sp}_fold*', 'centroids'])])
    allc = b.get(f, ['phases', 'full_data_fits', 'all_data_new_masks', 'centroids'])
    for p, pel in (('gypsum', ('Ca', 'S', 'O')), ('halite', ('Cl', 'Na'))):
        for e in pel:
            c = allc[phs.index(p)][els.index(e)]
            b.put(f'DiscEnrichAll{p.capitalize()}{e}', c, f2(c), f'enrichment of {e} at the all-droplet {p} centroid (new masks, information only)', [src(f, ['phases', 'full_data_fits', 'all_data_new_masks', 'centroids'])])
    # droplet masks
    q = b.json(DM + 'qc_v2.json')
    s = [DM + 'qc_v2.json']
    iou = [v['iou_old'] for v in q.values()]
    ch = sum(x < 0.9 for x in iou)
    b.put('DiscMaskN', len(q), str(len(q)), 'droplet training masks', s)
    b.put('DiscMaskChanged', ch, str(ch), 'new droplet masks with IoU below 0.9 against the first-submission mask', s)
    half = sum(x < 0.5 for x in iou)
    b.put('DiscMaskChangedHalf', half, str(half), 'of those, IoU below 0.5', s)
    rest = sorted(x for x in iou if x >= 0.9)
    med = (rest[(len(rest) - 1) // 2] + rest[len(rest) // 2]) / 2
    b.put('DiscMaskRestN', len(rest), str(len(rest)), 'droplets whose mask changed little (IoU >= 0.9)', s)
    b.put('DiscMaskRestMedian', med, f3(med), 'median IoU of the new and the old mask over those droplets', s)
    area = sum(v['area'] for v in q.values()) / len(q)
    b.put('DiscMaskAreaNew', area, f3(area), 'mean droplet area as a fraction of the frame, new masks', s)
    srcs = {}
    for v in q.values(): srcs[v['source']] = srcs.get(v['source'], 0) + 1
    names = {'network': ('Refined', 'network outline moved to the outer deposit'), 'hand': ('Traced', 'outline traced individually (by the AI, see protocol amendment 8)'),
             'network-kept': ('Unshrunk', 'network outline kept without the inward shift')}
    if set(srcs) != set(names): raise SystemExit(f'unexpected mask sources {srcs}')
    for k, (t, what) in names.items():
        b.put(f'DiscMask{t}', srcs[k], str(srcs[k]), f"droplet masks with source '{k}' in qc_v2.json: {what}", s)
    doubt = b.json(DM + 'doubt.json')
    b.put('DiscMaskDoubt', len(doubt), str(len(doubt)), 'droplet masks flagged as uncertain at the edge', [DM + 'doubt.json'])


def old_new(b):
    f = X + 'old_new.json'
    sel = lambda split, label, which: ['metrics', split, {'label': label}, which, 'mean']
    for split, T in (('recipe', 'Rec'), ('session', 'Day')):
        for m, st in (('R2_mean3', 'Three'), ('R2_el7', 'Seven'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg'),
                      ('MAE_NaHCO3', 'MAENa'), ('MAE_CaCl2', 'MAECa'), ('MAE_MgSO4', 'MAEMg')):
            b.v(f'Old{T}{st}', f, sel(split, 'Ours (single model)', 'old') + [m], f'first submission, our single model, {m}, {split} split (recomputed)')
    for m, st in (('R2_mean3', 'Three'), ('R2_el7', 'Seven')):
        b.v(f'OldEns{st}', f, sel('recipe', 'Ours, 7-run ensemble', 'old') + [m], f'first submission, 7-run ensemble, {m}, recipe split')
    for label, t in (('ConvNeXt-T', 'ConvNeXt'), ('EfficientNetV2-S', 'EffNet'), ('Swin-T', 'Swin')):
        for split, T in (('recipe', 'Rec'), ('session', 'Day')):
            b.v(f'Old{t}{T}Three', f, sel(split, label, 'old') + ['R2_mean3'], f'first submission, {label}, 3-salt R2, {split} split (no test-time augmentation)')
    for ver, w in (('first_submission', 'Old'), ('revision', 'New')):
        for split, T in (('recipe', 'Rec'), ('session', 'Day')):
            p = ['primary', ver, split]
            b.d(f'{w}Gap{T}Three', f, p + ['difference'], f'{ver}: ours minus the strongest baseline ({b.get(f, p + ["strongest"])}), 3-salt R2, {split} split')
            b.put(f'{w}Best{T}Name', b.get(f, p + ['strongest']), b.get(f, p + ['strongest']), f'{ver}: strongest baseline, {split} split', [src(f, p + ['strongest'])])
    o = b.get(f, sel('session', 'Ours (single model)', 'old') + ['R2_el7'])
    obest = b.get(f, ['primary', 'first_submission', 'session', 'strongest'])
    ob = b.get(f, sel('session', obest, 'old') + ['R2_el7'])
    b.put('OldGapDaySeven', o - ob, sgn(o - ob), f'first submission: ours minus {obest}, 7-element mean R2, days held out', [src(f, sel('session', obest, 'old'))])
    sub = ['day_subsets', 'rows']
    for subset, st in (('seen', 'Seen'), ('never', 'Never')):
        n = b.get(f, ['day_subsets', 'n', subset])
        b.put(f'OldNsub{st}', n, str(n), f'day-held-out test droplets {"seen" if subset == "seen" else "never seen"} by the first-submission pretraining', [src(f, ['day_subsets', 'n', subset])])
        for label, t in (('Ours (single model)', 'Ours'), ('EfficientNetV2-S', 'EffNet'), ('ConvNeXt-T', 'ConvNeXt')):
            for which, w in (('old', 'Old'), ('new', 'New')):
                p = sub + [{'subset': subset, 'label': label}, which]
                node = b.get(f, p)
                key = ['mean', 'R2_mean3'] if 'mean' in node else ['R2_mean3']
                b.v(f'{w}Sub{st}{t}Three', f, p + key, f'{label}, {w.lower()} results, 3-salt R2 on the {n} droplets {subset} by the old pretraining')
    sd = ['same_droplets', 'rows']
    for proto, pt in (('按配方划分', 'Rec'), ('按天留出', 'Day')):
        for s in SALTS:
            b.v(f'OldSame{pt}{S[s]}', f, sd + [{'label': 'Ours (single model)', 'protocol': proto}, 'old', f'R2_{s}'], f'first submission, same 379 droplets, {pt}: R2 of {s}')
    sec = E + 'secondary.json'
    for proto, pt, w in (('recipe_cv', 'Rec', 'recipe-grouped CV'), ('day_held_out', 'Day', 'days held out')):
        for m, st in (('R2_mean3', 'Three'), ('R2_NaHCO3', 'Na'), ('R2_CaCl2', 'Ca'), ('R2_MgSO4', 'Mg')):
            b.v(f'NewSame{pt}{st}', sec, ['same_droplets', 'groups', 'Ours (single model)', proto, m], f'revision, the same 379 droplets, {w}: {m} of our single model')
    n = b.get(sec, ['same_droplets', 'n'])
    b.put('NewSameN', n, str(n), 'droplets of the same-droplet comparison', [src(sec, ['same_droplets', 'n'])])
    for key, T in (('按配方划分', 'Rec'), ('按天留出', 'Day')):
        b.v(f'OldDropIoU{T}', f, ['droplet_iou', key, 'old', 'mean'], f'first submission droplet IoU against its own training mask, {T}', f2)
        b.v(f'NewDropIoU{T}', f, ['droplet_iou', key, 'new', 'mean'], f'revision droplet IoU against its own training mask, {T}', f2)
    rc = ['reference_crystals']
    for ver, w in (('old', 'Old'), ('new', 'New')):
        for k, st in (('total', 'Total'), ('median_per_droplet', 'Median'), ('droplets_without_instance', 'None')):
            n = b.get(f, rc + [ver, k])
            b.put(f'{w}Inst{st}', n, num(n), f'{ver} reference crystals (hot spots >= 3 px at 448): {k}', [src(f, rc + [ver, k])])
    for cond, c in (('conc', 'Pred'), ('conc_swap_maps', 'Other'), ('conc_true_MgS', 'MgS'), ('conc_true_maps', 'All')):
        for s in SALTS:
            b.v(f'OldSwap{c}{S[s]}', f, ['swap', 'old', 'conditions', cond, 'R2', s], f'first-submission map-swap experiment ({cond}): R2 of {s}; attribution withdrawn')


def thesis(b):
    f = X + 'thesis_metrics.json'
    for model, t in (('single', 'Single'), ('ensemble', 'Ens')):
        for k, st in (('r2_element_mean', 'ElementMean'), ('r2_flat', 'Flat'), ('r2_recipe_flat', 'RecipeFlat'), ('null_flat', 'NullFlat'),
                      ('null_element_mean', 'NullElementMean'), ('hardness_droplet', 'Hard'), ('hardness_recipe', 'HardRecipe')):
            if model == 'ensemble' and k.startswith('null'): continue
            fm = pct if k.startswith('hardness') else f2 if k != 'null_element_mean' else f3
            b.v(f'Thesis{t}{st}', f, [model, 'fold', k, 'mean'], f'metric definition {k}, {model}, recipe split fold mean (same predictions)', fm)


def batch(b):
    f = E + 'day.json'
    rp = ['splits', 'recipe', 'reference_predictors']
    for key, t in (('imaging day (train)', 'Day'), ('detector mode (train)', 'Mode'), ('all training droplets (train)', 'Global'),
                   ('imaging day (train+val)', 'DayTV'), ('detector mode (train+val)', 'ModeTV')):
        b.v(f'Batch{t}Na', f, rp + [key, 'fold', 'R2', 'NaHCO3'], f'no-image predictor [{key}], recipe split: R2 of NaHCO3', f2)
        b.v(f'Batch{t}MAENa', f, rp + [key, 'fold', 'MAE', 'NaHCO3'], f'no-image predictor [{key}], recipe split: MAE of NaHCO3 (mM)', f3)
    for s in ('CaCl2', 'MgSO4'):
        b.v(f'BatchDay{S[s]}', f, rp + ['imaging day (train)', 'fold', 'R2', s], f'imaging-day mean predictor: R2 of {s}, recipe split', f2)
    sp = ['splits', 'session', 'reference_predictors']
    for key, t in (('imaging day (train)', 'HeldDay'), ('detector mode (train)', 'HeldMode'), ('detector mode (train+val)', 'HeldModeTV')):
        b.v(f'Batch{t}Na', f, sp + [key, 'pooled', 'R2', 'NaHCO3'], f'no-image predictor [{key}], days held out (pooled): R2 of NaHCO3', f2)
        b.v(f'Batch{t}MAENa', f, sp + [key, 'pooled', 'MAE', 'NaHCO3'], f'no-image predictor [{key}], days held out: MAE of NaHCO3', f3)
    wd = ['splits', 'recipe', 'within_day_R2']
    for model, t in (('Ours (single model)', 'Ours'), ('Ours, 7-run ensemble', 'Ens'), ('Swin-T', 'Swin'), ('Swin-T, 7-run ensemble', 'SwinEns')):
        for s in SALTS:
            b.v(f'BatchWithin{t}{S[s]}', f, wd + [model, s], f'within-imaging-day R2 of {s}, {model}, recipe split', f2)
    for s in ('CaCl2', 'MgSO4'):
        b.v(f'BatchWithinHeld{S[s]}', f, ['splits', 'session', 'within_day_R2', 'Ours (single model)', s], f'within-day R2 of {s}, our single model, days held out', f2)
    auc = ['splits', 'recipe', 'auc_two_table_days']
    dates = (('2021-08-16', 'Sixteen'), ('2021-08-19', 'Nineteen'), ('2021-08-23', 'Twentythree'))
    for date, dt in dates:
        n = b.get(f, auc + [date])
        b.put(f'BatchAUC{dt}Nlow', n['n_low'], str(n['n_low']), f'{date}: droplets of the lower NaHCO3 level', [src(f, auc + [date, 'n_low'])])
        b.put(f'BatchAUC{dt}Nhigh', n['n_high'], str(n['n_high']), f'{date}: droplets of the higher NaHCO3 level', [src(f, auc + [date, 'n_high'])])
        b.put(f'BatchAUC{dt}Levels', n['levels_mM'], f'{n["levels_mM"][0]:g} and {n["levels_mM"][1]:g}', f'{date}: the two NaHCO3 levels (mM)', [src(f, auc + [date, 'levels_mM'])])
        for model, t in (('Ours (single model)', 'Ours'), ('Ours, 7-run ensemble', 'Ens')):
            p = auc + [date, 'models', model]
            node = b.get(f, p)
            b.put(f'BatchAUC{dt}{t}', node['auc'], f2(node['auc']), f'AUC of predicted NaHCO3 on {date}, {model}', [src(f, p + ['auc'])])
            b.put(f'BatchAUC{dt}{t}CI', node['ci95'], rng(*node['ci95']), f'95% interval of that AUC', [src(f, p + ['ci95'])])
    models = b.get(f, auc + ['2021-08-23', 'models'])
    singles = [models[x]['auc'] for x, _ in MODEL_TAG]
    enss = [models[f'{x}, 7-run ensemble']['auc'] for x in ('Swin-T', 'ConvNeXt-T', 'DINOv2 ViT-S/14', 'EfficientNetV2-S')]
    s = [src(f, auc + ['2021-08-23', 'models'])]
    b.put('BatchAUCTwentythreeBaseRange', [min(singles), max(singles)], rng(min(singles), max(singles)), 'range of the 23 August AUC over the 11 single baselines', s)
    b.put('BatchAUCTwentythreeBaseEnsRange', [min(enss), max(enss)], rng(min(enss), max(enss)), 'range of the 23 August AUC over the four baseline ensembles', s)
    dt_ = ['splits', 'recipe', 'detector', 'both_mode_tables']
    for model, t in (('Ours (single model)', 'Ours'), ('Ours, 7-run ensemble', 'Ens'), ('Swin-T, 7-run ensemble', 'SwinEns')):
        for table, tt in (('T2', 'Two'), ('T3', 'Three')):
            p = dt_ + [model, table, 'all droplets', 'SEI_minus_BEC_pred']
            b.d(f'BatchShift{t}Table{tt}', f, p, f'{model}: predicted NaHCO3 (mM) in SEI minus BEC for recipe table {table} (one true level), recipe split', dec=2)
    ours = b.get(f, dt_ + ['Ours (single model)'])
    vals = [ours[t_]['all droplets']['SEI_minus_BEC_pred']['delta'] for t_ in ('T2', 'T3')]
    vals += [b.get(f, dt_ + ['Ours, 7-run ensemble', t_, 'all droplets', 'SEI_minus_BEC_pred', 'delta']) for t_ in ('T2', 'T3')]
    b.put('BatchShiftOursRange', [min(vals), max(vals)], rng(min(vals), max(vals)), 'range of the detector-mode shift of NaHCO3 over our single model and ensemble and both tables', [src(f, dt_)])
    bm = ['splits', 'session', 'detector', 'by_mode', 'Ours (single model)']
    for mode in ('BEC', 'SEI'):
        for s in SALTS:
            b.v(f'BatchHeld{mode}{S[s]}', f, bm + [mode, 'R2', s], f'our single model, days held out, {mode} droplets: R2 of {s}', f2)
    rm = ['splits', 'recipe', 'detector', 'by_mode', 'Ours (single model)']
    for mode in ('BEC', 'SEI'):
        b.direct(f'BatchN{mode}', f, rm + [mode, 'n'], 'int', f'droplets imaged in {mode} mode')
    rows = b.get(f, ['splits', 'session', 'day_table'])
    for r in rows:
        if r['model'] != 'Ours (single model)': continue
        d = int(r['date'][-2:])
        word = {14: 'Fourteen', 17: 'Seventeen', 20: 'Twenty', 21: 'TwentyOne', 22: 'TwentyTwo', 27: 'TwentySeven', 28: 'TwentyEight'}[d]
        p = ['splits', 'session', 'day_table', {'model': 'Ours (single model)', 'date': r['date'], 'table': r['table']}]
        b.v(f'BatchHeldNaPred{word}', f, p + ['pred_NaHCO3'], f'days held out: mean predicted NaHCO3 (mM) of our single model on {d} August (true {r["true_NaHCO3"]:g} mM, n = {r["n"]})', f2)
    for date, table, word in (('2021-08-19', 2, 'Nineteen'), ('2021-08-23', 3, 'Twentythree')):
        p = ['splits', 'recipe', 'day_table', {'model': 'Ours (single model)', 'date': date, 'table': table}]
        b.v(f'BatchBiasNaPred{word}', f, p + ['pred_NaHCO3'], f'recipe split: mean predicted NaHCO3 of table {table} on {date}', f2)
        b.v(f'BatchBiasNaTrue{word}', f, p + ['true_NaHCO3'], f'design NaHCO3 (mM) of those droplets', lambda v: f'{v:g}')
    days = sorted({r['date'] for r in b.get(f, ['splits', 'recipe', 'day_table'])})
    held = sorted({r['date'] for r in rows})
    b.put('BatchNdays', len(days), str(len(days)), 'imaging days', [src(f, ['splits', 'recipe', 'day_table'])])
    b.put('BatchNheldDays', len(held), str(len(held)), 'imaging days that form the day-held-out test sets', [src(f, ['splits', 'session', 'day_table'])])


def cost(b):
    f = X + 'cost_rev.json'
    row = lambda key: ['timing', {'key': key}]
    T = {r['key']: r for r in b.json(f)['timing']}
    for key, t in (('main_single', 'Single'), ('main_tta8', 'SingleTta'), ('ensemble7_single', 'Ens'), ('ensemble7_tta8', 'EnsTta')):
        b.v(f'Cost{t}MiB', f, row(key) + ['peak_allocated_MiB'], f'peak allocated GPU memory (MiB), {key}', num)
        q = T[key]['ms']
        b.put(f'Cost{t}IQR', [q['q25'], q['q75']], f'{q["q25"]:.0f}--{q["q75"]:.0f}', f'interquartile range of the time per image (ms), {key}', [src(f, row(key) + ['ms'])])
    b.put('CostEnsParams', T['ensemble7_single']['params']['total'], f'{T["ensemble7_single"]["params"]["total"] / 1e6:.0f}', 'parameters (millions) of the 7-run ensemble', [src(f, row('ensemble7_single') + ['params', 'total'])])
    bt = [r for k, r in T.items() if k.startswith('base_') and k.endswith('_tta8')]
    ms = [r['ms']['median'] for r in bt]; mem = [r['peak_allocated_MiB'] for r in bt]
    s = [src(f, ['timing', 'base_*_tta8'])]
    b.put('CostBaseTtaMs', [min(ms), max(ms)], f'{min(ms):.0f}--{max(ms):.0f}', 'range of the time per image (ms) of the 11 baselines with 8-fold augmentation', s)
    b.put('CostBaseTtaMiB', [min(mem), max(mem)], f'{min(mem):.0f}--{max(mem):.0f}', 'range of the peak allocated memory (MiB) of the baselines, 8-fold augmentation', s)
    ours = T['main_tta8']['ms']['median']
    r = [ours / max(ms), ours / min(ms)]
    b.put('CostRatioBase', r, f'{r[0]:.1f}--{r[1]:.1f}', 'time of our model with augmentation over that of the slowest and fastest baseline with augmentation', s + [src(f, row('main_tta8'))])
    for key, t in (('base_swin_tiny_patch4_window7_224', 'Swin'), ('base_tf_efficientnetv2_s', 'EffNet'), ('staged', 'Staged')):
        for v, vt in (('single', ''), ('tta8', 'Tta')):
            b.v(f'Cost{t}{vt}Ms', f, row(f'{key}_{v}') + ['ms', 'median'], f'median ms per image, {key}, {v}', f1)
        b.put(f'Cost{t}Params', T[f'{key}_single']['params']['total'], f'{T[f"{key}_single"]["params"]["total"] / 1e6:.1f}', f'parameters (millions), {key}', [src(f, row(f'{key}_single') + ['params', 'total'])])
    for th, t in (('1', 'One'), ('16', 'Sixteen')):
        for key, kt in (('total_main_896', 'Main'), ('total_baseline_448', 'Base')):
            b.v(f'CostPre{kt}{t}', f, ['preprocessing', 'by_threads', th, key, 'median'], f'CPU preprocessing (ms per image, decode to normalised tensor), {key}, {th} OpenCV thread(s)', lambda v: f'{v:.0f}')
    g = [x for x in b.json(f)['training']['table'] if x['prefix'].startswith('base_') and x.get('n_fold_runs')]
    mins = [x['train_minutes_per_fold']['median'] for x in g]
    b.put('CostBaseTrainMin', [min(mins), max(mins)], f'{min(mins):.0f}--{max(mins):.0f}', 'range over the baseline groups of the median training minutes per fold (shared cards)', [src(f, ['training', 'table'])])


def zoom(b):
    for e in json.loads((b.root / (IMG + 'extra_macros.json')).read_text()):
        if e['file'] != IMG + 'figure_macros.json': raise SystemExit(f'unexpected source of {e["name"]}: {e["file"]}')
        b.direct(e['name'], e['file'], e['path'], e['format'], e['definition'])


def figures(b):
    """numbers quoted by the captions of the image figures (values the figure scripts plotted)."""
    f = IMG + 'plotted_intro.json'
    for i, s in enumerate(SALTS):
        b.v(f'FigIntroPred{S[s]}', f, ['salts_pred', i], f'fig_intro droplet: predicted {s} (mM), single model main_recipe_s0', f2)
        b.v(f'FigIntroRecipe{S[s]}', f, ['salts_recipe', i], f'fig_intro droplet: design {s} (mM)', lambda v: f'{v:g}')
    sid = b.get(f, ['sid'])
    b.put('FigIntroDroplet', sid, sid.replace('_rep', '').replace('_', '-'), 'droplet of fig_intro', [src(f, ['sid'])])
    f = IMG + 'plotted_gallery.json'
    for kind, k in (('good', 'Good'), ('typical', 'Typical'), ('poor', 'Poor')):
        for i, s in enumerate(SALTS):
            b.v(f'FigGal{k}Pred{S[s]}', f, [kind, 'salts_pred_single_seed0', i], f'fig_gallery_steps, {kind} droplet: predicted {s} (mM), single model main_recipe_s0', f2)
            b.v(f'FigGal{k}Ens{S[s]}', f, [kind, 'salts_pred_ensemble', i], f'fig_gallery_steps, {kind} droplet: predicted {s} (mM), 7-run ensemble', f2)
            b.v(f'FigGal{k}Recipe{S[s]}', f, [kind, 'salts_recipe', i], f'fig_gallery_steps, {kind} droplet: design {s} (mM)', lambda v: f'{v:g}')
    f = IMG + 'plotted_data.json'
    r = b.get(f, ['mg_inside_mean_over_outside_mean'])
    b.put('FigDataMgExcess', r - 1, pct(r - 1), 'fig_data droplet: mean grey level of the exported Mg map inside the droplet above that outside (ratio of means minus 1)', [src(f, ['mg_inside_mean_over_outside_mean'])])
    f = IMG + 'plotted_zoom.json'
    key = 'NaHCO$_3$$^{\\dagger}$'
    for v, lev in enumerate(b.get(f, ['g', key, 'levels'])):
        b.v(f'FigZoomSeedsNa{LV[f"{lev:g}"]}', f, ['g', key, 'mean', v], f'fig_zoom(g): mean seeds per droplet at NaHCO3 = {lev:g} mM (confounded with acquisition batch)', lambda x: f'{x:.0f}')


ALL = [primary, development, baselines, reference, ablations, interventions, swaps, tradeoff, droplet_ref, crystal_reference, strata, fidelity,
       resolution, calibration, probes, sem_only, disclosure, old_new, thesis, batch, cost, zoom, figures]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default=str(Path(__file__).resolve().parents[2]), help='revision/work')
    ap.add_argument('--out', default='../manuscript_rev/numbers', help='output folder, relative to --root')
    ap.add_argument('--derived_rel', default='../manuscript_rev/numbers/derived.json', help='path of derived.json relative to --root')
    a = ap.parse_args()
    b = Builder(a.root, a.derived_rel)
    counts = []
    for fn in ALL:
        n0 = len(b.entries); fn(b); counts.append((fn.__name__, len(b.entries) - n0))
    old = set(json.loads((b.root / (X + 'numbers_rev.json')).read_text())['macros'])
    clash = sorted(old & b.seen)
    if clash: raise SystemExit(f'names already produced by manuscript_numbers.py: {clash}')
    out = (b.root / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in (('derived.json', b.derived), ('extra_macros.json', b.entries)):
        tmp = out / f'.{name}.tmp'
        tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n'); os.replace(tmp, out / name)
    for n, c in counts: print(f'{n}: {c}')
    print(f'{len(b.entries)} extra macros ({len(b.derived)} computed, {len(b.entries) - len(b.derived)} direct) -> {out}')


if __name__ == '__main__':
    main()
