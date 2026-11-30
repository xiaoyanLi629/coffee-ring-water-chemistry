#!/usr/bin/env python
"""Metrics and verdicts of the interventions and swaps (protocol, 14th amendment, section 1.6). CPU only, reads the files
of iv_run.py.

usage (cwd = revision/work):
  python scripts/rev_extra/eval_interventions.py --part test                         # formal: results/rev_extra -> results/rev_eval_extra
  python scripts/rev_extra/eval_interventions.py --part val --iv <dir> --donors <dir> --out ../cache/_selftest_extra/... \
      --folds 0 --allow_incomplete                                                    # self-test on validation outputs

Writes interventions.json, interventions.md, node.csv and swap.csv.

Node level: salt concentrations of the 8-transform mean, R^2 and MAE as in eval_common (recipe split: mean over folds),
every metric per seed and then averaged; differences between conditions with the paired recipe bootstrap (1000 draws,
seed 0). |change| = mean absolute change of the predicted salt concentration against the unmodified prediction (mM).

Swaps: dyhat = swapped - unmodified prediction of the recipient, dy = true concentration of donor - recipient (mM).
  transfer coefficient tau_j = sum dyhat_j dy_j / sum dy_j^2 over all pairs of all folds (not reported if every dy_j = 0)
  rho_j = tau_j(condition) / tau_j(full swap, same pairs and seeds), only if the interval of the full swap excludes 0
  dMAE = |swapped - truth| - |unmodified - truth| of the recipient; this and |change|: recipe split mean over folds,
  session split pooled
  G = [sum tau(X_C) - sum tau(X_B)] / sum tau(full), sums over CaCl2 and MgSO4, set R10; bypass share sum tau(X_B) / sum tau(full)
  tau, rho, G and the shares are computed per seed and averaged over seeds.
Intervals of pair quantities: two-way recipe bootstrap, 1000 draws, seed 0, the same random stream as recipe_resamples():
in every draw and fold recipe r is drawn m(r) times; pair (i, d) has weight m(r_i) m(r_d), a pair within one recipe m(r_i).
No correction for multiple comparisons.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iv_common import OUT_EVAL, OUT_EXTRA, RUN_GROUPS, SPLIT_FILE, WORK, check_out_dir, save_csv, save_json, save_text, sha256_file   # noqa: E402
import numpy as np                                                                                              # noqa: E402
from eval_common import (BOOT_SEED, N_BOOT, SALTS, Group, Meta, Split, boot_values, ci_of, difference, evaluate, fmt, fmt_ci,   # noqa: E402
                         md_table, protocol_info, recipe_of, recipe_resamples, to_salts)

GROUPS = [('recipe', 'main_recipe'), ('session', 'main_session'), ('recipe', 'noglobal'), ('recipe', 'noglobal_detach')]
GROUP_LABEL = {'main_recipe': '主模型（按配方划分）', 'main_session': '主模型（按天留出划分）', 'noglobal': '无全局旁路版（按配方划分）',
               'noglobal_detach': '无全局旁路且切断概念梯度版（按配方划分）'}
R2_KEYS = ['R2_mean3'] + [f'R2_{s}' for s in SALTS] + ['R2_CaMg']
MAE_KEYS = ['MAE_mean3'] + [f'MAE_{s}' for s in SALTS] + ['MAE_CaMg']
CHANGE_KEYS = SALTS + ['mean3', 'CaMg']
ABS = '\\|Δŷ\\|'                                   # a bare | would split a markdown table cell
CONTRASTS = [('液滴 D', 'D_ref', 'D_ctl'), ('种子 S', 'S_ref', 'S_ctl'), ('区域 A', 'A_ref', 'A_ctl'), ('物相 π', 'P_ref', 'P_ctl'),
             ('元素图 M（7 张）', 'M_ref', 'M_ctl'), ('元素图 M（只换 Mg、S）', 'M_refMgS', 'M_ctlMgS'), ('环带统计 R', 'R_ref', 'orig'),
             ('组合 REF-ALL 减 CTL-ALL', 'REF_ALL', 'CTL_ALL')]
DESTRUCTIVE = [('液滴 D（面积减半）', 'D_destr'), ('种子 S（随机位置）', 'S_destr'), ('区域 A（只留种子核）', 'A_destr'),
               ('物相 π（石膏与石盐互换）', 'P_destr'), ('环带统计 R（换成供体）', 'R_donor')]
HARDENING = [('液滴 D', 'D_ctl'), ('种子 S', 'S_ctl'), ('区域 A', 'A_ctl'), ('物相 π', 'P_ctl'), ('元素图 M（7 张）', 'M_ctl'),
             ('元素图 M（Mg、S）', 'M_ctlMgS'), ('全部硬化 H', 'H')]
DELTA_KEYS = [f'R2_{s}' for s in SALTS] + ['R2_mean3', 'R2_CaMg']
KEPT_CHANNELS = ('无全局旁路版仍保留的通道有连续取值的元素图、液滴概率与径向图、进入生长代价的种子 logit、背景 logit、8 维像素嵌入（进入区域生长和物相残差网络）、'
                 '种子数目与位置、区域面积与径向位置、软物相概率和环带统计，因此只称“无全局旁路版”，不称严格瓶颈。')


def verdict_contrast(ci):
    return '把该节点换成参考值能改善预测' if ci[0] > 0 else '换成参考值使预测变差' if ci[1] < 0 else '没有可检出的差别'


def verdict_destructive(ci):
    return '浓度预测依赖该节点' if ci[1] < 0 else '未检出依赖'


def verdict_hardening(ci):
    if ci[1] < 0: return '精度下降：这部分依赖可能来自超出名义概念的信息，也可能只是分布偏移，本实验不能区分'
    return '硬化后精度反而较高' if ci[0] > 0 else '未检出硬化代价'


def verdict_G(ci):
    if ci[0] > 0: return '供体与受体不一致时，CaCl2 和 MgSO4 的预测更多跟随概念通路'
    if ci[1] < 0: return '供体与受体不一致时，CaCl2 和 MgSO4 的预测更多跟随旁路'
    return '两条通路的影响没有可检出的差别，不能说浓度主要由中间输出决定'


# ---------------------------------------------------------------- loading
class Fold:
    def __init__(self, iv, run, fold, part):
        d = Path(iv) / run / f'fold{fold}'
        self.done = json.loads((d / 'done.json').read_text())
        assert self.done['part'] == part and self.done['repro']['passed'], f'{d}: part {self.done["part"]} or reproduction check not passed'
        assert part != 'test' or self.done['whole_fold']
        load = lambda n: dict(np.load(d / n))
        self.heads, self.node, self.swap = load('heads.npz'), load('node.npz'), load('swap.npz')
        self.ids = np.array([str(i) for i in self.heads['sample_ids']])
        assert list(self.ids) == sorted(self.ids) and np.array_equal(self.node['sample_ids'], self.heads['sample_ids']) and np.array_equal(self.swap['sample_ids'], self.heads['sample_ids'])
        self.mu, self.sd, self.target = self.heads['y_mean'], self.heads['y_std'], np.asarray(self.heads['target'], np.float64)

    def mM(self, std):
        """(..., 8, 7) standardised predictions -> mean over the transforms -> (..., 7) mM."""
        return np.asarray(std, np.float64).mean(-2) * self.sd + self.mu


def load_group_runs(iv, group, folds, part, meta, split, allow, missing):
    runs, data = [], []
    for run in RUN_GROUPS[group]:
        have = [f for f in folds if (Path(iv) / run / f'fold{f}' / 'done.json').is_file()]
        if len(have) != len(folds):
            missing.append(f'{run}: folds {sorted(set(folds) - set(have))} not available')
            continue
        data.append([Fold(iv, run, f, part) for f in folds]); runs.append(run)
    if runs and not allow and len(runs) != len(RUN_GROUPS[group]):
        raise SystemExit(f'ABORT: incomplete group {group}: {missing} (--allow_incomplete for self-tests)')
    for s, seed in enumerate(data):
        for k, f in enumerate(folds):
            x = seed[k]
            assert np.array_equal(x.ids, data[0][k].ids) and np.allclose(x.target, data[0][k].target)
            assert np.abs(to_salts(x.target) - meta.salts(x.ids)).max() < 1e-4, 'targets disagree with the recipe concentrations'
            want = split.folds[f][part]
            assert (list(x.ids) == want) if x.done['whole_fold'] else set(x.ids) <= set(want), f'{runs[s]} fold {f}: droplets differ from the split'
    return runs, data


# ---------------------------------------------------------------- node level
def node_analysis(group, tag, runs, data, n_boot):
    conds = [str(c) for c in data[0][0].node['conditions']]
    assert all([str(c) for c in x.node['conditions']] == conds for seed in data for x in seed)
    mode = 'fold' if tag == 'recipe' else 'pooled'
    ids = [x.ids for x in data[0]]
    R = recipe_resamples(ids, n_boot, BOOT_SEED)
    pred = {c: [[x.mM(x.node['pred'][k]) for x in seed] for seed in data] for k, c in enumerate(conds)}       # cond -> seed -> fold -> (N,7)
    E, B, res = {}, {}, dict(runs=runs, mode=mode, n_droplets=int(sum(map(len, ids))), conditions={})
    for c in conds:
        for p in pred[c]:
            for f, x in enumerate(p):
                assert np.isfinite(x).all(), f'{group}: condition {c} has non-finite predictions on fold index {f}'
        g = Group.build(c, [[(ids[f], pred[c][s][f], data[s][f].target) for f in range(len(ids))] for s in range(len(runs))], runs)
        E[c], B[c] = evaluate(g, mode), boot_values(g, mode, R)
        E[c]['mean']['MAE_CaMg'] = (E[c]['mean']['MAE_CaCl2'] + E[c]['mean']['MAE_MgSO4']) / 2
        B[c]['MAE_CaMg'] = (B[c]['MAE_CaCl2'] + B[c]['MAE_MgSO4']) / 2
    for c in conds:
        per_seed = []
        for s in range(len(runs)):
            d = [np.abs(to_salts(pred[c][s][f]) - to_salts(pred['orig'][s][f])) for f in range(len(ids))]
            per_seed.append(np.mean([x.mean(0) for x in d], 0) if mode == 'fold' else np.concatenate(d).mean(0))
        m = np.mean(per_seed, 0)
        change = {**{s: m[j] for j, s in enumerate(SALTS)}, 'mean3': m.mean(), 'CaMg': m[1:].mean()}
        res['conditions'][c] = dict(metrics={k: E[c]['mean'][k] for k in R2_KEYS + MAE_KEYS}, abs_change_mM=change,
                                    minus_orig=None if c == 'orig' else {k: difference(E[c], B[c], E['orig'], B['orig'], k) for k in R2_KEYS + MAE_KEYS})

    def pair(rows, verdict):
        out = []
        for label, a, b in rows:
            if a in conds and b in conds:
                d = {k: difference(E[a], B[a], E[b], B[b], k) for k in R2_KEYS + MAE_KEYS}
                out.append(dict(node=label, a=a, b=b, difference=d, verdict={k: verdict(d[k]['ci95']) for k in R2_KEYS}))
        return out
    res['contrast_reference_minus_control'] = pair(CONTRASTS, verdict_contrast)
    res['destructive_minus_orig'] = pair([(l, c, 'orig') for l, c in DESTRUCTIVE], verdict_destructive)
    res['hardening_minus_orig'] = pair([(l, c, 'orig') for l, c in HARDENING], verdict_hardening)
    if 'P_destr' in conds:
        res['phase_direction'] = phase_direction(data, pred, R, mode)
    res['diagnostics'] = node_diagnostics(conds, data)
    return res


def phase_direction(data, pred, R, mode):
    """mean change of CaCl2 and NaHCO3 after exchanging the gypsum and halite probabilities, separately for droplets whose
    identity-frame predicted gypsum area fraction exceeds the halite fraction and for the reverse."""
    S, F = len(data), len(data[0])
    frac = [[data[s][f].heads['phase_frac0'] for f in range(F)] for s in range(S)]
    change = [[to_salts(pred['P_destr'][s][f]) - to_salts(pred['orig'][s][f]) for f in range(F)] for s in range(S)]
    rows = [('gypsum', 'CaCl2', 1, -1), ('gypsum', 'NaHCO3', 0, +1), ('halite', 'CaCl2', 1, +1), ('halite', 'NaHCO3', 0, -1)]
    out = []
    for larger, salt, j, sign in rows:
        member = [[(frac[s][f][:, 0] > frac[s][f][:, 1]) if larger == 'gypsum' else (frac[s][f][:, 1] > frac[s][f][:, 0]) for f in range(F)] for s in range(S)]

        def value(idx):
            v = []
            for s in range(S):
                parts = [change[s][f][idx[f], j][member[s][f][idx[f]]] for f in range(F)]
                if mode == 'pooled':
                    x = np.concatenate(parts); v.append(x.mean() if len(x) else np.nan)
                else:
                    m = [p.mean() for p in parts if len(p)]; v.append(np.mean(m) if m else np.nan)
            return float(np.nanmean(v)) if np.isfinite(v).any() else float('nan')
        point = value([np.arange(len(data[0][f].ids)) for f in range(F)])
        ci, bad = ci_of([value(idx) for idx in R])
        ok = (ci[0] > 0) if sign > 0 else (ci[1] < 0)
        opposite = (ci[1] < 0) if sign > 0 else (ci[0] > 0)
        out.append(dict(larger_phase=larger, salt=salt, expected='上升' if sign > 0 else '下降', mean_change_mM=point, ci95=ci, n_nonfinite=bad,
                        n_droplets_per_seed=[int(sum(m.sum() for m in member[s])) for s in range(S)],
                        verdict='符合预期' if ok else '方向相反' if opposite else '区间包含 0 或无法计算'))
    n_neither = [int(sum((frac[s][f][:, 0] == frac[s][f][:, 1]).sum() for f in range(F))) for s in range(S)]
    all_ok = all(r['verdict'] == '符合预期' for r in out)
    return dict(rows=out, droplets_with_equal_fractions_per_seed=n_neither,
                verdict='四个变化量的区间都在预期一侧，浓度头按预期方向读取物相身份' if all_ok else '浓度头没有按预期方向读取物相身份')


def node_diagnostics(conds, data):
    S = len(data)
    cat = lambda s, k: np.concatenate([x.node[k] for x in data[s]], 1)                    # (C,N,8)
    n_ref = np.concatenate([x.node['n_ref'] for x in data[0]])
    out = dict(droplets=int(len(n_ref)), droplets_without_reference_instance=int((n_ref == 0).sum()), reference_instances_mean=float(n_ref.mean()), conditions={})
    for c, name in enumerate(conds):
        d = {}
        ns = np.stack([cat(s, 'n_seeds')[c] for s in range(S)])
        d['seeds_mean'] = float(ns[ns >= 0].mean()) if (ns >= 0).any() else None
        m = np.stack([cat(s, 'matched')[c] for s in range(S)])
        ok = (m >= 0) & (ns > 0)
        if ok.any():
            d['matched_fraction_mean'] = float((m[ok] / ns[ok]).mean())
            lab = np.stack([cat(s, 'labelled')[c] for s in range(S)])
            d['labelled_fraction_mean'] = float((lab[ok] / ns[ok]).mean()) if (lab[ok] >= 0).all() else None
        z = np.stack([cat(s, 'zero_fallback')[c] for s in range(S)])
        if (z >= 0).any():
            d['matched_seeds_left_without_pixels_total'] = int(z[z >= 0].sum())
        k = np.stack([cat(s, 'ctl_seeds')[c] for s in range(S)])
        if (k >= 0).any():
            short = np.where(k >= 0, n_ref[None, :, None] - k, 0)
            d['control_seed_shortfall'] = dict(droplet_transforms_short=int((short > 0).sum()), seeds_missing_total=int(short.sum()), seeds_wanted_total=int((n_ref[None, :, None] * (k >= 0)).sum()))
        out['conditions'][name] = d
    if 'rand_n' in data[0][0].node:
        w = np.concatenate([x.node['rand_wanted'] for seed in data for x in seed]); n = np.concatenate([x.node['rand_n'] for seed in data for x in seed])
        out['random_seed_shortfall'] = dict(droplets_short=int((w > n).sum()), seeds_missing_total=int((w - n).sum()), seeds_wanted_total=int(w.sum()))
    return out


# ---------------------------------------------------------------- swaps
def recipe_counts(ids_by_fold, n_boot, seed=BOOT_SEED):
    """m(r) of every draw: list over folds of (n_boot, recipes of the fold); the random stream of recipe_resamples()."""
    rng = np.random.default_rng(seed)
    ur = [np.unique(recipe_of(i)) for i in ids_by_fold]
    out = [np.zeros((n_boot, len(u))) for u in ur]
    for b in range(n_boot):
        for f, u in enumerate(ur):
            out[f][b] = np.bincount(np.searchsorted(u, rng.choice(u, len(u))), minlength=len(u))
    return out, ur


class Pairs:
    """all pairs of all folds (same table for every seed), their salts and bootstrap weights."""

    def __init__(self, data, meta, n_boot):
        F = len(data[0])
        counts, ur = recipe_counts([x.ids for x in data[0]], n_boot)
        cols = {k: [] for k in ('fold', 'set', 'order', 'y_r', 'y_d', 'same_table', 'W')}
        self.keys = []
        for f in range(F):
            x = data[0][f]; sw = x.swap
            for seed in data[1:]:
                for k in ('recipient', 'donor', 'set', 'order'):
                    assert np.array_equal(seed[f].swap[k], sw[k]), 'the donor pairs differ between seeds'
            rec, don = [str(s) for s in sw['recipient']], [str(s) for s in sw['donor']]
            pos = {s: i for i, s in enumerate(x.ids)}
            ri = np.array([pos[s] for s in rec]); di = np.array([pos[s] for s in don])
            rr = np.searchsorted(ur[f], recipe_of(rec)); rd = np.searchsorted(ur[f], recipe_of(don))
            Y = to_salts(x.target)
            cols['fold'].append(np.full(len(rec), f)); cols['set'].append(np.array([str(s) for s in sw['set']])); cols['order'].append(sw['order'])
            cols['y_r'].append(Y[ri]); cols['y_d'].append(Y[di])
            cols['same_table'].append(np.array([a.split('_')[0] == b.split('_')[0] for a, b in zip(rec, don)]))
            cols['W'].append(np.where(rr == rd, counts[f][:, rr], counts[f][:, rr] * counts[f][:, rd]))
            self.keys.append((ri, di))
        for k in ('fold', 'set', 'order', 'y_r', 'y_d', 'same_table'):
            setattr(self, k, np.concatenate(cols[k]))
        self.W = np.concatenate(cols['W'], 1)                                          # (B,P)
        self.dy = np.where(np.abs(self.y_d - self.y_r) < 1e-9, 0.0, self.y_d - self.y_r)
        self.F = F

    def mask(self, name, table=None):
        m = (self.set == 'R10') & (self.order < 5) if name == 'R5' else self.set == name
        if table is not None:
            m = m & (self.same_table if table == 'same' else ~self.same_table)
        return m


def seed_arrays(data, P):
    """-> orig (S,P,3) unmodified salts of the recipient, {condition: (S,P,3) swapped salts, NaN where not computed},
    {condition: seed indices with that condition}."""
    orig, swapped, have = [], {}, {}
    names = [str(h) for h in data[0][0].swap['head_conditions']]
    for s, seed in enumerate(data):
        o, per = [], {c: [] for c in names + ['X_M', 'X_M_unaligned']}
        for f, x in enumerate(seed):
            ri, di = P.keys[f]
            base = to_salts(x.mM(x.heads['pred']))
            o.append(base[ri])
            sw = x.swap
            for h, c in enumerate(names):
                per[c].append(to_salts(x.mM(sw['head_pred'][h])))
            assert np.abs(per['X_full'][-1] - base[di]).max() < 1e-3, 'full swap differs from the donor prediction'
            for c, key in (('X_M', 'xm_pred'), ('X_M_unaligned', 'xm_unaligned')):
                v = np.full((len(ri), 3), np.nan)
                ok = np.isfinite(sw[key]).all((1, 2))
                if ok.any():
                    v[ok] = to_salts(x.mM(sw[key][ok]))
                per[c].append(v)
        orig.append(np.concatenate(o))
        for c, v in per.items():
            v = np.concatenate(v)
            if np.isfinite(v).any():
                swapped.setdefault(c, {})[s] = v
                have.setdefault(c, []).append(s)
    return np.stack(orig), swapped, have


def tau_of(dyhat, dy, W):
    """dyhat (S,n,3), dy (n,3), W (B,n) -> point (S,3), boot (S,B,3); NaN where sum dy^2 = 0."""
    den = (dy ** 2).sum(0)
    ok = den > 1e-12
    num = (dyhat * dy[None]).sum(1)
    point = np.where(ok, num / np.where(ok, den, 1), np.nan)
    denb = W @ (dy ** 2)
    boot = np.stack([(W @ (d * dy)) / np.where(denb > 1e-12, denb, np.nan) for d in dyhat])
    boot[:, :, ~ok] = np.nan
    return point, boot


def agg_of(x, fold, W, mode, F):
    """pair means of x (S,n,3): recipe split mean over folds, session split pooled -> point (3,), boot (B,3)."""
    groups = [fold == f for f in range(F)] if mode == 'fold' else [np.ones(len(fold), bool)]
    groups = [g for g in groups if g.any()]
    point = np.mean([[xs[g].mean(0) for g in groups] for xs in x], (0, 1))
    boot = []
    for xs in x:
        per = []
        for g in groups:
            den = W[:, g].sum(1)
            per.append((W[:, g] @ xs[g]) / np.where(den > 0, den, np.nan)[:, None])
        per = np.stack(per)
        n = np.isfinite(per).sum(0)
        boot.append(np.where(n > 0, np.nansum(per, 0) / np.maximum(n, 1), np.nan))
    return point, np.mean(boot, 0)


def stat(point, boot):
    ci, bad = ci_of(boot)
    return dict(value=float(point), ci95=ci, n_nonfinite=bad)


def swap_row(P, orig, swapped, full, seeds, mask, mode, transfer=True):
    """quantities of one condition on one pair set, restricted to the seed indices `seeds`."""
    x = np.stack([swapped[s][mask] for s in seeds]); o = orig[seeds][:, mask]; xf = np.stack([full[s][mask] for s in seeds])
    if not np.isfinite(x).all():
        raise RuntimeError('pairs of a requested set are missing')
    y_r, dy, W, fold = P.y_r[mask], P.dy[mask], P.W[:, mask], P.fold[mask]
    out = dict(n_pairs=int(mask.sum()), salts={s: {} for s in SALTS})
    dmae = agg_of(np.abs(x - y_r[None]) - np.abs(o - y_r[None]), fold, W, mode, P.F)
    change = agg_of(np.abs(x - o), fold, W, mode, P.F)
    for j, s in enumerate(SALTS):
        out['salts'][s]['dMAE'] = stat(dmae[0][j], dmae[1][:, j]); out['salts'][s]['abs_change'] = stat(change[0][j], change[1][:, j])
    if transfer:
        tp, tb = tau_of(x - o, dy, W)
        fp, fb = tau_of(xf - o, dy, W)
        for j, s in enumerate(SALTS):
            e = out['salts'][s]
            if not np.isfinite(tp[:, j]).all():
                e['tau'] = None; e['rho'] = None; continue
            e['tau'] = stat(tp[:, j].mean(), tb[:, :, j].mean(0))
            full_stat = stat(fp[:, j].mean(), fb[:, :, j].mean(0))
            e['tau_full'] = full_stat
            lo, hi = full_stat['ci95']
            with np.errstate(divide='ignore', invalid='ignore'):
                e['rho'] = stat((tp[:, j] / fp[:, j]).mean(), (tb[:, :, j] / fb[:, :, j]).mean(0)) if (lo > 0 or hi < 0) else None
    return out


def leakage(P, orig, swapped, seeds):
    """G and the path shares on R10, CaCl2 + MgSO4, and the shares of every salt."""
    m = P.mask('R10')
    t = {}
    for c in ('X_C', 'X_B', 'X_full'):
        x = np.stack([swapped[c][s][m] for s in seeds])
        t[c] = tau_of(x - orig[seeds][:, m], P.dy[m], P.W[:, m])
    out = dict(set='R10', n_pairs=int(m.sum()), n_seeds=len(seeds), tau={})
    for c, (p, b) in t.items():
        out['tau'][c] = {s: (None if not np.isfinite(p[:, j]).all() else stat(p[:, j].mean(), b[:, :, j].mean(0))) for j, s in enumerate(SALTS)}

    def ratio(f):
        """f(tau dict) -> per seed (or seed x draw) value; point and interval of the seed mean."""
        with np.errstate(divide='ignore', invalid='ignore'):
            p = f({c: v[0] for c, v in t.items()}); b = f({c: v[1] for c, v in t.items()})
        return stat(p.mean(0), b.mean(0))
    cm = lambda a: a[..., 1] + a[..., 2]
    out['G_CaMg'] = ratio(lambda v: (cm(v['X_C']) - cm(v['X_B'])) / cm(v['X_full']))
    out['G_verdict'] = verdict_G(out['G_CaMg']['ci95'])
    out['bypass_share'] = dict(CaMg=ratio(lambda v: cm(v['X_B']) / cm(v['X_full'])))
    out['concept_share'] = dict(CaMg=ratio(lambda v: cm(v['X_C']) / cm(v['X_full'])))
    out['remainder_1_minus_both'] = dict(CaMg=ratio(lambda v: 1 - (cm(v['X_C']) + cm(v['X_B'])) / cm(v['X_full'])))
    for j, s in enumerate(SALTS):
        if np.isfinite(t['X_full'][0][:, j]).all():
            out['bypass_share'][s] = ratio(lambda v: v['X_B'][..., j] / v['X_full'][..., j])
            out['concept_share'][s] = ratio(lambda v: v['X_C'][..., j] / v['X_full'][..., j])
            out['remainder_1_minus_both'][s] = ratio(lambda v: 1 - (v['X_C'][..., j] + v['X_B'][..., j]) / v['X_full'][..., j])
    return out


def swap_analysis(group, tag, runs, data, meta, n_boot):
    mode = 'fold' if tag == 'recipe' else 'pooled'
    P = Pairs(data, meta, n_boot)
    orig, swapped, have = seed_arrays(data, P)
    res = dict(runs=runs, mode=mode, n_pairs={s: int(P.mask(s).sum()) for s in ('R10', 'R5', 'ST4', 'SR')}, rows=[])
    full = swapped['X_full']
    sets = ['R10', 'R5', 'ST4', 'SR'] if tag == 'recipe' else ['R10', 'R5', 'SR']
    for cond in swapped:
        seeds = have[cond]
        for name in sets:
            if cond in ('X_M', 'X_M_unaligned'):
                allowed = {str(s) for s in data[seeds[0]][0].swap['xm_sets' if cond == 'X_M' else 'xm_unaligned_sets']}
                if name not in allowed:
                    continue
            subsets = [None] + (['same', 'other'] if tag == 'recipe' and name in ('R10', 'R5') else [])
            for table in subsets:
                mask = P.mask(name, table)
                if not mask.any():
                    continue
                row = swap_row(P, orig, swapped[cond], full, seeds, mask, mode, transfer=name != 'SR')
                res['rows'].append(dict(condition=cond, set=name, donor_table=table or 'all', runs=[runs[s] for s in seeds], **row))
    if 'X_C' in swapped:
        res['leakage'] = leakage(P, orig, swapped, have['X_C'])
    else:
        res['bypass_share_by_structure'] = 0.0
    empty = [int((x.swap['xm_empty'] == 1).sum()) for seed in data for x in seed]
    done = [int((x.swap['xm_empty'] >= 0).sum()) for seed in data for x in seed]
    res['diagnostics'] = dict(xm_pair_transforms=sum(done), xm_pair_transforms_with_an_empty_droplet=sum(empty))
    return res


# ---------------------------------------------------------------- report
def ci_txt(d, k=3):
    return '--' if d is None else f"{fmt(d['value'], k)} [{fmt(d['ci95'][0], k)}, {fmt(d['ci95'][1], k)}]"


def report(res):
    md = ['# 测试时干预与换人实验（协议第 14 次修订第 1 节）', '']
    if res['provisional']:
        md += ['**本结果为临时结果或自检结果，不能写入论文。原因：' + '；'.join(res['provisional']) + '**', '']
    md += ['参考量是 EDS 派生参考和训练掩膜参考，不是真值。参考值含 EDS 计数噪声，而浓度头训练时只见过预测值，所以“换成参考值使预测变差”不能单独解释为泄漏。'
           f'区间为 95% 百分位区间，节点级指标用按配方自助法，供体与受体配对的量用双向配方自助法，各 {res["n_boot"]} 次；没有做多重比较校正。'
           '按配方划分取逐折指标平均，按天划分合并计算，先对每个种子计算再平均。', '',
           '节点级干预只做按配方划分主模型的 5 个种子和无旁路两版的 3 个种子，换元素图（X-M）只做两种划分主模型的种子 0 至 2（不对齐版本只做按配方划分的种子 0）。'
           '限制种子数的原因是精度主要受 125 个配方限制；各表写明所用种子数。', '']
    md += ['## 主要泄漏指标 G 与两条通路的份额（R10，CaCl2 与 MgSO4）', '']
    rows = []
    for key, sw in res['swap'].items():
        lk = sw.get('leakage')
        if lk:
            rows.append([GROUP_LABEL[key], lk['n_seeds'], ci_txt(lk['G_CaMg']), ci_txt(lk['bypass_share']['CaMg']), ci_txt(lk['concept_share']['CaMg']),
                         ci_txt(lk['remainder_1_minus_both']['CaMg'])] + [ci_txt(lk['bypass_share'].get(s)) for s in SALTS])
        else:
            rows.append([GROUP_LABEL[key], len(sw['runs']), '--', '0（结构上为零）', '--', '--', '--', '--', '--'])
    md += [md_table(['模型', '种子数', 'G', '旁路份额', '概念通路份额', '余量 1 减两者'] + [f'旁路份额 {s}' for s in SALTS], rows)]
    md += [f"- {GROUP_LABEL[k]}：{sw['leakage']['G_verdict']}{'（主要结论）' if k == 'main_recipe' else '（次要，仅供参考）'}。" for k, sw in res['swap'].items() if 'leakage' in sw]
    md += ['', '浓度头含归一化和非线性，两条通路的份额之和不必为 1。按天划分只对 CaCl2 与 MgSO4 下结论。', '']
    for key, nd in res['node'].items():
        md += [f'## 节点级干预：{GROUP_LABEL[key]}（{len(nd["runs"])} 个种子，{nd["n_droplets"]} 滴）', '']
        if key.startswith('noglobal'):
            md += [KEPT_CHANNELS, '']
        head = ['条件'] + [f'R2 {s}' for s in SALTS] + ['R2 三盐', 'R2 CaMg'] + [f'MAE {s}' for s in SALTS] + ['MAE 三盐', 'MAE CaMg'] + [f'{ABS} {s}（mM）' for s in SALTS] + [f'{ABS} 三盐', f'{ABS} CaMg']
        rows = []
        for c, e in nd['conditions'].items():
            rows.append([c] + [fmt(e['metrics'][k]) for k in DELTA_KEYS + MAE_KEYS[1:4] + ['MAE_mean3', 'MAE_CaMg']] + [fmt(e['abs_change_mM'][s]) for s in CHANGE_KEYS])
        md += [md_table(head, rows), '### 相对原预测的 ΔR2 [95% CI]', '',
               md_table(['条件'] + [f'ΔR2 {s}' for s in SALTS] + ['ΔR2 三盐', 'ΔR2 CaMg'],
                        [[c] + [fmt_ci(e['minus_orig'][k]) for k in DELTA_KEYS] for c, e in nd['conditions'].items() if e['minus_orig']])]
        for title, k in (('参考减同形式对照（单节点的主要对比）', 'contrast_reference_minus_control'), ('破坏性对照减原预测', 'destructive_minus_orig'),
                         ('硬化代价：同形式对照减原预测', 'hardening_minus_orig')):
            if nd[k]:
                md += [f'### {title}', '', md_table(['节点', '对比', 'ΔR2 三盐 [95% CI]', '判读（三盐平均）'] + [f'ΔR2 {s} [95% CI]' for s in SALTS] + ['ΔR2 CaMg [95% CI]', '判读（CaMg）', '判读（NaHCO3）'],
                       [[r['node'], f"{r['a']} − {r['b']}", fmt_ci(r['difference']['R2_mean3']), r['verdict']['R2_mean3']] + [fmt_ci(r['difference'][f'R2_{s}']) for s in SALTS] +
                        [fmt_ci(r['difference']['R2_CaMg']), r['verdict']['R2_CaMg'], r['verdict']['R2_NaHCO3']] for r in nd[k]])]
        if 'phase_direction' in nd:
            p = nd['phase_direction']
            md += ['### 物相互换的方向检查', '', md_table(['面积较大的预测物相', '盐', '预期', '平均变化 mM [95% CI]', '各种子的液滴数', '判读'],
                   [['石膏' if r['larger_phase'] == 'gypsum' else '石盐', r['salt'], r['expected'], ci_txt(dict(value=r['mean_change_mM'], ci95=r['ci95']), 4),
                     ', '.join(map(str, r['n_droplets_per_seed'])), r['verdict']] for r in p['rows']]), p['verdict'] + '。', '']
        d = nd['diagnostics']
        md += ['### 记录项', '', f"液滴数 {d['droplets']}，其中没有参考晶体实例的 {d['droplets_without_reference_instance']} 滴（涉及种子、区域和物相参考的条件对它们保留原输出）；每滴平均参考实例数 {fmt(d['reference_instances_mean'], 1)}。", '',
               md_table(['条件', '平均种子数', '匹配种子比例', '有物相标签的种子比例', '失去全部像素而改用自身核的匹配种子数', '对照种子缺口（缺少数/应有数）'],
                        [[c, fmt(v.get('seeds_mean'), 1), fmt(v.get('matched_fraction_mean')), fmt(v.get('labelled_fraction_mean')), v.get('matched_seeds_left_without_pixels_total', '--'),
                          '--' if 'control_seed_shortfall' not in v else f"{v['control_seed_shortfall']['seeds_missing_total']}/{v['control_seed_shortfall']['seeds_wanted_total']}"] for c, v in d['conditions'].items()])]
        if 'random_seed_shortfall' in d:
            r = d['random_seed_shortfall']; md += [f"随机种子对照放不下的种子数 {r['seeds_missing_total']}/{r['seeds_wanted_total']}（{r['droplets_short']} 个液滴次）。", '']
    md += ['## 换人实验的读法', '', 'τ 是换人后受体预测的变化随供体与受体真实浓度差的传递系数，ρ 是它与同一批配对、同一批种子上全换系数之比（只在全换系数区间不含 0 时给出）。同配方重复供体（SR）只报告 |Δŷ| 和 ΔMAE。'
           'SR 中的配对成对出现（两滴互为供体），而全换后的预测就是供体自己的预测，所以 X_full 在 SR 上的 ΔMAE 按构造为 0。X_M 是对齐版换元素图，X_M_unaligned 是不对齐的敏感性版本。', '']
    for key, sw in res['swap'].items():
        md += [f'## 换人实验：{GROUP_LABEL[key]}', '']
        if key == 'main_session':
            md += ['按天留出划分只对 CaCl2 与 MgSO4 下结论；NaHCO3 的数值只列出，不据此下结论（多数折内只有一个 NaHCO3 水平）。', '']
        rows = []
        for r in sw['rows']:
            if r['donor_table'] != 'all':
                continue
            e = r['salts']
            rows.append([r['condition'], r['set'], len(r['runs']), r['n_pairs']] + [ci_txt(e[s].get('tau')) for s in SALTS] + [ci_txt(e[s].get('rho')) for s in SALTS] +
                        [ci_txt(e[s]['dMAE']) for s in SALTS] + [ci_txt(e[s]['abs_change']) for s in SALTS])
        md += [md_table(['条件', '供体集', '种子数', '配对数'] + [f'τ {s}' for s in SALTS] + [f'ρ {s}' for s in SALTS] + [f'ΔMAE {s}' for s in SALTS] + [f'{ABS} {s}' for s in SALTS], rows)]
        split_rows = [r for r in sw['rows'] if r['donor_table'] != 'all']
        if split_rows:
            md += ['### NaHCO3 按同表与异表供体', '', '同一配方表的供体与受体 NaHCO3 浓度相同，Δy 恒为 0，不报告传递系数。异表供体同时改变拍摄批次外观，不能把两者的影响分开。', '',
                   md_table(['条件', '供体集', '供体表', '配对数', 'τ', 'ρ', 'ΔMAE', ABS],
                            [[r['condition'], r['set'], {'same': '同表', 'other': '异表'}[r['donor_table']], r['n_pairs'], ci_txt(r['salts']['NaHCO3'].get('tau')), ci_txt(r['salts']['NaHCO3'].get('rho')),
                              ci_txt(r['salts']['NaHCO3']['dMAE']), ci_txt(r['salts']['NaHCO3']['abs_change'])] for r in split_rows])]
        dg = sw['diagnostics']
        md += [f"X-M 对齐版共 {dg['xm_pair_transforms']} 个配对变换，其中 {dg['xm_pair_transforms_with_an_empty_droplet']} 个因一方预测液滴为空而未对齐。", '']
    if res.get('nahco3_xm'):
        md += ['## NaHCO3 的换图结论（异表供体上 X-M 的 τ）', '', '原稿换图实验的归因撤回，由 X-M 替代。', '',
               md_table(['模型', '条件', '供体集', '配对数', 'τ NaHCO3 [95% CI]', 'ρ NaHCO3 [95% CI]', '区间是否含 0'],
                        [[GROUP_LABEL[r['group']], r['condition'], r['set'], r['n_pairs'], ci_txt(r['tau']), ci_txt(r['rho']), '--' if r['tau'] is None else ('含 0' if r['tau']['ci95'][0] <= 0 <= r['tau']['ci95'][1] else '不含 0')] for r in res['nahco3_xm']])]
    sp = res.get('original_swap_pairs')
    if sp:
        t = sp['total']
        md += ['## 原稿换图实验的配对（按旧代码复算）', '', f"共 {t['n']} 对，其中供体与受体同配方 {t['same_recipe']} 对，NaHCO3 浓度相同 {t['same_NaHCO3']} 对。", '']
    if res['missing']:
        md += ['## 缺少的结果', ''] + [f'- {m}' for m in res['missing']]
    return '\n'.join(md) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', required=True, choices=['test', 'val'])
    ap.add_argument('--iv', default=str(OUT_EXTRA)); ap.add_argument('--donors', default=None, help='directory of the donor tables (default: --iv)')
    ap.add_argument('--out', default=str(OUT_EVAL)); ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--n_boot', type=int, default=N_BOOT); ap.add_argument('--meta')
    ap.add_argument('--allow_incomplete', action='store_true', help='self-test: use the runs and folds that exist')
    args = ap.parse_args(argv)
    out = Path(args.out); check_out_dir(out, args.part)
    donors = Path(args.donors or args.iv)
    meta = Meta(args.meta)
    splits = {t: Split(t, SPLIT_FILE[t], meta) for t in SPLIT_FILE}
    missing, provisional = [], []
    if args.part != 'test': provisional.append('验证集自检')
    if args.folds != [0, 1, 2, 3, 4]: provisional.append(f'只用了第 {args.folds} 折')
    if args.n_boot != N_BOOT: provisional.append(f'自助次数 {args.n_boot}，规定为 {N_BOOT}')
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), part=args.part, inputs=str(args.iv), n_boot=args.n_boot,
               script_sha256=sha256_file(__file__), node={}, swap={})
    signatures = {}
    for tag, group in GROUPS:
        runs, data = load_group_runs(args.iv, group, args.folds, args.part, meta, splits[tag], args.allow_incomplete, missing)
        if not runs:
            if not args.allow_incomplete: raise SystemExit(f'ABORT: no results for group {group}')
            continue
        for r, seed in zip(runs, data):
            for f, x in zip(args.folds, seed):
                signatures[f'{r}/fold{f}'] = {k: x.done['signature'][k] for k in ('donors_sha256', 'code', 'checkpoint_sha256')}
        if len(data[0][0].node['conditions']) > 1:
            res['node'][group] = node_analysis(group, tag, runs, data, args.n_boot)
        res['swap'][group] = swap_analysis(group, tag, runs, data, meta, args.n_boot)
        print(f'{group}: {len(runs)} runs, {len(args.folds)} folds analysed', flush=True)
    for tag in SPLIT_FILE:
        used = {v['donors_sha256'] for k, v in signatures.items() if k.startswith('main_session') == (tag == 'session')}
        f = donors / f'donors_{tag}.csv'
        assert len(used) <= 1 and (not used or not f.is_file() or used == {sha256_file(f)}), f'{tag}: the runs were made with different donor tables'
    codes = {json.dumps(v['code'], sort_keys=True) for v in signatures.values()}
    if len(codes) > 1: provisional.append('各折推理使用的脚本版本不一致')
    res['inference_signatures'] = signatures
    res['nahco3_xm'] = [dict(group=g, condition=r['condition'], set=r['set'], n_pairs=r['n_pairs'], tau=r['salts']['NaHCO3'].get('tau'), rho=r['salts']['NaHCO3'].get('rho'))
                        for g, sw in res['swap'].items() if g == 'main_recipe' for r in sw['rows']
                        if r['condition'] in ('X_M', 'X_M_unaligned') and r['donor_table'] == 'other']
    sp = donors / 'original_swap_pairs.json'
    if sp.is_file():
        d = json.loads(sp.read_text()); res['original_swap_pairs'] = {k: d[k] for k in ('part', 'total', 'per_fold', 'rule')}
    if missing: provisional.append('缺少部分运行或折')
    res['missing'], res['provisional'] = missing, provisional
    save_json(out / 'interventions.json', res)
    save_text(out / 'interventions.md', report(res))
    rows = []
    for g, nd in res['node'].items():
        for c, e in nd['conditions'].items():
            for k in R2_KEYS + MAE_KEYS:
                d = (e['minus_orig'] or {}).get(k)
                rows.append([nd['mode'], g, len(nd['runs']), c, k, e['metrics'][k]] + ([d['delta'], d['ci95'][0], d['ci95'][1]] if d else ['', '', '']))
            for k in CHANGE_KEYS:
                rows.append([nd['mode'], g, len(nd['runs']), c, f'abs_change_{k}', e['abs_change_mM'][k], '', '', ''])
        for kind in ('contrast_reference_minus_control', 'destructive_minus_orig', 'hardening_minus_orig'):
            for r in nd[kind]:
                for k in R2_KEYS + MAE_KEYS:
                    d = r['difference'][k]
                    rows.append([nd['mode'], g, len(nd['runs']), f"{kind}: {r['a']} - {r['b']}", k, '', d['delta'], d['ci95'][0], d['ci95'][1]])
    save_csv(out / 'node.csv', ['aggregation', 'group', 'n_seeds', 'condition', 'metric', 'value', 'difference', 'ci_low', 'ci_high'], rows)
    rows = []
    for g, sw in res['swap'].items():
        for r in sw['rows']:
            for s in SALTS:
                e = r['salts'][s]
                cells = []
                for q in ('tau', 'rho', 'dMAE', 'abs_change'):
                    d = e.get(q); cells += [d['value'], d['ci95'][0], d['ci95'][1]] if d else ['', '', '']
                rows.append([sw['mode'], g, r['condition'], r['set'], r['donor_table'], len(r['runs']), r['n_pairs'], s] + cells)
    save_csv(out / 'swap.csv', ['aggregation', 'group', 'condition', 'set', 'donor_table', 'n_seeds', 'n_pairs', 'salt'] +
              [f'{q}{x}' for q in ('tau', 'rho', 'dMAE', 'abs_change') for x in ('', '_low', '_high')], rows)
    print(f'wrote {out}/interventions.json, .md, node.csv, swap.csv' + (f'  (provisional: {len(provisional)} reasons)' if provisional else ''))
    return res


if __name__ == '__main__':
    main()
