#!/usr/bin/env python
"""D11 crystal localisation against the reviewed reference (protocol revisions 5, 6, 11, 12, 13).

usage (cwd = revision/work):
  OMP_NUM_THREADS=16 python scripts/rev/eval_crystal.py ../crystal_manual/review/<second-review export>.json
options: --round1 MAIN.json EXTRA.json   exports of the first review, only for its review counts (default: the two files of
                                         2026-11-28 in ../crystal_manual/review; give --round1 without files to leave out)
         --allow_unseen                  compute although a window was never opened in the second review (reported)
         --allow_few_large               compute although the main windows hold fewer than 60 certain large particles (reported)
         --overwrite                     replace an existing results/rev_eval/crystal.json made from other inputs or code

Input: the export of the second review page: tool 'crystal-manual', mode 'ai-review', round 11, all 20 windows in one file
(main A01-A16, supplementary B04, B06, B07, B08), each with the flag 'seen' (the window was opened in the second review).
Nothing is computed while a window is unseen, unless --allow_unseen is given.
Nothing is computed either while the 16 main windows hold fewer than 60 certain large particles, unless --allow_few_large is
given: revision 6, point 4 then asks for the reserve windows B01, B02, B03, B05 first, i.e. before any result is seen (this
program reads the 20 windows only, so taking them in needs a protocol amendment and a change here).
Reference: AI pre-annotation reviewed by the author in two rounds (native 800x600 windows). Every outline anywhere in the
window with equivalent diameter >= 20 native px counts (revision 13); tier L (>= 40 px), tier M (20-40 px); smaller
outlines are ignored.
Predictions: (a) grown crystal regions of main_recipe_s0..s4 in the fold whose recipe test set holds the droplet;
(b) EDS hot spots (salt > 0.5 inside drop_hull, components >= 3 px at 448) at z = 3, 4, 5.
detected   : >= 25 % of a reference particle covered by the union of predicted regions
precision  : predicted regions with equivalent diameter >= 20 native px and centroid inside the window (revision 13; before:
             inside the central box); correct if >= 25 % of the region (its whole area, as before) lies inside any reference
             outline; a region that is correct only thanks to uncertain outlines is left out of the primary precision.
             Only the window is annotated, so for a region cut by the window border the part outside cannot overlap a
             reference; such regions are counted, with the number whose verdict (correct / wrong / left out) would differ
             if only their part inside the window were taken as the region (no metric depends on this count).
matching   : greedy one-to-one by IoU (region cropped to the window), matched if IoU >= 0.3; reported as the share of
             reference outlines that are matched and as the mean IoU of the matched pairs (protocol revision 5, point 4)
phase      : mean registered EDS inside the outline (and inside drop_hull when they intersect) over the droplet mean,
             log enrichment, nearest centroid of the fold (cache/phases/recipe_fold{k}.json)
Model numbers are the mean over the five seeds; 95 % intervals bootstrap the windows (1000 resamples, seed 20261128).
Writes results/rev_eval/crystal.json and crystal.md (atomically).
scripts/rev_extra/eval_crystal_sens.py (protocol 4.2) imports the definitions of this file.
The previous version (revision 12) is kept in revision/cache/_rev13_backup/eval_crystal.py.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import cv2                                          # noqa: E402
import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402
from scipy import ndimage as ndi                    # noqa: E402

HERE = Path(__file__).resolve()
WORK = HERE.parents[2]
REV = WORK.parent
PROJ = REV.parent
sys.path.insert(0, str(WORK / 'src'))
sys.path.insert(0, str(WORK / 'scripts'))
from data.dataset import CoffeeRingDataset          # noqa: E402
from data.splits import load_split                  # noqa: E402
from e2e.model import E2EModel                      # noqa: E402
import crystal_unit_test as CU                      # noqa: E402

H, W, WH, WW = 1920, 2560, 600, 800                 # native SEM image, annotation window
SMALL, LARGE = 20.0, 40.0                           # equivalent diameters, native px
ROUND = 11                                          # export of the second review page
SEEDS = 5
PHASES = ['gypsum', 'halite', 'other']
MAIN = [f'A{i:02d}' for i in range(1, 17)]
EXTRA = ['B04', 'B06', 'B07', 'B08']
MIN_LARGE = 60                                      # certain large particles wanted in the main windows (revisions 5, 6)
N_BOOT, BOOT_SEED = 1000, 20261128
EDS_SOURCES = ['eds_z3', 'eds_z4', 'eds_z5']
MODEL_SOURCES = [f'model_s{s}' for s in range(SEEDS)]
SOURCE_GROUPS = dict(model=MODEL_SOURCES, eds_z3=['eds_z3'], eds_z4=['eds_z4'], eds_z5=['eds_z5'])
SUBSETS = (('main windows, certain particles', MAIN, False), ('main windows, including uncertain', MAIN, True),
           ('supplementary windows, certain particles', EXTRA, False))
SPLIT = 'data/splits/cv5_seed2026.json'
RESULTS = WORK / 'results/cv5'
OUT_DIR = WORK / 'results/rev_eval'
WINDOWS_JSON = REV / 'crystal_manual/windows/windows.json'
ROUND1 = [REV / 'crystal_manual/review/review_main_2026-11-28.json', REV / 'crystal_manual/review/review_extra_2026-11-28.json']


def fail(msg):
    sys.exit(f'ABORT: {msg}')


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_atomic(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------- reference outlines
def poly_area(p):
    p = np.asarray(p, float)
    return abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))) / 2


def tier(p):
    """L (>= 40 px), M (20-40 px) anywhere in the window, X (< 20 px, not evaluated)."""
    d = 2 * math.sqrt(poly_area(p) / math.pi)
    if d >= LARGE:
        return 'L'
    return 'M' if d >= SMALL else 'X'


def fill(p):
    m = np.zeros((WH, WW), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(p, float) * 8).astype(np.int32)], 1, cv2.LINE_8, 3)
    return m > 0


def load_export(path, allow_unseen=False):
    """the export of the second review, checked; -> (export dict, list of windows that were never opened)."""
    j = json.loads(Path(path).read_text())
    head = {k: j.get(k) for k in ('tool', 'mode', 'round', 'small_px', 'large_px')}
    want = dict(tool='crystal-manual', mode='ai-review', round=ROUND, small_px=SMALL, large_px=LARGE)
    if head != want:
        fail(f'{path}: not the export of the second review page (found {head}, expected {want})')
    windows = j['windows']
    if set(windows) != set(MAIN + EXTRA):
        fail(f'{path}: windows missing {sorted(set(MAIN + EXTRA) - set(windows))}, unexpected {sorted(set(windows) - set(MAIN + EXTRA))}')
    for wid in MAIN + EXTRA:
        e = windows[wid]
        missing = [k for k in ('seen', 'items', 'ai_total', 'removed', 'retagged', 'added') if k not in e]
        if missing or not isinstance(e.get('seen'), bool):
            fail(f'{path}: window {wid} lacks {missing or "a boolean flag seen"}')
        for it in e['items']:
            p = np.asarray(it['poly'], float)
            if p.ndim != 2 or p.shape[0] < 3 or p.shape[1] != 2 or not np.isfinite(p).all() or p.min() < -0.5 \
                    or p[:, 0].max() > WW + 0.5 or p[:, 1].max() > WH + 0.5 or not isinstance(it.get('uncertain'), bool):
                fail(f'{path}: window {wid} has a malformed outline')
        kept = sum(1 for it in e['items'] if it.get('aid'))
        if kept + len(e['removed']) != e['ai_total'] or len(e['items']) - kept != e['added']:
            fail(f'{path}: window {wid}: the review counts do not agree with the outlines (kept {kept}, removed {len(e["removed"])}, '
                 f'preloaded {e["ai_total"]}, added {e["added"]}, outlines {len(e["items"])})')
    unseen = [w for w in MAIN + EXTRA if not windows[w]['seen']]
    if unseen and not allow_unseen:
        fail(f'{path}: not opened in the second review: {", ".join(unseen)}. Nothing was computed: let the author open these windows '
             'and export again (before any crystal result is shown), or pass --allow_unseen to compute and report them as unseen.')
    return j, unseen


def certain_large_main(windows):
    """certain large outlines in the main windows of an export (outlines only, nothing predicted is needed)."""
    return sum(1 for w in MAIN for it in windows[w]['items'] if not it['uncertain'] and tier(it['poly']) == 'L')


def review_counts(windows):
    """counts of one review round over a dict of exported windows."""
    c = dict(windows=len(windows), ai_total=0, removed=0, added=0, added_in_scope=0, retagged=0, kept_second_pass_additions=0,
             outlines=0, outlines_in_scope=0)
    for e in windows.values():
        c['ai_total'] += e.get('ai_total', 0); c['removed'] += len(e.get('removed', [])); c['added'] += e.get('added', 0)
        c['retagged'] += len(e.get('retagged', []))
        c['added_in_scope'] += sum(1 for it in e['items'] if not it.get('aid') and tier(it['poly']) != 'X')
        c['kept_second_pass_additions'] += sum(1 for it in e['items'] if it.get('fresh'))
        c['outlines'] += len(e['items']); c['outlines_in_scope'] += sum(1 for it in e['items'] if tier(it['poly']) != 'X')
    return c


# ---------------------------------------------------------------- windows, droplets, folds
def window_meta():
    meta = json.loads(Path(WINDOWS_JSON).read_text())
    return {w['id']: w for w in meta['main'] + meta['reserve']}


def window_folds():
    """(table, sample) -> fold of the recipe split whose test set holds the recipe."""
    folds = {}
    for k in range(5):
        for key in load_split(str(WORK / SPLIT), k)[2]:
            folds[tuple(int(v) for v in key[:2])] = k
    return folds


def droplet_name(w):
    return f"Table_{w['table']}__Sample_{w['sample']}__{w['rep']}_rep"


def window_targets(w):
    """training targets of the droplet (corrected droplet mask, z = 4)."""
    return dict(np.load(REV / f'droplet_mask/e2e_targets_v2/{droplet_name(w)}.npz'))


def phase_of(mask_native, eds, drop_eds, drop_mean, cent):
    m = cv2.resize(mask_native.astype(np.float32), (CU.W, CU.H), interpolation=cv2.INTER_AREA) >= 0.5
    if (m & drop_eds).any():
        m = m & drop_eds
    if not m.any():
        return None
    comp = np.array([e[m].mean() for e in eds])
    x = np.log((comp + 1e-3) / (drop_mean + 1e-3))
    return PHASES[int(((x[None] - cent) ** 2).sum(1).argmin())]


def references(w, fold, items):
    """in-scope outlines of one window -> list of dict(mask, all_mask, tier, uncertain, phase)."""
    name = droplet_name(w)
    x0, y0 = w['x0'], w['y0']
    eds = CU.eds_grid(name.replace('__', '/'), True)
    v2 = window_targets(w)
    feats = np.load(WORK / f'cache/phase_feats_v2/{name}.npz')
    drop_eds = cv2.resize((v2['drop_hull'] > 0).astype(np.uint8), (CU.W, CU.H), interpolation=cv2.INTER_NEAREST) > 0
    cent = np.log(np.array(json.loads((WORK / f'cache/phases/recipe_fold{fold}.json').read_text())['centroids_enrichment']))
    refs = []
    for it in items:
        t = tier(it['poly'])
        if t == 'X':
            continue
        m = fill(it['poly'])
        full = np.zeros((H, W), bool); full[y0:y0 + WH, x0:x0 + WW] = m
        refs.append(dict(mask=m, all_mask=m, tier=t, uncertain=bool(it.get('uncertain')),
                         phase=phase_of(full, eds, drop_eds, feats['drop_mean'], cent)))
    return refs


def window_sem(w):
    """model input of the droplet (normalised SEM, 896 x 896)."""
    ds = CoffeeRingDataset(str(WORK / 'data'), [(w['table'], w['sample'], w['rep'])], (896, 896), augment=False,
                           eds_align=str(WORK / 'data/derived/eds_registration.json'))
    return ds[0]['sem']


# ---------------------------------------------------------------- predictions
def load_model(run):
    """model of one run and fold directory (best.pt), seeds as in its checkpoint."""
    ck = torch.load(Path(run) / 'best.pt', map_location='cpu', weights_only=False)
    a = dict(ck['args'], seeds='given')
    ph = json.loads((WORK / a['proto'].format(fold=a['fold'])).read_text())
    model = E2EModel.from_args(a, np.log(np.array(ph['centroids_enrichment'], np.float32)), pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.eval(); model.seeds = ck['args']['seeds']
    return model


def grown_labels(model, sem):
    """the grown regions of one droplet as a label map on the model grid, as in evaluate() of train.py."""
    with torch.no_grad():
        out = model(sem[None], torch.zeros((1, 896, 896), dtype=torch.long))
    c = out['crystals'][0]
    h, w = out['maps'].shape[-2:]
    gl = torch.zeros(h * w)
    if c is not None:
        best = torch.zeros_like(gl).scatter_reduce(0, c['flat'].reshape(-1), c['A'].reshape(-1), 'amax')
        win = (c['A'] >= best[c['flat']]) & (c['A'] > c['film_p'].view(-1)[c['flat']])
        kk = torch.arange(1, c['A'].shape[0] + 1)[:, None].expand_as(c['A'])
        gl[c['flat'][win]] = kk[win].float()
    return gl.view(h, w).numpy().astype(np.int32)


def model_labels(run, sem):
    return grown_labels(load_model(run), sem)


def eds_labels(w, z):
    """EDS hot spots at threshold z: components of salt > 0.5 inside drop_hull with at least 3 px, on the 448 grid."""
    t = window_targets(w) if z == 4 else dict(np.load(WORK / f'cache/targets_z{z}/{droplet_name(w)}.npz'))
    lab, _ = ndi.label((t['salt'] > 127) & (t['drop_hull'] > 0))
    size = np.bincount(lab.ravel()); lab[np.isin(lab, np.where(size < 3)[0])] = 0
    return lab


def native_view(lab, x0, y0):
    """label map on a square model grid -> the native-resolution window (nearest neighbour)."""
    s = lab.shape[0]
    xs = np.clip(((x0 + np.arange(WW) + 0.5) * s / W).astype(int), 0, s - 1)
    ys = np.clip(((y0 + np.arange(WH) + 0.5) * s / H).astype(int), 0, s - 1)
    return lab[np.ix_(ys, xs)]


def regions_of(lab, x0, y0):
    """-> window label map and per region: id, native area, centroid in window coordinates, cut (extends beyond the window)."""
    s = lab.shape[0]
    ids = np.unique(lab); ids = ids[ids > 0]
    if not len(ids):
        return native_view(lab, x0, y0), []
    area = np.asarray(ndi.sum(np.ones_like(lab), lab, ids), float) * (W / s) * (H / s)
    com = np.asarray(ndi.center_of_mass(np.ones_like(lab), lab, ids), float)
    boxes = ndi.find_objects(lab)
    info = []
    for i, a, c in zip(ids, area, com):
        by, bx = boxes[int(i) - 1]
        cut = bx.start * W / s < x0 or bx.stop * W / s > x0 + WW or by.start * H / s < y0 or by.stop * H / s > y0 + WH
        info.append(dict(id=int(i), area=float(a), cx=float((c[1] + 0.5) * W / s - x0), cy=float((c[0] + 0.5) * H / s - y0),
                         cut=bool(cut)))
    return native_view(lab, x0, y0), info


# ---------------------------------------------------------------- scores of one window
def in_precision(p):
    """predicted region that enters precision: >= 20 native px equivalent diameter, centroid inside the window."""
    return 2 * math.sqrt(p['area'] / math.pi) >= SMALL and 0 <= p['cx'] <= WW and 0 <= p['cy'] <= WH


def score(view, info, refs):
    """refs: list of dict(mask, tier, uncertain, phase). -> per-reference detection / IoU and precision counts."""
    covered = view > 0
    certain = np.zeros((WH, WW), bool); anyref = np.zeros((WH, WW), bool)
    for r in refs:
        anyref |= r['all_mask']
        if not r['uncertain']:
            certain |= r['all_mask']
    det = [bool(float((covered & r['mask']).sum() / max(r['mask'].sum(), 1)) >= 0.25) for r in refs]
    pairs = []
    for j, r in enumerate(refs):
        for i in np.unique(view[r['mask']]):
            if i == 0:
                continue
            m = view == i
            v = float((m & r['mask']).sum() / max((m | r['mask']).sum(), 1))
            pairs.append((v, j, int(i)))
    used_r, used_p, iou = set(), set(), [None] * len(refs)
    for v, j, i in sorted(pairs, reverse=True):
        if v >= 0.3 and j not in used_r and i not in used_p:
            used_r.add(j); used_p.add(i); iou[j] = v
    prec = dict(n=0, ok=0, n_u=0, ok_u=0, cut=0, cut_flip=0)
    for p in info:
        if not in_precision(p):
            continue
        m = view == p['id']
        inside_c = (m & certain).sum() / p['area']; inside_a = (m & anyref).sum() / p['area']
        prec['n_u'] += 1; prec['ok_u'] += int(inside_a >= 0.25)
        if inside_c >= 0.25:
            prec['n'] += 1; prec['ok'] += 1
        elif inside_a < 0.25:
            prec['n'] += 1
        if p['cut']:                                        # bookkeeping only, no metric depends on it
            prec['cut'] += 1
            part = max(m.sum(), 1)                          # the part of the region inside the window
            prec['cut_flip'] += int((inside_c >= 0.25, inside_a >= 0.25)
                                    != ((m & certain).sum() / part >= 0.25, (m & anyref).sum() / part >= 0.25))
    return det, iou, prec


def score_window(lab, w, refs):
    view, info = regions_of(lab, w['x0'], w['y0'])
    det, iou, prec = score(view, info, refs)
    return dict(det=det, iou=iou, prec=prec)


def window_row(w, fold, refs, entry=None):
    e = entry or {}
    return dict(fold=fold, sid=f"T{w['table']}_S{w['sample']}_{w['rep']}_rep", kind=w['kind'], seen=e.get('seen'),
                done=e.get('done'), refs=[dict(tier=r['tier'], uncertain=r['uncertain'], phase=r['phase']) for r in refs], pred={})


# ---------------------------------------------------------------- pooling over windows and bootstrap
def detect(sel):
    def f(r, s, unc):
        k = [j for j, x in enumerate(r['refs']) if sel(x) and (unc or not x['uncertain'])]
        return sum(r['pred'][s]['det'][j] for j in k), len(k)
    return f


def match(sel):
    def f(r, s, unc):
        k = [j for j, x in enumerate(r['refs']) if sel(x) and (unc or not x['uncertain'])]
        return sum(r['pred'][s]['iou'][j] is not None for j in k), len(k)
    return f


def matched_iou(sel):
    """mean IoU over the matched reference outlines of the selection."""
    def f(r, s, unc):
        v = [r['pred'][s]['iou'][j] for j, x in enumerate(r['refs']) if sel(x) and (unc or not x['uncertain'])]
        v = [a for a in v if a is not None]
        return sum(v), len(v)
    return f


def precision(r, s, unc):
    p = r['pred'][s]['prec']
    return (p['ok_u'], p['n_u']) if unc else (p['ok'], p['n'])


METRICS = ([('detection, all', detect(lambda x: True)), ('detection, large', detect(lambda x: x['tier'] == 'L')),
            ('detection, medium', detect(lambda x: x['tier'] == 'M'))]
           + [(f'detection, {p}', detect(lambda x, p=p: x['phase'] == p)) for p in PHASES]
           + [(f'detection, large {p}', detect(lambda x, p=p: x['phase'] == p and x['tier'] == 'L')) for p in PHASES]
           + [('precision', precision), ('matched at IoU 0.3, all', match(lambda x: True)),
              ('matched at IoU 0.3, large', match(lambda x: x['tier'] == 'L')),
              ('mean IoU of matched pairs, all', matched_iou(lambda x: True)),
              ('mean IoU of matched pairs, large', matched_iou(lambda x: x['tier'] == 'L'))])
STRATA = [('large', lambda x: x['tier'] == 'L'), ('medium', lambda x: x['tier'] == 'M')] + [(p, lambda x, p=p: x['phase'] == p) for p in PHASES]


def reference_counts(per, ids, unc):
    use = [x for i in ids for x in per[i]['refs'] if unc or not x['uncertain']]
    return dict(all=len(use), **{key: sum(1 for x in use if sel(x)) for key, sel in STRATA})


def counts_of(per, ids, srcs, unc, pick):
    """numerators and denominators per (window, source)"""
    nd = np.array([[pick(per[i], s, unc) for s in srcs] for i in ids], float)
    return nd[..., 0], nd[..., 1]


def ratio(n, d):
    """pooled over windows (axis -2), averaged over sources (model seeds)"""
    num, den = n.sum(-2), d.sum(-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan).mean(-1)


def subset_draws():
    """(name, window ids, include uncertain, resampled window indices); one random stream, the same draws for every metric."""
    rng = np.random.default_rng(BOOT_SEED)
    return [(name, ids, unc, rng.integers(0, len(ids), (N_BOOT, len(ids)))) for name, ids, unc in SUBSETS]


def point_and_boot(per, ids, srcs, unc, pick, idx):
    n, d = counts_of(per, ids, srcs, unc, pick)
    return float(ratio(n, d)), ratio(n[idx], d[idx])


def interval(boot):
    boot = boot[np.isfinite(boot)]
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if len(boot) else [float('nan')] * 2


def summarize(per, groups):
    """tables[subset] = {counts, metrics: {metric: {group: {value, ci, resamples_without_value}}}}"""
    tables = {}
    for sname, ids, unc, idx in subset_draws():
        tab = {}
        for mname, pick in METRICS:
            tab[mname] = {}
            for g, srcs in groups.items():
                v, boot = point_and_boot(per, ids, srcs, unc, pick, idx)
                tab[mname][g] = dict(value=v, ci=interval(boot), resamples_without_value=int((~np.isfinite(boot)).sum()))
        tables[sname] = dict(counts=reference_counts(per, ids, unc), metrics=tab)
    return tables


def fmt(e):
    return f"{e['value']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"


# ---------------------------------------------------------------- run
def evaluate_windows(export, log=print):
    """per-window rows with the scores of every source; models are loaded once per seed and fold."""
    meta, folds = window_meta(), window_folds()
    by_fold = {}
    for wid in MAIN + EXTRA:
        by_fold.setdefault(folds[(meta[wid]['table'], meta[wid]['sample'])], []).append(wid)
    per = {}
    for fold, wids in sorted(by_fold.items()):
        t0 = time.time()
        sems = {}
        for wid in wids:
            w, e = meta[wid], export[wid]
            refs = references(w, fold, e['items'])
            per[wid] = window_row(w, fold, refs, e)
            sems[wid] = w, refs, window_sem(w)
            for z in (3, 4, 5):
                per[wid]['pred'][f'eds_z{z}'] = score_window(eds_labels(w, z), w, refs)
        for s in range(SEEDS):
            model = load_model(Path(RESULTS) / f'main_recipe_s{s}/fold{fold}')
            for wid in wids:
                w, refs, sem = sems[wid]
                per[wid]['pred'][f'model_s{s}'] = score_window(grown_labels(model, sem), w, refs)
            del model
        log(f'fold {fold}: windows {", ".join(wids)} in {time.time() - t0:.0f}s')
    return {wid: per[wid] for wid in MAIN + EXTRA}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('export', help='export of the second review page (round 11, all 20 windows)')
    ap.add_argument('--round1', nargs='*', default=None, help='exports of the first review (counts only)')
    ap.add_argument('--allow_unseen', action='store_true')
    ap.add_argument('--allow_few_large', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)
    threads = min(int(os.environ.get('OMP_NUM_THREADS', '16')), 16)
    torch.set_num_threads(threads)
    j, unseen = load_export(args.export, args.allow_unseen)
    export = j['windows']
    large = certain_large_main(export)
    if large < MIN_LARGE and not args.allow_few_large:
        fail(f'{args.export}: {large} certain large particles in the 16 main windows, fewer than the {MIN_LARGE} of protocol revision 6, '
             'point 4. Nothing was computed: the reserve windows B01, B02, B03, B05 are due before any crystal result is seen (record '
             'it in the protocol), or pass --allow_few_large to compute without them and report it.')
    round1 = [Path(f) for f in args.round1] if args.round1 is not None else [f for f in ROUND1 if f.is_file()]
    first = {}
    for f in round1:
        r = json.loads(f.read_text())
        assert r['tool'] == 'crystal-manual' and r['mode'] == 'ai-review' and r['round'] < ROUND, f'{f}: not an export of the first review'
        assert not set(first) & set(r['windows']), f'{f}: a window occurs in two first-review exports'
        first.update(r['windows'])
    inputs = dict(export=str(Path(args.export).resolve()), export_sha256=sha256_file(args.export), exported=j.get('exported'),
                  round1={f.name: sha256_file(f) for f in round1}, code_sha256=sha256_file(HERE), threads=threads, torch=torch.__version__)
    o = Path(OUT_DIR)
    if (o / 'crystal.json').is_file() and not args.overwrite:
        old = json.loads((o / 'crystal.json').read_text()).get('inputs', {})
        if (o / 'crystal.md').is_file() and all(old.get(k) == inputs[k] for k in ('export_sha256', 'round1', 'code_sha256')):
            print(f'{o}/crystal.json was already made from this export with this code; nothing to do')
            return
        fail(f'{o}/crystal.json exists and was made from other inputs or code; move it away or pass --overwrite')

    per = evaluate_windows(export)
    review = review_counts(export)
    assert large == sum(1 for i in MAIN for x in per[i]['refs'] if x['tier'] == 'L' and not x['uncertain'])
    cut = {k: {c: sum(per[i]['pred'][s]['prec'][c] for i in MAIN + EXTRA for s in srcs) for c in ('n_u', 'cut', 'cut_flip')}
           for k, srcs in SOURCE_GROUPS.items()}
    out = dict(protocol_revision=13, inputs=inputs, review=review, review_round1=review_counts(first) if first else None,
               unseen_windows=unseen, windows_marked_done=[w for w in MAIN + EXTRA if export[w].get('done')],
               certain_large_main=large, precision_regions_cut_by_window=cut, windows=per, tables=summarize(per, SOURCE_GROUPS))

    def counts_line(title, c):
        return (f"{title}: {c['ai_total']} outlines preloaded, removed {c['removed']}, added {c['added']} ({c['added_in_scope']} of at least "
                f"20 px), re-tagged {c['retagged']}.")

    lines = ['# D11 crystal localisation (protocol revision 13)', '',
             'Reference: AI-assisted annotation reviewed by one author (not an independent manual annotation). Every outline of at least '
             '20 px equivalent diameter anywhere in the window counts; precision is computed over the whole window.', '']
    if out['review_round1']:
        lines += [counts_line(f"First review of the AI pre-annotation ({out['review_round1']['windows']} windows)", out['review_round1']), '']
    lines += [counts_line('Second review, after the second AI pass (20 windows)', review)
              + f" {review['kept_second_pass_additions']} outlines added by the second AI pass were kept.", '',
              f'Windows opened in the second review: {20 - len(unseen)} of 20.'
              + (f' NOT OPENED: {", ".join(unseen)} (their outlines were not reviewed in the second round).' if unseen else ''), '',
              f'Certain large particles (>= 40 px) in the 16 main windows: {large}'
              + (f' - FEWER than the {MIN_LARGE} required by the protocol; reserve windows B01, B02, B03, B05 are due.' if large < MIN_LARGE
                 else f' (protocol minimum {MIN_LARGE}).')]
    for sname, tab in out['tables'].items():
        lines += ['', f'## {sname}', '', 'Reference particles: ' + ', '.join(f'{k} {v}' for k, v in tab['counts'].items()), '',
                  '| metric | model (5 seeds) | EDS z=3 | EDS z=4 | EDS z=5 |', '|---|---|---|---|---|']
        for mname, _ in METRICS:
            lines.append(f'| {mname} | ' + ' | '.join(fmt(tab['metrics'][mname][g]) for g in SOURCE_GROUPS) + ' |')
    c = cut['model']
    lines += ['', 'Values are pooled over the windows (model: mean over the five seeds); brackets are 95 % intervals from a bootstrap of the '
              'windows (1000 resamples, seed 20261128). Windows are few and the intervals wide; no correction for multiple comparisons.',
              f"Precision includes regions cut by the window border (centroid inside the window): model, summed over seeds, {c['cut']} of "
              f"{c['n_u']} regions; for {c['cut_flip']} of them the verdict would differ if only the part inside the window were counted. "
              + ' '.join(f"EDS z={g[-1]}: {cut[g]['cut']} of {cut[g]['n_u']}, {cut[g]['cut_flip']} would differ." for g in ('eds_z3', 'eds_z4', 'eds_z5'))]
    write_atomic(o / 'crystal.md', '\n'.join(lines) + '\n')
    write_atomic(o / 'crystal.json', json.dumps(out))
    print(f'wrote {o}/crystal.json and crystal.md')


if __name__ == '__main__':
    main()
