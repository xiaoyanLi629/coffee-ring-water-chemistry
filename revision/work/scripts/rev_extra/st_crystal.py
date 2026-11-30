#!/usr/bin/env python
"""Self-test of the crystal block: infer_crystal.py, eval_crystal_strata.py, eval_crystal_sens.py (protocol 4.1, 4.2) and
scripts/rev/eval_crystal.py (revision 13).

Data used: synthetic inputs, validation droplets of the recipe split and, for the end-to-end run of the two reference
evaluations, training droplets (asserted for every window). No test droplet is scored. Everything is written below
revision/cache/_selftest_extra/crystal/. The stages print pass / fail and differences, not metric values.

usage (cwd = revision/work), in this order; the identity files of infer_crystal.py --part val (folds 0 and 1, see
FOLD0 / FOLD1 below) must exist in the infer directory:
  OMP_NUM_THREADS=16 python scripts/rev_extra/st_crystal.py unit
  python scripts/rev_extra/st_crystal.py refmetrics --procs 4 --threads 4    # train.evaluate() on validation folds, CPU
  OMP_NUM_THREADS=1 python scripts/rev_extra/st_crystal.py strata
  OMP_NUM_THREADS=16 python scripts/rev_extra/st_crystal.py windows
Each stage writes st_<stage>.json and exits with status 1 if a check fails.
"""
import argparse
import copy
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ['CUDA_VISIBLE_DEVICES'] = ''                       # the self-test never uses a GPU

HERE = Path(__file__).resolve()
WORK = HERE.parents[2]
REV = WORK.parent
ST = REV / 'cache' / '_selftest_extra' / 'crystal'
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(WORK / 'scripts' / 'rev'))
sys.path.insert(0, str(WORK / 'scripts'))
sys.path.insert(0, str(WORK / 'src'))

import cv2                                                   # noqa: E402
import numpy as np                                           # noqa: E402
import torch                                                 # noqa: E402
from scipy import ndimage as ndi                             # noqa: E402

import eval_crystal as E                                     # noqa: E402
import infer_crystal as IC                                   # noqa: E402
import eval_crystal_strata as S                              # noqa: E402
from eval_common import recipe_resamples                     # noqa: E402
from common.smooth import gblur                              # noqa: E402
from data.splits import load_split                           # noqa: E402
from e2e.model import EPS, E2EModel                          # noqa: E402

BACKUP = REV / 'cache' / '_rev13_backup' / 'eval_crystal.py'
INFER = ST / 'infer'
REFRES = ST / 'refresults'
FOLD0 = ['main_recipe_s0', 'main_recipe_s1', 'main_recipe_s2', 'abl_r6_s0', 'abl_r15_s0', 'abl_r20_s0', 'abl_z3_s0', 'abl_z5_s0']
FOLD1 = ['main_recipe_s0', 'abl_r6_s0', 'abl_z3_s0']
PY = sys.executable


class Checks:
    def __init__(self, stage):
        self.stage, self.rows, self.t0 = stage, [], time.time()

    def __call__(self, name, ok, detail=''):
        self.rows.append(dict(check=name, passed=bool(ok), detail=str(detail)))
        print(('PASS  ' if ok else 'FAIL  ') + name + (f'  [{detail}]' if str(detail) else ''), flush=True)
        return bool(ok)

    def close(self, **extra):
        failed = sum(not r['passed'] for r in self.rows)
        IC.save_json(ST / f'st_{self.stage}.json', dict(stage=self.stage, passed=len(self.rows) - failed, failed=failed,
                                                       seconds=round(time.time() - self.t0, 1), torch=torch.__version__,
                                                       code={p.name: IC.sha256_file(p) for p in
                                                             (E.HERE, Path(IC.__file__), Path(S.__file__), HERE.parent / 'eval_crystal_sens.py', HERE)},
                                                       checks=self.rows, **extra))
        print(f'{self.stage}: {len(self.rows) - failed} passed, {failed} failed, {time.time() - self.t0:.0f}s', flush=True)
        sys.exit(1 if failed else 0)


def aborts(f):
    """True if f() stops with SystemExit or AssertionError."""
    try:
        f()
    except (SystemExit, AssertionError) as e:
        return True, str(e)
    return False, ''


# ================================================================ unit: synthetic inputs
def circle(cx, cy, d, n=180):
    r = math.sqrt(math.pi * d * d / 4 / (n / 2 * math.sin(2 * math.pi / n)))        # n-gon with the area of a circle of diameter d
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).tolist()


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def synthetic_export(rng, windows=None):
    out = {}
    for wid in E.MAIN + E.EXTRA:
        ai = [dict(aid=f'{wid}-m{k}', poly=circle(*rng.uniform(80, 500, 2), rng.uniform(10, 70), 24), uncertain=bool(rng.random() < 0.3),
                   fresh=bool(k % 2)) for k in range(6)]
        items = ai[1:] + [dict(poly=circle(400, 300, 30, 24), uncertain=False)]
        out[wid] = dict(done=False, seen=True, done_at=None, seconds=3, items=items, ai_total=6, removed=[ai[0]['aid']], retagged=[], added=1)
    return dict(tool='crystal-manual', mode='ai-review', version=1, round=11, exported='synthetic', small_px=20, large_px=40,
                box=dict(x0=200, y0=150, x1=600, y1=450), windows=windows or out)


def model_rect(x0, y0, x1, y1, win_x0, win_y0):
    """rectangle on the 896 model grid -> polygon in window coordinates"""
    sx, sy = 2560 / 896, 1920 / 896
    return rect(x0 * sx - win_x0, y0 * sy - win_y0, x1 * sx - win_x0, y1 * sy - win_y0)


def unit_eval_crystal(c, old):
    c('backup of the previous eval_crystal.py is the revision-12 version (central box, no round-11 reading)',
      all(s in BACKUP.read_text() for s in ('revisions 5, 6, 11, 12)', "BOX = (200, 150, 600, 450)", 'BOX[0] <= p[\'cx\'] <= BOX[2]'))
      and 'revision 13' not in BACKUP.read_text() and IC.sha256_file(BACKUP) != IC.sha256_file(E.HERE), f'sha256 {IC.sha256_file(BACKUP)[:16]}')
    got = [E.tier(circle(40, 40, d)) for d in (19.9, 20.1, 39.9, 40.1)] + [E.tier(circle(770, 580, 25)), E.tier(circle(400, 300, 25))]
    c('tiers: <20 X, 20-40 M anywhere, >=40 L', got == ['X', 'M', 'M', 'L', 'M', 'M'], got)
    rng = np.random.default_rng(1)
    bad = moved = 0
    for _ in range(400):
        p = circle(*rng.uniform(0, 600, 2), rng.uniform(8, 80), 16)
        a, b = old.tier(p), E.tier(p)
        if a != b:
            bad += not (a == 'X' and b == 'M'); moved += 1
    c('tiers differ from revision 12 only for medium outlines outside the central box', bad == 0 and moved > 0, f'{moved} moved to M')

    # hand-built window: model-grid rectangles -> window (x0 = 800, y0 = 600 native = model 280..560 in x and y)
    wx, wy = 800, 600
    lab = np.zeros((896, 896), np.int32)
    R = {1: (300, 300, 320, 320),     # inside certain reference A
         2: (400, 300, 420, 320),     # only an uncertain reference
         3: (500, 300, 520, 320),     # no reference
         4: (300, 400, 303, 403),     # smaller than 20 px
         5: (250, 450, 290, 470),     # centroid outside the window
         6: (270, 520, 330, 540),     # cut by the left border: 22.5 % of the whole, 27 % of the visible part inside a reference
         7: (285, 285, 297, 297),     # corner, outside the central box
         8: (350, 350, 360, 370),     # covers 20 % of reference F
         9: (450, 350, 459, 370)}     # covers 45 % of reference G
    for i, (a, b, cc, d) in R.items():
        lab[b:d, a:cc] = i
    refs = [('A', R[1], False), ('B', (400, 300, 410, 320), True), ('C', (500, 450, 520, 470), False), ('D', (285, 285, 297, 297), False),
            ('F', (350, 350, 400, 370), False), ('G', (450, 350, 470, 370), False), ('H', (280, 520, 293.5, 540), False)]
    items = [dict(poly=model_rect(*r, wx, wy), uncertain=u) for _, r, u in refs]
    masks = [E.fill(it['poly']) for it in items]
    rr = [dict(mask=m, all_mask=m, tier=E.tier(it['poly']), uncertain=it['uncertain'], phase=None) for m, it in zip(masks, items)]
    view, info = E.regions_of(lab, wx, wy)
    det, iou, prec = E.score(view, info, rr)
    n1 = [p for p in info if p['id'] == 1][0]
    c('native area and centroid of a predicted region', abs(n1['area'] - 400 * (2560 / 896) * (1920 / 896)) < 1e-6
      and abs(n1['cx'] - (310 * 2560 / 896 - wx)) < 1e-6 and abs(n1['cy'] - (310 * 1920 / 896 - wy)) < 1e-6)
    c('cut flag: only regions that reach outside the window', sorted(p['id'] for p in info if p['cut']) == [5, 6], [p['id'] for p in info if p['cut']])
    c('which regions enter precision (>= 20 px, centroid inside the window)', sorted(p['id'] for p in info if E.in_precision(p)) == [1, 2, 3, 6, 7, 8, 9])
    c('detection: 25 % coverage rule', det == [True, True, False, True, False, True, True], det)
    c('matching at IoU >= 0.3', [v is not None for v in iou] == [True, True, False, True, False, True, False], [None if v is None else round(v, 3) for v in iou])
    c('precision counts (uncertain-only region left out of the primary, cut region judged on its whole area)',
      prec == dict(n=6, ok=4, n_u=7, ok_u=5, cut=1, cut_flip=1), prec)
    vo, io = old.regions_of(lab, wx, wy)
    do, iouo, po = old.score(vo, io, rr)
    c('revision 12 on the same input leaves out the regions outside the central box', po['n_u'] < prec['n_u'] and do == det, po)
    two = np.zeros((896, 896), np.int32); two[300:320, 300:312] = 1; two[300:320, 312:320] = 2
    r1 = [dict(mask=E.fill(model_rect(300, 300, 320, 320, wx, wy)), uncertain=False, tier='L', phase=None)]
    r1[0]['all_mask'] = r1[0]['mask']
    d2, i2, p2 = E.score(*E.regions_of(two, wx, wy), r1)
    c('one reference is matched to one region only (largest IoU), both regions count as correct', d2 == [True] and abs(i2[0] - 0.6) < 0.03 and p2['ok'] == 2, i2)
    c('empty prediction', E.score(*E.regions_of(np.zeros((896, 896), np.int32), wx, wy), rr)[2] == dict(n=0, ok=0, n_u=0, ok_u=0, cut=0, cut_flip=0))

    same_all = same_central = 0
    trials = 40
    for t in range(trials):
        lab = np.zeros((896, 896), np.int32)
        central = t % 2 == 0
        for i in range(1, 14):
            w, h = rng.integers(3, 26, 2)
            if central:      # centroid inside the central box of revision 12
                cx = rng.uniform((wx + 240) * 896 / 2560, (wx + 560) * 896 / 2560); cy = rng.uniform((wy + 180) * 896 / 1920, (wy + 420) * 896 / 1920)
            else:
                cx = rng.uniform(250, 590); cy = rng.uniform(250, 590)
            x, y = int(cx - w / 2), int(cy - h / 2)
            block = lab[y:y + h, x:x + w]
            if not block.any():
                block[:] = i
        rr = []
        for _ in range(12):
            p = circle(*rng.uniform(60, 540, 2), rng.uniform(20, 90), 20)
            m = E.fill(p); rr.append(dict(mask=m, all_mask=m, uncertain=bool(rng.random() < 0.3), tier=E.tier(p), phase=None))
        a = E.score(*E.regions_of(lab, wx, wy), rr)
        b = old.score(*old.regions_of(lab, wx, wy), rr)
        same_all += a[0] == b[0] and a[1] == b[1]
        if central:
            same_central += all(a[2][k] == b[2][k] for k in ('n', 'ok', 'n_u', 'ok_u'))
    c('detection and matching identical to revision 12 on random inputs', same_all == trials, f'{same_all}/{trials}')
    c('precision identical to revision 12 when every region lies in the central box', same_central == trials // 2, f'{same_central}/{trials // 2}')


def unit_export(c):
    rng = np.random.default_rng(2)
    base = synthetic_export(rng)
    d = ST / 'unit'; d.mkdir(parents=True, exist_ok=True)

    def run(mut, allow=False):
        j = copy.deepcopy(base); mut(j)
        f = d / 'export.json'; f.write_text(json.dumps(j))
        return E.load_export(f, allow)
    c('a complete round-11 export is accepted', run(lambda j: None)[1] == [])
    for name, mut in (('round 9', lambda j: j.update(round=9)), ('no mode', lambda j: j.pop('mode')), ('other tool', lambda j: j.update(tool='x')),
                      ('window missing', lambda j: j['windows'].pop('B06')), ('extra window', lambda j: j['windows'].update(B01=j['windows']['B04'])),
                      ('no seen flag', lambda j: j['windows']['A03'].pop('seen')), ('seen not boolean', lambda j: j['windows']['A03'].update(seen=1)),
                      ('unseen window', lambda j: j['windows']['A07'].update(seen=False)),
                      ('removed list inconsistent', lambda j: j['windows']['A02'].update(removed=[])),
                      ('added count inconsistent', lambda j: j['windows']['A02'].update(added=3)),
                      ('outline outside the window', lambda j: j['windows']['A02']['items'][0]['poly'].__setitem__(0, [900, 10])),
                      ('uncertain not boolean', lambda j: j['windows']['A02']['items'][0].update(uncertain='no'))):
        ok, msg = aborts(lambda: run(mut))
        c(f'export rejected: {name}', ok, msg[-110:])
    c('unseen window accepted with --allow_unseen and reported', run(lambda j: j['windows']['A07'].update(seen=False), True)[1] == ['A07'])
    pages = ST / 'page_export'
    if (pages / 'page_export_all_seen.json').is_file():
        j, unseen = E.load_export(pages / 'page_export_all_seen.json')
        rc = E.review_counts(j['windows'])
        c('export written by the script of the second review page (synthetic outlines) is accepted',
          unseen == [] and rc['removed'] == 1 and rc['added'] == 1 and rc['retagged'] == 1 and rc['windows'] == 20, rc)
        ok, msg = aborts(lambda: E.load_export(pages / 'page_export_two_unseen.json'))
        c('page export with two windows never opened is rejected', ok and 'B07, B08' in msg, msg[-110:])
        c('... and reports them with --allow_unseen', E.load_export(pages / 'page_export_two_unseen.json', True)[1] == ['B07', 'B08'])
    else:
        c('page exports present in page_export/', False, 'make them with the node harness first')
    rc = E.review_counts(base['windows'])
    c('review counts', rc['ai_total'] == 120 and rc['removed'] == 20 and rc['added'] == 20 and rc['outlines'] == 120, rc)

    # fewer than 60 certain large particles in the main windows: main() must stop before anything is predicted
    class Reached(Exception):
        pass

    def reached(*a, **k):
        raise Reached
    keep = E.evaluate_windows, E.OUT_DIR
    E.evaluate_windows, E.OUT_DIR = reached, d / 'rev_eval_guard'

    def start(j, *extra):
        f = d / 'export_large.json'; f.write_text(json.dumps(j))
        try:
            E.main([str(f), '--round1', *extra])
        except Reached:
            return 'predicts'
        except SystemExit as e:
            return str(e)
        return 'returned'
    try:
        few = E.certain_large_main(base['windows'])
        msg = start(base)
        c('fewer than 60 certain large main particles: nothing is predicted', few < E.MIN_LARGE and 'certain large particles' in msg, f'{few}: {msg[-90:]}')
        c('... and --allow_few_large goes on', start(base, '--allow_few_large') == 'predicts')
        big = copy.deepcopy(base)
        e = big['windows']['A01']
        add = E.MIN_LARGE - few - 1
        e['items'] += [dict(poly=circle(400, 300, 45, 24), uncertain=False) for _ in range(add)]
        e['items'] += [dict(poly=circle(400, 300, 45, 24), uncertain=True), dict(poly=circle(400, 300, 39, 24), uncertain=False)]
        e['added'] += add + 2
        big['windows']['B04']['items'] += [dict(poly=circle(400, 300, 45, 24), uncertain=False)]; big['windows']['B04']['added'] += 1
        c('59 certain large (uncertain, medium and supplementary outlines not counted) still stops',
          E.certain_large_main(big['windows']) == 59 and 'certain large particles' in start(big))
        e['items'] += [dict(poly=circle(400, 300, 45, 24), uncertain=False)]; e['added'] += 1
        c('60 certain large main particles: no stop', E.certain_large_main(big['windows']) == 60 and start(big) == 'predicts')
    finally:
        E.evaluate_windows, E.OUT_DIR = keep


def unit_pooling(c):
    rng = np.random.default_rng(3)
    per = {}
    for wid in E.MAIN + E.EXTRA:
        n = int(rng.integers(0, 9))
        refs = [dict(tier='LM'[int(rng.integers(2))], uncertain=bool(rng.random() < 0.3), phase=E.PHASES[int(rng.integers(3))]) for _ in range(n)]
        pred = {}
        for s in E.MODEL_SOURCES + E.EDS_SOURCES:
            nn = int(rng.integers(0, 6)); ok = int(rng.integers(0, nn + 1))
            pred[s] = dict(det=[bool(rng.random() < 0.5) for _ in range(n)],
                           iou=[float(rng.uniform(0.3, 1)) if rng.random() < 0.3 else None for _ in range(n)],
                           prec=dict(n=nn, ok=ok, n_u=nn + 1, ok_u=ok + 1, cut=0, cut_flip=0))
        per[wid] = dict(refs=refs, pred=pred)
    tables = E.summarize(per, E.SOURCE_GROUPS)
    g = np.random.default_rng(20261128)
    worst = 0.0
    for name, ids, unc in E.SUBSETS:
        idx = g.integers(0, len(ids), (1000, len(ids)))
        for metric in ('detection, all', 'detection, large halite', 'precision', 'matched at IoU 0.3, large', 'mean IoU of matched pairs, large'):
            for grp, srcs in E.SOURCE_GROUPS.items():
                def value(sample):
                    out = []
                    for s in srcs:
                        num = den = 0
                        for i in sample:
                            r = per[ids[i]]
                            if metric == 'precision':
                                p = r['pred'][s]['prec']; num += p['ok_u' if unc else 'ok']; den += p['n_u' if unc else 'n']
                                continue
                            for j, x in enumerate(r['refs']):
                                if (x['uncertain'] and not unc) or (metric != 'detection, all' and x['tier'] != 'L') \
                                        or (metric == 'detection, large halite' and x['phase'] != 'halite'):
                                    continue
                                if metric.startswith('mean IoU'):
                                    if r['pred'][s]['iou'][j] is not None:
                                        num += r['pred'][s]['iou'][j]; den += 1
                                    continue
                                den += 1
                                num += (r['pred'][s]['iou'][j] is not None) if metric.startswith('matched') else r['pred'][s]['det'][j]
                        out.append(num / den if den else np.nan)
                    return float(np.mean(out))
                got = tables[name]['metrics'][metric][grp]
                boot = np.array([value(row) for row in idx]); boot = boot[np.isfinite(boot)]
                v = value(range(len(ids)))
                ref = [v] + ([float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if len(boot) else [np.nan] * 2)
                mine = [got['value']] + got['ci']
                for a, b in zip(mine, ref):
                    worst = max(worst, 0.0 if (math.isnan(a) and math.isnan(b)) else abs(a - b))
    c('pooled values and window bootstrap equal an independent loop', worst < 1e-12, f'max difference {worst:.2e}')


# ---------------------------------------------------------------- unit: strata on synthetic droplets
def synthetic_droplet(rng, empty_ref=False):
    yy, xx = np.mgrid[0:448, 0:448]
    drop = ((yy - 224) ** 2 + (xx - 224) ** 2 <= 200 ** 2).astype(np.uint8)
    z = np.zeros((448, 448), np.float32)
    if not empty_ref:
        for cy in range(80, 380, 40):
            for cx in range(80, 380, 40):
                r = rng.uniform(1.2, 6.0)
                z[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = rng.uniform(0.65, 1.0)
        z[(yy - 224) ** 2 + (xx - 400) ** 2 <= 18 ** 2] = 0.9                      # one instance larger than the seed window
    salt = {3: (z * 255).astype(np.uint8), 4: (z * 255).astype(np.uint8), 5: (np.where(z > 0.8, z, 0) * 255).astype(np.uint8)}
    eds = torch.from_numpy(rng.uniform(0.05, 0.5, (7, 896, 896)).astype(np.float32))
    proto = np.log(rng.uniform(0.5, 2.0, (3, 7))).astype(np.float32)
    return S.reference_from_arrays(eds, drop, salt, proto), proto


def perfect_identity(ref, proto, v):
    """one 5x5 seed core inside every instance of variant v; the grown region is the instance clipped to the seed window."""
    idx, lb, phase = ref[f'idx{v}'], ref[f'lab{v}'], ref[f'phase{v}']
    lab = np.zeros(896 * 896, np.int32); lab[idx] = lb; lab = lab.reshape(896, 896)
    seeds = np.zeros((896, 896), np.int64); half = np.zeros((896, 896), np.int64)
    n = len(phase)
    cents = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        j = int(((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2).argmin())
        y, x = ys[j], xs[j]
        m = np.zeros_like(seeds, bool); m[y - 2:y + 3, x - 2:x + 3] = True; m &= lab == k
        seeds[m] = k
    yy, xx = np.mgrid[0:896, 0:896]
    for k in range(1, n + 1):
        ys, xs = np.nonzero(seeds == k); cy, cx = ys.mean(), xs.mean()
        win = ((yy - np.rint(cy)) ** 2 + (xx - np.rint(cx)) ** 2 <= 400) & ((seeds == 0) | (seeds == k))
        half[win & (lab == k)] = k
    lbl = np.where(phase < 0, 2, phase)
    return dict(seeds=seeds.astype(np.int16), half=half.astype(np.int16), argm=half > 0, ids=np.arange(1, n + 1), pi=np.eye(3, dtype=np.float32)[lbl],
                mu=proto[lbl], drop_iou=1.0)


def unit_strata(c):
    rng = np.random.default_rng(4)
    ref, proto = synthetic_droplet(rng)
    off = S.disk_offsets(20)
    buf = S.Buffers()
    ident = perfect_identity(ref, proto, S.COMMON)
    V, Sm = S.run_droplet(buf, 'synthetic', ref, ident, off, proto)
    v = V[S.COMMON]; g = lambda k: v[S.BI[k]]
    n = g('n_inst')
    c('synthetic perfect seeds: recall 1, every instance matched, precision 1', n > 40 and g('n_det') == n and g('inst_matched') == n and g('n_pair') == n
      and Sm[1, S.SI['on']] == Sm[1, S.SI['n']] == n, f'{int(n)} instances')
    c('synthetic: window IoU 1 for every pair', abs(g('iou_window') - n) < 1e-9, f"mean {g('iou_window') / n:.6f}")
    c('synthetic: exactly one instance extends beyond the seed window, its full IoU is below 1', g('pair_beyond') == 1 and g('inst_beyond') == 1
      and n - 1 < g('iou_full') < n - 1e-6 and abs(g('cov') - g('iou_full')) < 1e-9, f"full IoU sum {g('iou_full'):.4f} of {int(n)}")
    conf = v[S.BI['confF00']:S.BI['confF00'] + 9].reshape(3, 3)
    c('synthetic: phase confusion (full-instance label) is diagonal', conf.sum() > 0 and conf.sum() == np.trace(conf))
    blocks = v[:S.N_STRATA * S.NB].reshape(S.N_STRATA, S.NB)
    c('area strata and phase strata each add up to the overall block', np.allclose(blocks[1:6].sum(0), blocks[0]) and np.allclose(blocks[6:10].sum(0), blocks[0]))
    c('minimum area removes instances (3 -> 12 -> 50)', V[S.VAR.index((4, 3))][0] > V[S.VAR.index((4, 12))][0] > V[S.VAR.index((4, 50))][0],
      [int(V[S.VAR.index((4, a))][0]) for a in S.AMIN])
    c('buffers are clean after a droplet', not buf.ref.any() and (buf.pos == -1).all())
    none = dict(seeds=np.zeros((896, 896), np.int16), half=np.zeros((896, 896), np.int16), argm=np.zeros((896, 896), bool), ids=np.zeros(0, np.int64),
                pi=np.zeros((0, 3), np.float32), mu=np.zeros((0, 7), np.float32), drop_iou=0.0)
    V0, S0 = S.run_droplet(buf, 'synthetic', ref, none, off, proto)
    c('droplet without seeds: nothing detected, recall and precision not defined (as seed_scores)', V0[S.COMMON][S.BI['n_inst']] == n and V0[:, S.BI['n_det']].sum() == 0
      and V0[:, S.EI['recall_valid']].sum() == 0 and S0[:, S.SI['prec_valid']].sum() == 0)
    eref, _ = synthetic_droplet(rng, empty_ref=True)
    V1, S1 = S.run_droplet(buf, 'synthetic', eref, ident, off, proto)
    c('droplet without reference instances: precision 0, no pairs', V1.sum() == V1[:, S.EI['recall_valid']].sum() == 0 and S1[1, S.SI['on']] == 0 and S1[1, S.SI['prec_valid']] == 1)
    V2, S2_ = S.run_droplet(buf, 'synthetic', eref, none, off, proto)
    c('droplet without instances and seeds', V2.sum() == 0 and S2_[:, S.SI['n']].sum() == 0)
    m = S.pooled_metrics(V0[S.COMMON][None].sum(0), S0[1][None].sum(0))
    c('pooled metrics of an empty set are not-a-number, not zero', math.isnan(float(m[('overall', 'all')]['iou_window'])) and math.isnan(float(m[('overall', 'all')]['precision'])))


def stage_unit(args):
    c = Checks('unit')
    spec = importlib.util.spec_from_file_location('eval_crystal_rev12', BACKUP)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    unit_eval_crystal(c, old)
    unit_export(c)
    unit_pooling(c)
    unit_strata(c)
    def reached(*a, **k):
        raise RuntimeError('a guard let a forbidden call through')
    IC.run_one, S.mp.get_context = reached, reached               # a failing guard stops here before anything is computed
    guard = [aborts(lambda a=a: IC.main(a + ['--device', 'cpu']))[0] for a in (['--part', 'val', '--out', str(WORK / 'results/rev_extra')],
                                                        ['--part', 'test', '--out', str(ST / 'x')],
                                                        ['--part', 'test', '--out', str(WORK / 'results/rev_extra'), '--runs', 'main_recipe_s0'],
                                                        ['--part', 'test', '--out', str(WORK / 'results/rev_extra'), '--ids_file', 'x'],
                                                        ['--part', 'val', '--out', str(ST / 'x'), '--runs', 'abl_r6_s3'])]
    c('infer_crystal refuses: val outside the self-test folder, test inside it, main runs into the iv_run tree, test subsets, unknown runs', all(guard), guard)
    guard = [aborts(lambda a=a: S.main(a))[0] for a in (['--part', 'val'], ['--part', 'test', '--runs', 'main_recipe_s0'], ['--part', 'test', '--n_boot', '10'],
                                                       ['--part', 'test', '--out', str(ST / 'x')])]
    c('eval_crystal_strata refuses: val outside the self-test folder, incomplete formal runs', all(guard), guard)
    c.close()


# ================================================================ refmetrics: the training script on validation folds (CPU)
def ref_one(run, fold, threads):
    torch.set_num_threads(threads)
    os.chdir(WORK)
    from torch.utils.data import DataLoader
    from e2e import train as T
    from e2e.data import E2EDataset, collate
    ck = torch.load(WORK / 'results/cv5' / run / f'fold{fold}' / 'best.pt', map_location='cpu', weights_only=False)
    a = ck['args']
    proto = np.log(np.array(json.loads((WORK / a['proto'].format(fold=fold)).read_text())['centroids_enrichment'], np.float32))
    targs = argparse.Namespace(**a)
    targs.proto0 = torch.tensor(proto); targs.phase_w = torch.tensor([float(x) for x in a['phase_weights'].split(',')])
    ystats = tuple(x.clone() for x in ck['ystats'])
    model = E2EModel.from_args(dict(a, seeds='given'), proto, pretrained=False)
    model.set_conc_stats(*ystats); model.load_state_dict(ck['state_dict'], strict=True); model.seeds = a['seeds']
    parts = load_split(a['split'], fold)
    ds = E2EDataset(a['root'], parts[1], False, a['eds_align'], drop_key=a['drop_key'], crystal_dir=WORK / a['crystal_dir'].format(fold=fold),
                    target_dir=WORK / a['target_dir'], size=a['size'])
    test = {tuple(k) for k in parts[2]}
    assert not test & {tuple(s['recipe']) for s in ds.base.samples}, 'a test recipe in the validation set'
    dl = DataLoader(ds, batch_size=a['batch'], shuffle=False, num_workers=2, collate_fn=collate)
    t0 = time.time()
    m = T.evaluate(model, dl, torch.device('cpu'), targs, ystats, save=None, tta=False, examples=False)
    d = REFRES / run / f'fold{fold}'; d.mkdir(parents=True, exist_ok=True)
    if not (d / 'best.pt').exists():
        os.symlink(WORK / 'results/cv5' / run / f'fold{fold}' / 'best.pt', d / 'best.pt')
    IC.save_json(d / 'metrics.json', dict(note='self-test: train.evaluate() on the validation fold, CPU', n=len(ds), threads=threads, val_selected=m))
    print(f'{run} fold{fold}: evaluate() on {len(ds)} validation droplets, {time.time() - t0:.0f}s', flush=True)


def stage_refmetrics(args):
    todo = [(r, 0) for r in FOLD0] + [(r, 1) for r in FOLD1]
    todo = [(r, f) for r, f in todo if args.overwrite or not (REFRES / r / f'fold{f}' / 'metrics.json').is_file()]
    c = Checks('refmetrics')
    running, queue = [], list(todo)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
    while queue or running:
        while queue and len(running) < args.procs:
            r, f = queue.pop(0)
            log = ST / 'logs' / f'ref_{r}_f{f}.log'; log.parent.mkdir(parents=True, exist_ok=True)
            running.append((r, f, subprocess.Popen([PY, str(HERE), 'refone', '--run', r, '--fold', str(f), '--threads', str(args.threads)],
                                                   env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT, cwd=str(WORK))))
        time.sleep(2)
        for item in list(running):
            r, f, p = item
            if p.poll() is not None:
                running.remove(item); c(f'train.evaluate() {r} fold {f}', p.returncode == 0, f'exit {p.returncode}')
    c('all reference files present', all((REFRES / r / f'fold{f}' / 'metrics.json').is_file() for r, f in [(r, 0) for r in FOLD0] + [(r, 1) for r in FOLD1]))
    c.close()


# ================================================================ strata: eval_crystal_strata against train.py and a naive loop
def strata_cmd(runs, folds, tag, infer=INFER):
    return [PY, str(HERE.parent / 'eval_crystal_strata.py'), '--part', 'val', '--folds', *map(str, folds), '--runs', *runs,
            '--results', str(REFRES), '--main_dir', str(infer), '--abl_dir', str(infer), '--work_out', str(ST / f'strata_{tag}_parts'),
            '--out', str(ST / f'strata_{tag}'), '--workers', '12']


def naive_rows(run, fold, sid, I, row):
    """every statistic of one droplet recomputed with boolean images, one instance / one seed at a time."""
    from e2e.data import E2EDataset
    a = torch.load(WORK / 'results/cv5' / run / f'fold{fold}' / 'best.pt', map_location='cpu', weights_only=False, mmap=True)['args']
    t, s, r = int(sid.split('_')[0][1:]), int(sid.split('_')[1][1:]), int(sid.split('_')[2])
    proto = S.proto_of(fold)
    ds = E2EDataset(str(WORK / 'data'), [(t, s, r)], False, str(WORK / 'data/derived/eds_registration.json'), drop_key='drop_hull',
                    crystal_dir=WORK / a['crystal_dir'].format(fold=fold), target_dir=WORK / a['target_dir'], size=896)
    it = ds[0]
    assert it['sample_id'] == sid
    eds, drop_t = it['eds'], it['drop']
    drop = drop_t.numpy() > 0
    dmean = (eds * (drop_t > 0).float()[None]).sum((1, 2)) / (drop_t > 0).float().sum().clamp(min=1)
    ct = ((gblur(eds[None], 2.0)[0] + EPS) / (dmean[:, None, None] + EPS)).log().numpy()
    i = row
    p0, p1 = I['offsets'][i], I['offsets'][i + 1]
    seeds, half, argm = I['seeds'][i].astype(np.int64), I['region_half'][i].astype(np.int64), I['region_argmax'][i] > 0
    ids, pi, mu = I['ids'][p0:p1].astype(np.int64), I['pi'][p0:p1], I['mu'][p0:p1]
    R = a['R'] * 2
    lab_in = np.where(drop, seeds, 0)
    did = [k for k in np.unique(lab_in) if k > 0]
    dil_seed = ndi.binary_dilation(lab_in > 0, iterations=2)
    pred = {int(k): int(p.argmax()) for k, p in zip(ids, pi)}
    base = {int(k): int(((m[None] - proto) ** 2).sum(-1).argmin()) for k, m in zip(ids, mu)}
    yy, xx = np.mgrid[0:896, 0:896]
    seed_info = []
    for k in ids:
        ys, xs = np.nonzero(seeds == k)
        cy, cx = np.float32(ys.sum()) / np.float32(len(ys)), np.float32(xs.sum()) / np.float32(len(xs))
        ry, rx = int(np.rint(cy)), int(np.rint(cx))
        y0, y1, x0, x1 = max(ry - R, 0), min(ry + R + 1, 896), max(rx - R, 0), min(rx + R + 1, 896)
        sl = (slice(y0, y1), slice(x0, x1))
        disk = (yy[sl] - ry) ** 2 + (xx[sl] - rx) ** 2 <= R * R
        valid = disk & ((seeds[sl] == 0) | (seeds[sl] == k))
        near = valid & ((yy[sl].astype(np.float32) - cy) ** 2 + (xx[sl].astype(np.float32) - cx) ** 2 <= 10.0)
        seed_info.append((int(k), sl, disk, valid, near))
    half_area = np.bincount(half.ravel(), minlength=int(max(half.max(), ids.max() if len(ids) else 0)) + 1)
    V = np.zeros((len(S.VAR), S.NV)); Sm = np.zeros((3, S.NS))
    for zi, z in enumerate(S.Z):
        with np.load(WORK / S.TDIR[z] / f'Table_{t}__Sample_{s}__{r}_rep.npz') as f:
            salt = np.repeat(np.repeat(f['salt'], 2, 0), 2, 1).astype(np.float32) / 255.0
        good = ndi.binary_dilation((salt > 0.25) & drop, iterations=2)
        on = [bool(good[lab_in == k].any()) for k in did]
        x = Sm[zi]
        x[S.SI['nseeds']] = len(did); x[S.SI['drop_iou']] = float(I['drop_iou'][i])
        if did:
            x[S.SI['n']], x[S.SI['on']] = len(did), sum(on)
            x[S.SI['prec_d']], x[S.SI['prec_valid']] = np.mean(on), 1
            for k, o in zip(did, on):
                a4 = half_area[k] / 4
                b = 0 if a4 < 3 else 1 if a4 < 5 else 2 if a4 < 10 else 3 if a4 < 20 else 4 if a4 < 50 else 5
                x[S.SI[f'n_a{b}']] += 1; x[S.SI[f'on_a{b}']] += o
                x[S.SI[f'n_p{pred[int(k)]}']] += 1; x[S.SI[f'on_p{pred[int(k)]}']] += o
        lab0, n0 = ndi.label((salt > 0.5) & drop)
        sizes = np.bincount(lab0.ravel(), minlength=n0 + 1)
        boxes = ndi.find_objects(lab0)
        for amin in S.AMIN:
            v = S.VAR.index((z, amin))
            keep = [k for k in range(1, n0 + 1) if sizes[k] >= amin * 4]
            lab = np.where(np.isin(lab0, keep), lab0, 0)
            row_ = V[v]
            info = {}
            for k in keep:
                sl = boxes[k - 1]; m = lab[sl] == k; area = int(m.sum()); a4 = area / 4
                ab = 1 + (0 if a4 < 5 else 1 if a4 < 10 else 2 if a4 < 20 else 3 if a4 < 50 else 4)
                full = int((((ct[(slice(None),) + sl][:, m].astype(np.float64).mean(1)).astype(np.float32)[None] - proto) ** 2).sum(-1).argmin()) if area >= 20 else -1
                info[k] = dict(area=area, strata=(0, ab, 6 + (full if full >= 0 else 3)), full=full, det=bool(dil_seed[sl][m].any()),
                               cov=float((half[sl][m] > 0).mean()), covg=float(argm[sl][m].mean()), matched=False, all_beyond=True)
                for g in info[k]['strata']:
                    q = row_[g * S.NB:(g + 1) * S.NB]
                    q[S.BI['n_inst']] += 1; q[S.BI['n_det']] += info[k]['det']; q[S.BI['cov']] += info[k]['cov']; q[S.BI['cov_grown']] += info[k]['covg']
            iw, if_ = [], []
            for k, sl, disk, valid, near in seed_info:
                near_vals = lab[sl][near]
                mi = int(near_vals.max()) if near_vals.size else 0
                if mi == 0:
                    continue
                T = valid & (lab[sl] == mi)
                A = half[sl] == k
                assert A.sum() == half_area[k], 'region leaves its window'
                inter = int((A & T).sum()); ta = int(T.sum())
                w_iou = inter / max(int((A | T).sum()), 1)
                f_iou = inter / (int(half_area[k]) + info[mi]['area'] - inter)
                beyond = int((disk & (lab[sl] == mi)).sum()) < info[mi]['area']
                info[mi]['matched'] = True; info[mi]['all_beyond'] &= beyond
                lbl = -1
                if ta >= 20:
                    mean = (ct[(slice(None),) + sl][:, T].astype(np.float64).sum(1) / ta).astype(np.float32)
                    lbl = int(((mean[None] - proto) ** 2).sum(-1).argmin())
                iw.append(w_iou); if_.append(f_iou)
                for g in info[mi]['strata']:
                    q = row_[g * S.NB:(g + 1) * S.NB]
                    q[S.BI['n_pair']] += 1; q[S.BI['iou_window']] += w_iou; q[S.BI['iou_full']] += f_iou; q[S.BI['pair_beyond']] += beyond
                    if lbl >= 0:
                        q[S.BI[f'confW{lbl}{pred[k]}']] += 1
                    if info[mi]['full'] >= 0:
                        q[S.BI[f"confF{info[mi]['full']}{pred[k]}"]] += 1
                if lbl >= 0:
                    row_[S.EI[f'confB{lbl}{base[k]}']] += 1
            for k in keep:
                if info[k]['matched']:
                    for g in info[k]['strata']:
                        q = row_[g * S.NB:(g + 1) * S.NB]
                        q[S.BI['inst_matched']] += 1; q[S.BI['inst_beyond']] += info[k]['all_beyond']
            if keep and did:
                row_[S.EI['recall_d']] = np.mean([info[k]['det'] for k in keep]); row_[S.EI['recall_valid']] = 1
            if iw:
                row_[S.EI['iouw_d']], row_[S.EI['iouf_d']], row_[S.EI['iou_valid']] = np.mean(iw), np.mean(if_), 1
    return V, Sm


def stage_strata(args):
    c = Checks('strata')
    for tag, runs, folds in (('ref', FOLD0, [0]), ('ref2', FOLD1, [0, 1])):
        shutil.rmtree(ST / f'strata_{tag}_parts', ignore_errors=True)
        r = subprocess.run(strata_cmd(runs, folds, tag), cwd=str(WORK), capture_output=True, text=True, timeout=1100)
        (ST / 'logs').mkdir(parents=True, exist_ok=True); (ST / 'logs' / f'strata_{tag}.log').write_text(r.stdout + r.stderr)
        if not c(f'eval_crystal_strata.py on validation folds {folds}, {len(runs)} runs', r.returncode == 0, (r.stdout + r.stderr)[-300:] if r.returncode else ''):
            c.close()
        chk = json.loads((ST / f'strata_{tag}' / 'crystal_strata_check.json').read_text())
        worst = {}
        for row in chk['rows']:
            for k, v in row['values'].items():
                worst[k] = max(worst.get(k, 0.0), abs(v['difference']))
        exact = {k: (5.1e-5 if k == 'region_iou' else 2e-6) for k in worst}          # train.py stores region_iou rounded to 4 digits
        c(f'[{tag}] all {len(runs) * len(folds)} run-folds compared with train.evaluate() on the same machine',
          chk['n_compared'] == len(runs) * len(folds) and chk['n_failed'] == 0)
        c(f'[{tag}] seed recall / precision / count, region IoU, phase accuracies, labelled seeds, droplet IoU equal train.py',
          all(worst[k] <= exact[k] for k in worst), {k: f'{v:.1e}' for k, v in worst.items()})
        bad = []
        for run in runs:
            for fold in folds:
                m = json.loads((REFRES / run / f'fold{fold}' / 'metrics.json').read_text())['val_selected']
                with np.load(ST / f'strata_{tag}_parts' / 'runs' / f'{run}_fold{fold}.npz') as z:
                    v = S.own_variant(run); i = S.BI['confW00']
                    conf = z['V'][:, v, i:i + 9].sum(0).reshape(3, 3).astype(int).tolist()
                if conf != m['phase_confusion']:
                    bad.append((run, fold, conf, m['phase_confusion']))
        c(f'[{tag}] phase confusion matrices equal train.py count for count', not bad, bad[:2])
        r2 = subprocess.run(strata_cmd(runs, folds, tag), cwd=str(WORK), capture_output=True, text=True, timeout=1100)
        c(f'[{tag}] second start reuses every finished part', r2.returncode == 0 and r2.stdout.count(' skipped ') == len(runs) * len(folds)
          and r2.stdout.count('finished before') == len(folds))

    # naive recomputation of single droplets
    rng = np.random.default_rng(5)
    worst, count = 0.0, 0
    for run in ('main_recipe_s0', 'abl_r6_s0', 'abl_r20_s0', 'abl_z5_s0'):
        with np.load(ST / 'strata_ref_parts' / 'runs' / f'{run}_fold0.npz') as z:
            V, Sm, sids = z['V'], z['S'], [str(s) for s in z['sample_ids']]
        with np.load(INFER / run / 'fold0' / 'identity.npz') as z:
            I = {k: z[k] for k in ('sample_ids', 'offsets', 'drop_iou', 'ids', 'pi', 'mu', 'seeds', 'region_half', 'region_argmax')}
        pos = {str(s): i for i, s in enumerate(I['sample_ids'])}
        for j in rng.choice(len(sids), 3, replace=False):
            Vn, Sn = naive_rows(run, 0, sids[j], I, pos[sids[j]])
            d = max(float(np.abs(Vn - V[j]).max()), float(np.abs(Sn - Sm[j]).max()))
            if d > 1e-4:
                k = np.unravel_index(np.abs(Vn - V[j]).argmax(), Vn.shape)
                print('   differs', run, sids[j], 'V', k, Vn[k], V[j][k], 'S', float(np.abs(Sn - Sm[j]).max()), flush=True)
            worst, count = max(worst, d), count + 1
    c('all per-droplet statistics (9 references x strata) equal a naive per-instance / per-seed recomputation', worst < 1e-4,
      f'{count} droplet-runs, max difference {worst:.2e}')

    # bootstrap weights and differences against explicit resampling
    res = json.loads((ST / 'strata_ref2' / 'crystal_strata.json').read_text())
    parts, ids = {}, {}
    for run in FOLD1:
        parts[run] = []
        for fold in (0, 1):
            with np.load(ST / 'strata_ref2_parts' / 'runs' / f'{run}_fold{fold}.npz') as z:
                parts[run].append((z['V'], z['S'])); ids[fold] = [str(s) for s in z['sample_ids']]
    boots = recipe_resamples([np.array(ids[0]), np.array(ids[1])], 1000, 0)
    worst = 0.0
    for x, run in (('r6', 'abl_r6_s0'), ('z3', 'abl_z3_s0')):
        v = S.COMMON; zi = 1
        def values(name, idx):
            rec, iou, pool_r, pool_p = [], [], np.zeros(2), np.zeros(2)
            for f, (V, Sm) in enumerate(parts[name]):
                a, b = V[idx[f], v], Sm[idx[f], zi]
                rec.append(a[:, S.EI['recall_d']].sum() / a[:, S.EI['recall_valid']].sum())
                iou.append(a[:, S.EI['iouw_d']].sum() / a[:, S.EI['iou_valid']].sum())
                pool_r += (a[:, S.BI['n_det']].sum(), a[:, S.BI['n_inst']].sum()); pool_p += (b[:, S.SI['on']].sum(), b[:, S.SI['n']].sum())
            return np.array([np.mean(rec), np.mean(iou), pool_r[0] / pool_r[1], pool_p[0] / pool_p[1]])
        d = np.array([values(run, b) - values('main_recipe_s0', b) for b in boots])
        full = [np.arange(len(ids[0])), np.arange(len(ids[1]))]
        point = values(run, full) - values('main_recipe_s0', full)
        got = res['differences'][f'{x} - main_s012 @ z4_min3']
        entries = [got['droplet_average']['seed_recall'], got['droplet_average']['region_iou'], got['pooled']['overall|all|recall'], got['pooled']['overall|all|precision']]
        for k, e in enumerate(entries):
            ref = [point[k], np.percentile(d[:, k], 2.5), np.percentile(d[:, k], 97.5)]
            worst = max(worst, max(abs(a - b) for a, b in zip([e['delta']] + e['ci95'], ref)))
    c('paired recipe bootstrap of the differences equals explicit resampling of droplets (two folds)', worst < 1e-12, f'max difference {worst:.2e}')
    c('z3 model is also compared on its own threshold', 'z3 - main_s012 @ z3_min3' in res['differences'] and 'z5 - main_s012 @ z5_min3' not in res['differences'])
    full = json.loads((ST / 'strata_ref' / 'crystal_strata.json').read_text())
    c('summary of the 8-run call: 7 groups, 9 references, differences for the five sensitivity settings',
      set(full['groups']) == {'main', 'main_s012', 'r6', 'r15', 'r20', 'z3', 'z5'} and all(len(g['variants']) == 9 for g in full['groups'].values())
      and len(full['differences']) == 7 and full['part'] == 'val' and full['complete']['r6'] is False)
    csv_lines = (ST / 'strata_ref' / 'crystal_strata.csv').read_text().splitlines()
    md = (ST / 'strata_ref' / 'crystal_strata.md').read_text()
    c('csv and markdown written, no not-a-number text in the markdown', len(csv_lines) > 1000 and md.count('\n## ') >= 7 and ' nan' not in md, f'{len(csv_lines)} csv lines')

    # the identity files of iv_run.py (batch of one) give the same statistics as those of infer_crystal.py (batch of eight)
    iv = REV / 'cache' / '_selftest_extra' / 'iv' / 'run'
    if (iv / 'main_recipe_s0' / 'fold0' / 'identity.npz').is_file():
        mix = ST / 'mix_identity'
        shutil.rmtree(mix, ignore_errors=True); (mix / 'main_recipe_s0' / 'fold0').mkdir(parents=True)
        for name in ('identity.npz', 'done.json'):
            shutil.copy(iv / 'main_recipe_s0' / 'fold0' / name, mix / 'main_recipe_s0' / 'fold0' / name)
        shutil.rmtree(ST / 'strata_iv_parts', ignore_errors=True)
        r = subprocess.run(strata_cmd(['main_recipe_s0'], [0], 'iv', mix), cwd=str(WORK), capture_output=True, text=True, timeout=900)
        ok = c('strata reads the identity.npz written by iv_run.py (validation subset)', r.returncode == 0, (r.stdout + r.stderr)[-300:] if r.returncode else '')
        if ok:
            with np.load(ST / 'strata_iv_parts' / 'runs' / 'main_recipe_s0_fold0.npz') as a, np.load(ST / 'strata_ref_parts' / 'runs' / 'main_recipe_s0_fold0.npz') as b:
                pos = {str(s): i for i, s in enumerate(b['sample_ids'])}
                rows = [pos[str(s)] for s in a['sample_ids']]
                dv = float(np.abs(a['V'] - b['V'][rows]).max()); ds = float(np.abs(a['S'] - b['S'][rows]).max())
            c('per-droplet statistics from iv_run.py and infer_crystal.py identity files agree (same device)', max(dv, ds) < 1e-4,
              f'{len(rows)} droplets, max difference V {dv:.1e}, S {ds:.1e}')
    else:
        c('identity file of the iv_run.py self-test available for the compatibility check', False, str(iv))
    c.close()


# ================================================================ windows: eval_crystal.py and eval_crystal_sens.py on training droplets
def build_windows(d):
    """20 synthetic windows on training droplets (four per fold) with outlines taken from the z=4 hot spots."""
    rng = np.random.default_rng(6)
    ids = E.MAIN + E.EXTRA
    used, meta, folds, export = set(), [], {}, {}
    for n, wid in enumerate(ids):
        k = n % 5
        train = sorted(tuple(int(v) for v in key[:2]) for key in load_split(str(WORK / E.SPLIT), k)[0])
        free = [t for t in train if t not in used]
        t, s = free[int(rng.integers(len(free)))]
        used.add((t, s)); folds[(t, s)] = k
        parts = load_split(str(WORK / E.SPLIT), k)
        assert (t, s) in {tuple(int(v) for v in x[:2]) for x in parts[0]}
        assert (t, s) not in {tuple(int(v) for v in x[:2]) for part in parts[1:] for x in part}
        w = dict(id=wid, table=t, sample=s, rep=int(rng.integers(1, 6)), kind='edge' if n % 2 else 'interior')
        lab = E.eds_labels(w, 4)
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        big = int(sizes.argmax())
        ys, xs = np.nonzero(lab == big)
        w['x0'] = int(np.clip(xs.mean() * 2560 / 448 - 400, 0, 2560 - 800)); w['y0'] = int(np.clip(ys.mean() * 1920 / 448 - 300, 0, 1920 - 600))
        meta.append(w)
        view = E.native_view(lab, w['x0'], w['y0'])
        polys = []
        for i in np.unique(view)[1:]:
            cs, _ = cv2.findContours((view == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            q = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
            if len(q) >= 3:
                polys.append(q.tolist())
        ai = [dict(aid=f'{wid}-m{j}', poly=p, uncertain=bool(j % 5 == 0), fresh=bool(j % 3 == 0)) for j, p in enumerate(polys, 1)]
        items = ai[1:] + [dict(poly=circle(400, 300, 35, 24), uncertain=False)]
        export[wid] = dict(done=True, seen=True, done_at=None, seconds=1, items=items, ai_total=len(ai), removed=[ai[0]['aid']] if ai else [],
                           retagged=[], added=1)
    d.mkdir(parents=True, exist_ok=True)
    (d / 'windows.json').write_text(json.dumps(dict(main=meta[:16], reserve=meta[16:])))
    j = synthetic_export(rng, export)
    (d / 'synthetic_export.json').write_text(json.dumps(j))
    for name, rnd, sel in (('round9.json', 9, E.MAIN), ('round10.json', 10, E.EXTRA)):
        (d / name).write_text(json.dumps(dict(j, round=rnd, windows={w: export[w] for w in sel})))
    return meta, folds


def stage_windows(args):
    c = Checks('windows')
    torch.set_num_threads(min(int(os.environ.get('OMP_NUM_THREADS', '16')), 16))
    d = ST / 'windows_eval'
    shutil.rmtree(d, ignore_errors=True)
    meta, folds = build_windows(d)
    real = E.window_folds()
    c('every synthetic window is a training droplet of the fold whose model scores it',
      len(folds) == 20 and all(real[k] != f for k, f in folds.items())
      and all(k in {tuple(int(v) for v in x[:2]) for x in load_split(str(WORK / E.SPLIT), f)[0]} for k, f in folds.items()))
    E.WINDOWS_JSON = d / 'windows.json'
    E.window_folds = lambda: dict(folds)
    E.OUT_DIR = d / 'rev_eval'
    exp = str(d / 'synthetic_export.json')
    argv = [exp, '--allow_few_large', '--round1', str(d / 'round9.json'), str(d / 'round10.json')]     # synthetic windows: few large outlines
    t0 = time.time()
    E.main(argv)
    c('eval_crystal.py runs end to end', (E.OUT_DIR / 'crystal.json').is_file() and (E.OUT_DIR / 'crystal.md').is_file(), f'{time.time() - t0:.0f}s')
    out = json.loads((E.OUT_DIR / 'crystal.json').read_text())
    per = out['windows']
    c('20 windows, 8 sources each, review counts of both rounds, no unseen window', list(per) == E.MAIN + E.EXTRA and all(set(r['pred']) == set(E.MODEL_SOURCES + E.EDS_SOURCES) for r in per.values())
      and out['review']['windows'] == 20 and out['review_round1']['windows'] == 20 and out['unseen_windows'] == [] and out['protocol_revision'] == 13)
    export = json.loads(Path(exp).read_text())['windows']
    n_scope = sum(E.tier(it['poly']) != 'X' for e in export.values() for it in e['items'])
    c('reference list = outlines of at least 20 px anywhere in the window', sum(len(r['refs']) for r in per.values()) == n_scope, f'{n_scope} outlines')
    # outlines traced from the z=4 hot spots themselves must be detected and matched by the z=4 source
    n = hit = m = 0
    for wid, r in per.items():
        k = [j for j, x in enumerate(r['refs'])]
        own = len(k) - 1                                           # the last outline is the added circle
        det = r['pred']['eds_z4']['det'][:own]; n += own; hit += sum(det)
        m += sum(v is not None for v in r['pred']['eds_z4']['iou'][:own])
    c('hot-spot outlines are detected and matched by their own hot spots (sanity of coordinates)', n > 0 and hit / n > 0.99 and m / n > 0.95, f'{hit}/{n} detected, {m}/{n} matched')
    md = (E.OUT_DIR / 'crystal.md').read_text()
    c('markdown states the revision, the whole window and the window-opening check', all(s in md for s in ('protocol revision 13', 'whole window', 'Windows opened in the second review: 20 of 20')))
    before = (E.OUT_DIR / 'crystal.json').stat().st_mtime_ns
    E.main(argv)
    c('second start with the same inputs does nothing', (E.OUT_DIR / 'crystal.json').stat().st_mtime_ns == before)
    j = json.loads(Path(exp).read_text()); j['windows']['A01']['items'].pop(); j['windows']['A01']['added'] = 0
    (d / 'other_export.json').write_text(json.dumps(j))
    ok, msg = aborts(lambda: E.main([str(d / 'other_export.json')] + argv[1:]))
    c('another export does not overwrite the result without --overwrite', ok and (E.OUT_DIR / 'crystal.json').stat().st_mtime_ns == before, msg[-100:])
    # grown regions of eval_crystal.py against those of infer_crystal.py for one training droplet and the same forward pass
    w = meta[0]; fold = folds[(w['table'], w['sample'])]
    model = E.load_model(E.RESULTS / f'main_recipe_s0/fold{fold}')
    sem = E.window_sem(w)
    gl = E.grown_labels(model, sem)
    with torch.no_grad():
        o = model(sem[None], torch.zeros((1, 896, 896), dtype=torch.long))
    io = IC.identity_outputs(o, 0, torch.zeros(896, 896))
    lut = np.concatenate([[0], o['crystals'][0]['ids'].numpy()])
    c('grown-region label map equals region_argmax of infer_crystal.identity_outputs', np.array_equal(lut[gl], io['region_argmax']), f'{int(gl.max())} regions')

    import eval_crystal_sens as T
    assert T.E is E
    sargs = [exp, '--parts', str(d / 'sens_parts'), '--out', str(d / 'sens_out')]
    t0 = time.time()
    T.main(sargs)
    c('eval_crystal_sens.py runs end to end and reproduces the main-model scores of crystal.json', (d / 'sens_out' / 'crystal_sens.json').is_file(), f'{time.time() - t0:.0f}s')
    sj = json.loads((d / 'sens_out' / 'crystal_sens.json').read_text())
    worst = 0.0
    for sname, ids, unc in E.SUBSETS:
        for mname, pick in E.METRICS:
            main = float(np.mean([E.ratio(*[x[:, None] for x in (np.array([pick(per[i], f'model_s{s}', unc)[q] for i in ids], float) for q in (0, 1))]) for s in range(3)]))
            got = sj['tables'][sname]['metrics'][mname]['main']['value']
            worst = max(worst, 0.0 if (math.isnan(main) and math.isnan(got)) else abs(main - got))
            for g in T.SENS:
                e = sj['tables'][sname]['metrics'][mname][g]
                diff = e['difference_from_main']['value']
                worst = max(worst, 0.0 if (math.isnan(diff)) else abs(diff - (e['value'] - got)))
    c('main group = mean of seeds 0-2 of crystal.json; differences = model minus main', worst < 1e-12, f'max difference {worst:.2e}')
    c('six groups, three window subsets, supplementary kept apart', len(sj['groups']) == 6 and list(sj['tables']) == [s[0] for s in E.SUBSETS])
    first = (d / 'sens_out' / 'crystal_sens.md').read_text()
    t0 = time.time()
    T.main(sargs)
    c('second start reuses the finished runs and writes the same tables', (d / 'sens_out' / 'crystal_sens.md').read_text() == first and time.time() - t0 < 120, f'{time.time() - t0:.0f}s')
    bad = json.loads((E.OUT_DIR / 'crystal.json').read_text())
    wid = next(w for w, r in bad['windows'].items() if r['pred']['model_s1']['det'])
    bad['windows'][wid]['pred']['model_s1']['det'][0] ^= True
    (d / 'tampered_crystal.json').write_text(json.dumps(bad))
    ok, msg = aborts(lambda: T.main(sargs + ['--crystal', str(d / 'tampered_crystal.json')]))
    c('sensitivity script stops when the main-model scores differ from crystal.json', ok and f'main_recipe_s1 {wid}' in msg, msg[-100:])
    bad = json.loads((E.OUT_DIR / 'crystal.json').read_text()); bad['windows'][wid]['refs'] = bad['windows'][wid]['refs'][:-1]
    (d / 'tampered_crystal.json').write_text(json.dumps(bad))
    ok, msg = aborts(lambda: T.main(sargs + ['--crystal', str(d / 'tampered_crystal.json')]))
    c('sensitivity script stops when the reference outlines differ', ok and 'reference outlines differ' in msg, msg[-100:])
    ok, msg = aborts(lambda: T.main([str(d / 'other_export.json')] + sargs[1:]))
    c('sensitivity script stops for another export', ok and 'was not made by this version' in msg, msg[-100:])
    c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['unit', 'refmetrics', 'refone', 'strata', 'windows'])
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('--run'); ap.add_argument('--fold', type=int)
    args = ap.parse_args()
    assert args.procs * args.threads <= 16, 'at most 16 CPU threads on the shared server'
    torch.set_num_threads(min(args.threads if args.stage == 'refone' else int(os.environ.get('OMP_NUM_THREADS', '16')), 16))
    ST.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)
    if args.stage == 'refone':
        ref_one(args.run, args.fold, args.threads)
    else:
        dict(unit=stage_unit, refmetrics=stage_refmetrics, strata=stage_strata, windows=stage_windows)[args.stage](args)


if __name__ == '__main__':
    main()
