"""Further reserve windows for the author's check of crystals (protocol amendment 25): the seeded procedure of
make_windows.py is replayed without writing anything, must reproduce the 24 windows of windows/windows.json exactly,
and is then continued with the same generator.

Continuation: one droplet from each of the five recipe tables, from samples that no earlier window of that table used
(function pick of make_windows.py, unchanged), all placed as rim windows (function place, unchanged), presented in the
random order drawn by the generator (function assign, with every kind set to rim), ids B09 to B13.
Selection and placement use only the sample table, the SEM image size and the droplet mask; no EDS map, no model output,
no annotation and no image content.

usage (project root):
  make_windows_extra.py --check                      replay only; prints whether windows.json is reproduced; writes nothing
  make_windows_extra.py --draw OUT_DIR               replay, check, then draw the five further windows into OUT_DIR
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path('.').resolve()
OLD = ROOT / 'revision/crystal_manual/windows/windows.json'
EXCLUDE = set(json.loads((ROOT / 'revision/crystal_manual/exclude.json').read_text()))
SEED, H, W, WH, WW = 20261126, 1920, 2560, 600, 800
EXTRA_PLAN = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1}
FIRST_ID = 9

rec = pd.read_csv(ROOT / 'data/organized_recipes_detailed.csv')
rows = []
for p in sorted((ROOT / 'revision/droplet_mask/masks_v2').glob('*.npz')):
    t, s, r = map(int, re.match(r'Table_(\d+)__Sample_(\d+)__(\d)_rep', p.stem).groups())
    sid = f'T{t}_S{s}_{r}_rep'
    if sid in EXCLUDE:
        continue
    q = rec[(rec.Table == t) & (rec.Sample_ID == s)].iloc[0]
    rows.append(dict(sid=sid, table=t, sample=s, rep=r, cacl2=float(q.CaCl2_mM), mgso4=float(q.MgSO4_mM), nahco3=float(q.NaHCO3_mM), mask=str(p)))
df = pd.DataFrame(rows)
rng = random.Random(SEED)


def pick(plan, used):
    """For every table: k droplets from different samples, spread over the CaCl2 x MgSO4 design levels (greedy farthest point)."""
    chosen = []
    for t, k in plan.items():
        g = df[(df.table == t) & ~df['sample'].isin(used.get(t, set()))]
        pts = {int(s): (np.log(v.cacl2.iloc[0]), np.log(v.mgso4.iloc[0])) for s, v in g.groupby('sample')}
        keys = sorted(pts)
        sel = [rng.choice(keys)]
        while len(sel) < k:
            sel.append(max((x for x in keys if x not in sel),
                           key=lambda x: (min(np.hypot(pts[x][0] - pts[y][0], pts[x][1] - pts[y][1]) for y in sel), rng.random())))
        used.setdefault(t, set()).update(sel)
        for s in sel:
            gg = g[g['sample'] == s]
            chosen.append(gg.iloc[rng.randrange(len(gg))].to_dict())
    return chosen


def place(row, kind):
    """-> (x0, y0, fraction of the window inside the droplet). Window centre drawn uniformly from a band of the mask."""
    m = np.load(row['mask'])['drop_hull'].astype(np.uint8)
    m = (cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    if kind == 'rim':
        ys, xs = np.nonzero((d >= 60) & (d <= 200))
        lo, hi = 0.40, 0.85
    else:
        ys, xs = np.nonzero(d >= min(400.0, 0.6 * float(d.max())))
        lo, hi = 0.95, 1.01
    assert len(ys), (row['sid'], kind)
    best = None
    for _ in range(2000):
        j = rng.randrange(len(ys))
        x0 = int(min(max(xs[j] - WW // 2, 0), W - WW)); y0 = int(min(max(ys[j] - WH // 2, 0), H - WH))
        f = float(m[y0:y0 + WH, x0:x0 + WW].mean())
        if lo <= f <= hi:
            return x0, y0, round(f, 3)
        miss = max(lo - f, f - hi)
        if best is None or miss < best[0]:
            best = (miss, x0, y0, round(f, 3))
    return best[1:]


def assign(chosen, prefix, nrim, first=1, out_dir=None):
    """as in make_windows.py; the crop is written only when out_dir is given"""
    kinds = ['rim'] * nrim + ['interior'] * (len(chosen) - nrim)
    rng.shuffle(kinds)
    order = list(range(len(chosen))); rng.shuffle(order)
    out = []
    for n, i in enumerate(order, first):
        row, kind = chosen[i], kinds[i]
        x0, y0, f = place(row, kind)
        wid = f'{prefix}{n:02d}'
        e = dict(id=wid, sid=row['sid'], table=row['table'], sample=row['sample'], rep=row['rep'], kind=kind, x0=x0, y0=y0,
                 w=WW, h=WH, inside_mask=f, nahco3=row['nahco3'], cacl2=row['cacl2'], mgso4=row['mgso4'])
        if out_dir is not None:
            sem = cv2.imread(str(ROOT / f"data/Table_{row['table']}/Sample_{row['sample']}/{row['rep']}_rep/sem.jpg"), 0)
            assert sem.shape == (H, W), (row['sid'], sem.shape)
            f_png = out_dir / 'png' / f'{wid}.png'
            cv2.imwrite(str(f_png), sem[y0:y0 + WH, x0:x0 + WW])
            e['png_sha256'] = hashlib.sha256(f_png.read_bytes()).hexdigest()
        out.append(e)
    return out


# ---- replay of make_windows.py (nothing is written)
used = {}
main = pick({1: 4, 2: 3, 3: 3, 4: 3, 5: 3}, used)
reserve = pick({1: 2, 2: 2, 3: 2, 4: 1, 5: 1}, used)
m_w = assign(main, 'A', 8)
r_w = assign(reserve, 'B', 4)
again = sorted(rng.sample([w['id'] for w in m_w if w['kind'] == 'rim'], 2) + rng.sample([w['id'] for w in m_w if w['kind'] == 'interior'], 2))
rng.shuffle(again)
old = json.loads(OLD.read_text())
same = (old['seed'] == SEED and old['main'] == json.loads(json.dumps(m_w)) and old['reserve'] == json.loads(json.dumps(r_w))
        and old['repeat'] == again and old['excluded'] == sorted(EXCLUDE))
print('windows.json sha256', hashlib.sha256(OLD.read_bytes()).hexdigest())
print('replay reproduces windows.json (16 main, 8 reserve, repeat list, exclusions):', same)
if not same:
    sys.exit('ABORT: the replay differs from windows.json; nothing was drawn')
if sys.argv[1:2] == ['--check']:
    print('samples used so far per table:', {t: len(v) for t, v in sorted(used.items())})
    sys.exit(0)
assert sys.argv[1:2] == ['--draw'] and len(sys.argv) == 3, __doc__
OUT = Path(sys.argv[2])
assert not OUT.exists(), 'the further windows were drawn already'
(OUT / 'png').mkdir(parents=True)
extra = pick(EXTRA_PLAN, used)
x_w = assign(extra, 'B', len(extra), FIRST_ID, OUT)
(OUT / 'windows_extra.json').write_text(json.dumps(dict(
    seed=SEED, continues='revision/crystal_manual/windows/windows.json', windows_json_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), native_shape=[H, W], plan=EXTRA_PLAN, reserve=x_w), indent=1))
print('further windows', len(x_w))
for w in x_w:
    print(w['id'], w['kind'], w['x0'], w['y0'], w['inside_mask'], w['png_sha256'])
