"""Random SEM-only windows for the manual crystal reference (protocol D11/D12).

Selection and placement use only the sample table, the SEM image and the approved droplet mask (revision/droplet_mask/masks_v2);
no EDS map, no model output, no earlier crystal annotation. Droplets of the earlier (AI-assisted) crystal tool are excluded.
16 main windows (8 rim, 8 interior), 8 reserve windows (4 + 4, used only if the main set has fewer than 60 crystals >= 40 px),
and 4 of the main windows (2 + 2) drawn again in a second round at least 3 days later.
usage (project root):  make_windows.py OUT_DIR EXCLUDE.json
"""
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path('.').resolve()
OUT = Path(sys.argv[1]); (OUT / 'png').mkdir(parents=True, exist_ok=True)
EXCLUDE = set(json.loads(Path(sys.argv[2]).read_text()))
SEED, H, W, WH, WW = 20261126, 1920, 2560, 600, 800
assert not (OUT / 'windows.json').exists(), 'windows were drawn already; delete the folder by hand to redraw'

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


used = {}
main = pick({1: 4, 2: 3, 3: 3, 4: 3, 5: 3}, used)
reserve = pick({1: 2, 2: 2, 3: 2, 4: 1, 5: 1}, used)


def assign(chosen, prefix, nrim):
    kinds = ['rim'] * nrim + ['interior'] * (len(chosen) - nrim)
    rng.shuffle(kinds)
    order = list(range(len(chosen))); rng.shuffle(order)                 # presentation order is random, not by table
    out = []
    for n, i in enumerate(order, 1):
        row, kind = chosen[i], kinds[i]
        x0, y0, f = place(row, kind)
        wid = f'{prefix}{n:02d}'
        sem = cv2.imread(str(ROOT / f"data/Table_{row['table']}/Sample_{row['sample']}/{row['rep']}_rep/sem.jpg"), 0)
        assert sem.shape == (H, W), (row['sid'], sem.shape)
        cv2.imwrite(str(OUT / 'png' / f'{wid}.png'), sem[y0:y0 + WH, x0:x0 + WW])
        out.append(dict(id=wid, sid=row['sid'], table=row['table'], sample=row['sample'], rep=row['rep'], kind=kind, x0=x0, y0=y0,
                        w=WW, h=WH, inside_mask=f, nahco3=row['nahco3'], cacl2=row['cacl2'], mgso4=row['mgso4']))
    return out


m_w = assign(main, 'A', 8)
r_w = assign(reserve, 'B', 4)
again = sorted(rng.sample([w['id'] for w in m_w if w['kind'] == 'rim'], 2) + rng.sample([w['id'] for w in m_w if w['kind'] == 'interior'], 2))
rng.shuffle(again)
(OUT / 'windows.json').write_text(json.dumps(dict(seed=SEED, native_shape=[H, W], excluded=sorted(EXCLUDE), main=m_w, reserve=r_w, repeat=again), indent=1))
print('main', len(m_w), 'reserve', len(r_w), 'repeat', again)
for w in m_w + r_w:
    print(w['id'], w['sid'], w['kind'], w['x0'], w['y0'], w['inside_mask'])
