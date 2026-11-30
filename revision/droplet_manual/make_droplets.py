"""D7: droplets for the author's blank tracing of the droplet outline (protocol revision 7).
Random with a fixed seed, 10 distinct recipes per table, presented round-robin over the five tables so that any
prefix that is a multiple of five is balanced. Uses the sample folders and SEM images only.
usage (project root): make_droplets.py OUT_DIR"""
import json, random, re, sys
from pathlib import Path
import cv2
ROOT = Path('.').resolve(); OUT = Path(sys.argv[1]); (OUT / 'jpg').mkdir(parents=True, exist_ok=True)
assert not (OUT / 'droplets.json').exists(), 'already drawn; delete the folder by hand to redraw'
SEED, PER_TABLE, SCALE = 20261128, 10, 0.5
rng = random.Random(SEED)
rows = []
for p in sorted((ROOT / 'revision/droplet_mask/masks_v2').glob('*.npz')):
    t, s, r = map(int, re.match(r'Table_(\d+)__Sample_(\d+)__(\d)_rep', p.stem).groups())
    rows.append((t, s, r))
picked = {}
for t in sorted({r[0] for r in rows}):
    samples = sorted({r[1] for r in rows if r[0] == t})
    chosen = rng.sample(samples, PER_TABLE)
    picked[t] = [(t, s, rng.choice(sorted(r[2] for r in rows if r[:2] == (t, s)))) for s in chosen]
order = []
for k in range(PER_TABLE):
    block = [picked[t][k] for t in sorted(picked)]
    rng.shuffle(block); order += block
out = []
for n, (t, s, r) in enumerate(order, 1):
    sem = cv2.imread(str(ROOT / f'data/Table_{t}/Sample_{s}/{r}_rep/sem.jpg'), 0)
    assert sem is not None and sem.shape == (1920, 2560), (t, s, r)
    small = cv2.resize(sem, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / 'jpg' / f'D{n:02d}.jpg'), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    out.append(dict(id=f'D{n:02d}', sid=f'T{t}_S{s}_{r}_rep', table=t, sample=s, rep=r))
(OUT / 'droplets.json').write_text(json.dumps(dict(seed=SEED, native_shape=[1920, 2560], scale=SCALE, droplets=out), indent=1))
print(len(out), 'droplets; first 20 per table:', {t: sum(d['table'] == t for d in out[:20]) for t in range(1, 6)}, small.shape)
