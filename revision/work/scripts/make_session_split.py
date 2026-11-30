#!/usr/bin/env python
"""Session-held-out 5-fold split (droplet keys (Table, Sample, replicate)).

NaHCO3 is set per Table and every Table was imaged in its own few SEM sessions (days; detector BEC or SEI),
so recipe-grouped CV lets a model read NaHCO3 from session appearance. Here each fold holds out whole imaging
days. Every held-out day's Table also appears on other (training) days, so its NaHCO3 level is learnable,
but not from the same session. Recipes of test droplets are removed from training as well (no recipe leakage).
Fold 4 (Table 3 imaged in BEC mode) has Table 3 only in SEI mode for training: a cross-detector test.
"""
from pathlib import Path
import os
import csv, json, random
from collections import defaultdict
META = str(Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv')
TEST_DAYS = [['2021-08-14'], ['2021-08-17', '2021-08-20'], ['2021-08-21'], ['2021-08-22'], ['2021-08-27', '2021-08-28']]
rows = list(csv.DictReader(open(META)))
key = lambda r: (int(r['table']), int(r['sample']), int(r['replicate']))
folds = []
for k, days in enumerate(TEST_DAYS):
    test = [key(r) for r in rows if r['sem_date'] in days]
    trec = {t[:2] for t in test}
    rest = [key(r) for r in rows if r['sem_date'] not in days and key(r)[:2] not in trec]
    recs = sorted({t[:2] for t in rest}); rng = random.Random(2026 + k); rng.shuffle(recs)
    vrec = set(recs[:max(1, len(recs) // 10)])
    val = [t for t in rest if t[:2] in vrec]; train = [t for t in rest if t[:2] not in vrec]
    folds.append(dict(test_days=days, train=sorted(train), val=sorted(val), test=sorted(test)))
    print(k, days, 'train', len(train), 'val', len(val), 'test', len(test), 'dropped', len(rows) - len(train) - len(val) - len(test))
json.dump({'kind': 'session', 'folds': [{k: [list(x) for x in v] if k != 'test_days' else v for k, v in f.items()} for f in folds]},
          open('data/splits/session5.json', 'w'), indent=0)
