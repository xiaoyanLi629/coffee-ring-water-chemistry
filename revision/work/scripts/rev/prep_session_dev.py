#!/usr/bin/env python
"""Day-held-out DEVELOPMENT split (revision protocol, section 2): cache/splits/session_dev5.json.

Five folds, each with one imaging day as the development evaluation day (stored under 'test'):
2021-08-15, 08-16, 08-19, 08-23, 08-24. None of them is a formal test day of data/splits/session5.json.
All droplets of every recipe that has a droplet on the evaluation day are removed from train and val; about one tenth
of the remaining training recipes form the epoch-selection validation set (same rule and seed 2026 + fold as
scripts/make_session_split.py, which made session5.json). Same keys as session5.json; droplet keys are
(Table, Sample, replicate).
usage (project root):  python scripts/rev/prep_session_dev.py
"""
import os
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
META = str(Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv')
DEV_DAYS = [['2021-08-15'], ['2021-08-16'], ['2021-08-19'], ['2021-08-23'], ['2021-08-24']]
OUT = ROOT / 'cache/splits/session_dev5.json'


def main():
    rows = list(csv.DictReader(open(META)))
    key = lambda r: (int(r['table']), int(r['sample']), int(r['replicate']))
    day = {key(r): r['sem_date'] for r in rows}
    assert len(day) == len(rows) == 625, (len(day), len(rows))
    for t, s, k in day:
        assert (ROOT / f'data/Table_{t}/Sample_{s}/{k}_rep/sem.jpg').exists(), (t, s, k)
    tables = sorted({t for t, _, _ in day})
    # the metadata must be the one session5.json was made from, and no development day may be a formal test day
    formal = json.loads((ROOT / 'data/splits/session5.json').read_text())['folds']
    for f in formal:
        assert {tuple(x) for x in f['test']} == {k for k in day if day[k] in f['test_days']}, f['test_days']
    assert not {d for f in formal for d in f['test_days']} & {d for ds in DEV_DAYS for d in ds}

    folds = []
    for k, days in enumerate(DEV_DAYS):
        test = [t for t in day if day[t] in days]
        trec = {t[:2] for t in test}
        rest = [t for t in day if day[t] not in days and t[:2] not in trec]
        recs = sorted({t[:2] for t in rest}); rng = random.Random(2026 + k); rng.shuffle(recs)
        vrec = set(recs[:max(1, len(recs) // 10)])
        val = [t for t in rest if t[:2] in vrec]; train = [t for t in rest if t[:2] not in vrec]
        # leakage checks
        for a, b in ((train, test), (val, test), (train, val)):
            assert not {x[:2] for x in a} & {x[:2] for x in b}, 'recipe shared between splits'
        assert not any(day[t] in days for t in train + val), 'evaluation day used for training or validation'
        cnt = {n: Counter(t[0] for t in v) for n, v in (('train', train), ('val', val), ('test', test))}
        assert all(cnt['train'][t] > 0 for t in tables), f'fold {k}: a table is missing from training {cnt["train"]}'
        dropped = len(day) - len(train) - len(val) - len(test)
        print(f'fold {k} {days[0]}: train {len(train)} val {len(val)} test {len(test)} dropped {dropped} | recipes train '
              f'{len({t[:2] for t in train})} val {len(vrec)} test {len(trec)}')
        for n in ('train', 'val', 'test'):
            print(f'    {n:5s} droplets per table ' + ' '.join(f'T{t}:{cnt[n][t]}' for t in tables))
        for t in sorted(cnt['test']):
            other = sorted({day[x] for x in train if x[0] == t})
            print(f'    evaluated table T{t}: also trained from days {other}')
        folds.append(dict(test_days=days, train=sorted(train), val=sorted(val), test=sorted(test)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({'kind': 'session', 'folds': [{a: [list(x) for x in v] if a != 'test_days' else v for a, v in f.items()}
                                                    for f in folds]}, indent=0)
    OUT.write_text(text)
    print('wrote', OUT, 'md5', hashlib.md5(text.encode()).hexdigest())


if __name__ == '__main__':
    main()
