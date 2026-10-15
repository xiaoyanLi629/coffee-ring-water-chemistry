import pandas as pd

from data.splits import make_cv_splits


def test_folds_cover_all_recipes_without_leakage():
    df = pd.DataFrame([dict(Table=t, Sample_ID=s) for t in range(1, 6) for s in range(1, 26)])
    sp = make_cv_splits(df, n_folds=5, n_val=15, seed=2026)
    tests = [set(map(tuple, f['test'])) for f in sp['folds']]
    all_keys = set(map(tuple, df[['Table', 'Sample_ID']].values.tolist()))
    assert sum(len(t) for t in tests) == 125
    assert set.union(*tests) == all_keys
    for f in sp['folds']:
        tr, va, te = (set(map(tuple, f[k])) for k in ('train', 'val', 'test'))
        assert not (tr & te) and not (va & te) and not (tr & va)
        assert len(va) == 15 and len(tr) == 85 and len(te) == 25
        assert all(sum(1 for k in te if k[0] == t) == 5 for t in range(1, 6))


def test_splits_are_deterministic():
    df = pd.DataFrame([dict(Table=t, Sample_ID=s) for t in range(1, 6) for s in range(1, 26)])
    assert make_cv_splits(df) == make_cv_splits(df)
