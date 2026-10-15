"""Recipe-grouped 5-fold cross-validation splits.

Each fold holds 25 test recipes (5 per Table, stratified), 15 validation
recipes and 85 training recipes. Replicates of a recipe never cross splits.
The split file is generated once and read by every model.
"""
import json
import random
from pathlib import Path

from torch.utils.data import DataLoader

from .dataset import CoffeeRingDataset, load_recipes, collate


def make_cv_splits(df, n_folds=5, n_val=15, seed=2026):
    rng = random.Random(seed)
    tables = sorted(int(t) for t in df['Table'].unique())
    per_table = {t: [(t, int(s)) for s in sorted(df[df['Table'] == t]['Sample_ID'])] for t in tables}
    folds_test = [[] for _ in range(n_folds)]
    for t in tables:
        keys = per_table[t][:]
        rng.shuffle(keys)
        for i, k in enumerate(keys):
            folds_test[i % n_folds].append(k)
    all_keys = [k for t in tables for k in per_table[t]]
    folds = []
    for k in range(n_folds):
        test = sorted(folds_test[k])
        test_set = set(test)
        rest = [x for x in all_keys if x not in test_set]
        rng2 = random.Random(seed * 100 + k)
        rng2.shuffle(rest)
        val, train = sorted(rest[:n_val]), sorted(rest[n_val:])
        folds.append({'train': [list(x) for x in train],
                      'val': [list(x) for x in val],
                      'test': [list(x) for x in test]})
    return {'seed': seed, 'n_folds': n_folds, 'n_val': n_val, 'folds': folds}


def write_splits(root_dir, out_path, **kw):
    sp = make_cv_splits(load_recipes(root_dir), **kw)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(sp, indent=1))
    return sp


def load_split(path, fold):
    f = json.loads(Path(path).read_text())['folds'][fold]
    return ([tuple(x) for x in f['train']],
            [tuple(x) for x in f['val']],
            [tuple(x) for x in f['test']])


def build_datasets(root, split_path, fold, image_size=(224, 224), load_phone=False,
                   crop=0, aug_extra='none', target_smooth=0.0, target_npz=None, sem_destripe=0, sem_streak_p=0.0, eds_align=None, **extra):
    tr, va, te = load_split(split_path, fold)
    kw = dict(load_phone=load_phone, sem_destripe=sem_destripe, eds_align=eds_align, **extra)
    return (CoffeeRingDataset(root, tr, image_size, augment=True, crop=crop, aug_extra=aug_extra,
                              target_smooth=target_smooth, target_npz=target_npz, sem_streak_p=sem_streak_p, **kw),
            CoffeeRingDataset(root, va, image_size, augment=False, **kw),
            CoffeeRingDataset(root, te, image_size, augment=False, **kw))


def build_loaders(root, split_path, fold, batch_size=32, image_size=(224, 224),
                  num_workers=8, load_phone=False, crop=0, aug_extra='none', target_smooth=0.0, target_npz=None,
                  sem_destripe=0, sem_streak_p=0.0, eds_align=None, **extra):
    tr, va, te = build_datasets(root, split_path, fold, image_size, load_phone,
                                crop=crop, aug_extra=aug_extra, target_smooth=target_smooth, target_npz=target_npz,
                                sem_destripe=sem_destripe, sem_streak_p=sem_streak_p, eds_align=eds_align, **extra)

    def mk(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                          pin_memory=True, collate_fn=collate, drop_last=shuffle,
                          persistent_workers=num_workers > 0)

    return mk(tr, True), mk(va, False), mk(te, False)
