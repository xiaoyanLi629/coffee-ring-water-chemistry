"""Dataset for the end-to-end model (448x448, SEM frame).

Wraps CoffeeRingDataset (registered EDS, crystal seeds lab448 from crystal_ds3) without its own augmentation
and applies rot90 / flips jointly to every spatial tensor here, plus a mild SEM brightness/contrast jitter.
Extra targets come from scripts/e2e_targets.py.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.dataset import CoffeeRingDataset

CACHE = Path('/root/autodl-tmp/coffee_cache')


class E2EDataset(Dataset):
    def __init__(self, root, keys, augment, eds_align, crystal_dir=CACHE / 'crystal_ds3', target_dir=CACHE / 'e2e_targets', size=448, drop_key='drop'):
        self.base = CoffeeRingDataset(root, keys, (size, size), augment=False, eds_align=eds_align, crystal_dir=str(crystal_dir))
        self.augment = augment
        self.tdir = Path(target_dir); self.drop_key = drop_key

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        s = self.base.samples[i]
        name = f"Table_{s['recipe'][0]}__Sample_{s['recipe'][1]}__{s['rep']}"
        z = np.load(self.tdir / f'{name}.npz')
        drop = torch.from_numpy(z[self.drop_key].astype(np.float32))
        salt = torch.from_numpy(z['salt'].astype(np.float32) / 255.0)
        phase = torch.from_numpy(z['phase'].astype(np.int64))
        sem, eds, inst = it['sem'], it['eds'], it['inst']
        if self.augment:
            k = np.random.randint(4); fl = np.random.rand() < 0.5
            def g(x):
                x = torch.rot90(x, k, (-2, -1))
                return torch.flip(x, (-1,)) if fl else x
            sem, eds, inst, drop, salt, phase = (g(x) for x in (sem, eds, inst, drop, salt, phase))
            sem = sem * float(np.random.uniform(0.85, 1.15)) + float(np.random.uniform(-0.15, 0.15))
        from scipy import ndimage as ndi
        ref, _ = ndi.label(((salt > 0.5) & (drop > 0)).numpy())
        sz = np.bincount(ref.ravel()); ref[np.isin(ref, np.where(sz < 3)[0])] = 0
        return dict(ref=torch.from_numpy(ref.astype(np.int64)), sem=sem.contiguous(), eds=eds.contiguous(), inst=inst.contiguous(), drop=drop.contiguous(),
                    salt=salt.contiguous(), phase=phase.contiguous(), conc=it['conc'], sample_id=it['sample_id'])


def collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else v
    return out
