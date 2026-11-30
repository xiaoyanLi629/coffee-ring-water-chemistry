"""Dataset for the end-to-end model (448x448 or 896x896, SEM frame).

Wraps CoffeeRingDataset (registered EDS, crystal seeds lab448 from crystal_ds3) without its own augmentation
and applies rot90 / flips jointly to every spatial tensor here, plus a mild SEM brightness/contrast jitter
(photo_aug=True: the stronger common/photo_aug.py instead of the jitter; training only, SEM only).
Extra targets come from the corrected-droplet-mask cache revision/droplet_mask/e2e_targets_v2 (made by
droplet_mask/make_targets.py, same format as scripts/e2e_targets.py). Targets stored at 448 are resized to `size`
with nearest neighbour, so at 896 they are the 448 targets pixel-doubled and the reference crystals are the same
(smallest reference hot spot: 3 px in 448-px units).
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from common.photo_aug import photo_aug as photometric
from data.dataset import CoffeeRingDataset

CACHE = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache')
TARGETS = Path(__file__).resolve().parents[2].parent / 'droplet_mask/e2e_targets_v2'     # <revision>/droplet_mask/...


def _resize(x, size):
    """(H, W) target -> (size, size), nearest neighbour, same dtype."""
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    return F.interpolate(x[None, None].float(), size=(size, size), mode='nearest')[0, 0].to(x.dtype)


class E2EDataset(Dataset):
    def __init__(self, root, keys, augment, eds_align, crystal_dir=CACHE / 'crystal_ds3', target_dir=TARGETS, size=448, drop_key='drop', photo_aug=False):
        self.base = CoffeeRingDataset(root, keys, (size, size), augment=False, eds_align=eds_align, crystal_dir=str(crystal_dir))
        self.augment = augment
        self.tdir = Path(target_dir); self.drop_key = drop_key
        self.size, self.photo_aug = int(size), bool(photo_aug)
        self.min_ref = 3 * max(1, self.size // 448) ** 2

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
        drop, salt, phase = (_resize(x, self.size) for x in (drop, salt, phase))
        sem, eds, inst = it['sem'], it['eds'], it['inst']
        if self.augment:
            k = np.random.randint(4); fl = np.random.rand() < 0.5
            def g(x):
                x = torch.rot90(x, k, (-2, -1))
                return torch.flip(x, (-1,)) if fl else x
            sem, eds, inst, drop, salt, phase = (g(x) for x in (sem, eds, inst, drop, salt, phase))
            if self.photo_aug:
                sem = photometric(sem)
            else:
                sem = sem * float(np.random.uniform(0.85, 1.15)) + float(np.random.uniform(-0.15, 0.15))
        from scipy import ndimage as ndi
        ref, _ = ndi.label(((salt > 0.5) & (drop > 0)).numpy())
        sz = np.bincount(ref.ravel()); ref[np.isin(ref, np.where(sz < self.min_ref)[0])] = 0
        return dict(ref=torch.from_numpy(ref.astype(np.int64)), sem=sem.contiguous(), eds=eds.contiguous(), inst=inst.contiguous(), drop=drop.contiguous(),
                    salt=salt.contiguous(), phase=phase.contiguous(), conc=it['conc'], sample_id=it['sample_id'])


def collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else v
    return out
