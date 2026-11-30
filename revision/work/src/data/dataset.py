"""Bug-fixed dataset for the coffee-ring SEM / EDS / concentration data.

Fixes relative to the legacy `utils/combined_data_loader.py`:
  1. SEM image and the 7-channel EDS target share ONE geometric augmentation
     (resize, rot90, flips), so they stay pixel-aligned during training.
     Photometric augmentation and ImageNet normalisation apply to SEM only.
  2. The concentration vector follows ELEMENTS order (C, Ca, Cl, Mg, Na, O, S).
     The legacy loader emitted C, Na, Ca, O, S, Mg, Cl.
  3. The dataset is built from an explicit list of recipe keys so that
     recipe-grouped cross-validation is the only way to split.
"""
from pathlib import Path
import os
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from .constants import ELEMENTS, IMAGENET_MEAN, IMAGENET_STD

# Speed only, results are unchanged: every DataLoader worker would otherwise start one OpenCV thread per
# CPU of the container (22 to 88 on the training machines), and with several jobs on one machine they
# spend their time competing for the CPU. Added 2026-11-26 during the development runs.
cv2.setNumThreads(0)

RecipeKey = Tuple[int, int]


def concentrations_from_recipe(row) -> List[float]:
    """Elemental concentrations (mM) in ELEMENTS order from a recipe row."""
    na = float(row['NaHCO3_mM'])
    mgcl = float(row['MgCl2_mM'])
    mgso = float(row['MgSO4_mM'])
    cacl = float(row['CaCl2_mM'])
    conc = {
        'C': na,
        'Ca': cacl,
        'Cl': 2 * mgcl + 2 * cacl,
        'Mg': mgcl + mgso,
        'Na': na,
        'O': 3 * na + 4 * mgso,
        'S': mgso,
    }
    return [conc[e] for e in ELEMENTS]


def load_recipes(root_dir) -> pd.DataFrame:
    root = Path(root_dir)
    for name in ('organized_recipes_detailed.csv', 'recipe.csv'):
        if (root / name).exists():
            return pd.read_csv(root / name)
    raise FileNotFoundError(f'no recipe csv in {root}')


def _load_rgb(path) -> np.ndarray:
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class CoffeeRingDataset(Dataset):
    """One item = one replicate (SEM image, 7 EDS maps, 7 concentrations)."""

    def __init__(self, root_dir, recipe_keys: Sequence[RecipeKey],
                 image_size=(224, 224), augment: bool = False, load_phone: bool = False,
                 crop: int = 0, aug_extra: str = 'none', target_smooth: float = 0.0,
                 target_npz: str = None, sem_destripe: int = 0, sem_streak_p: float = 0.0,
                 eds_align: str = None, crystal_dir: str = None, crystal_extra: str = 'none',
                 crystal_phase_dir: str = None):
        """crop          : training only; random crop of this size after resizing to image_size
                        (e.g. image_size=448, crop=224 trains on native-resolution patches).
        aug_extra     : 'none' | 'elastic' (training only): random rotation of any angle + isotropic
                        scale + smooth elastic displacement, applied jointly to SEM and EDS.
        target_smooth : training only; Gaussian sigma (px) applied to the EDS target.
        target_npz    : training only; npz with 'eds' (N,7,H,W) and 'sample_ids' replacing the EDS target
                        (e.g. crystal-instance-averaged maps from scripts/crystal_controls.py)."""
        self.root = Path(root_dir)
        self.image_size = tuple(int(v) for v in image_size)
        self.augment = augment
        self.load_phone = load_phone
        self.crop = int(crop)
        assert aug_extra in ('none', 'elastic'), aug_extra
        self.aug_extra = aug_extra
        self.target_smooth = float(target_smooth)
        self.target_npz = target_npz
        self.eds_align = None                    # json from scripts/register_eds.py: warp EDS into the SEM frame
        if eds_align:
            import json as _json
            reg = _json.loads(Path(eds_align).read_text())
            self.eds_align = {r['rep']: r['use'] for r in reg['droplets']}
            import hashlib as _hl
            self._align_tag = 'reg_' + _hl.md5(_json.dumps(self.eds_align, sort_keys=True).encode()).hexdigest()[:10]
        # crystal instances (scripts/crystal_dataset.py lab448, SEM frame): ids for crystal-level losses/metrics,
        # optional extra input channels: 'mask' = crystal mask + boundary, 'mask_phase' = + phase probabilities
        self.crystal_dir = crystal_dir
        assert crystal_extra in ('none', 'mask', 'mask_phase'), crystal_extra
        self.crystal_extra = crystal_extra
        self.crystal_phase_dir = crystal_phase_dir
        self.sem_streak_p = float(sem_streak_p)  # training: prob. of painting synthetic charging streaks on SEM only
        self.sem_destripe = int(sem_destripe)   # vertical median window (px) against horizontal charging streaks; 0 = off
        self._tnpz = None
        df = load_recipes(self.root)
        # keys are (Table, Sample) for whole recipes, or (Table, Sample, replicate) for single droplets (session splits)
        keys = [tuple(int(v) for v in k) for k in recipe_keys]
        keyset = set(k[:2] for k in keys); whole = set(k for k in keys if len(k) == 2)
        repsel = {}
        for k in keys:
            if len(k) == 3: repsel.setdefault(k[:2], set()).add(k[2])
        self.samples: List[Dict] = []
        for _, row in df.iterrows():
            key = (int(row['Table']), int(row['Sample_ID']))
            if key not in keyset:
                continue
            sdir = self.root / f'Table_{key[0]}' / f'Sample_{key[1]}'
            if not sdir.exists():
                continue
            reps = sorted(d for d in sdir.iterdir() if d.is_dir() and d.name.endswith('_rep'))
            if key not in whole:
                reps = [r for r in reps if int(r.name.split('_')[0]) in repsel[key]]
            for rep in reps:
                paths = {e: rep / f'{e}.jpeg' for e in ELEMENTS}
                if not (rep / 'sem.jpg').exists() or not all(p.exists() for p in paths.values()):
                    continue
                self.samples.append(dict(recipe=key, rep=rep.name, sem=rep / 'sem.jpg',
                                         phone=rep / 'image.jpg', eds=paths,
                                         conc=concentrations_from_recipe(row)))
        if not self.samples:
            raise ValueError(f'no samples under {self.root} for {len(keyset)} recipe keys')

        geo = []
        if augment:
            geo = [A.RandomRotate90(p=0.5), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]
        # Shapes are equalised by the explicit cv2 resize below, so shape checking is off.
        self.geo = A.Compose(geo, additional_targets={'eds': 'image'}, is_check_shapes=False)
        photo = [A.RandomBrightnessContrast(p=0.3), A.GaussianBlur(blur_limit=3, p=0.2)] if augment else []
        self.sem_post = A.Compose(photo + [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
        self.phone_post = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def recipes(self) -> List[RecipeKey]:
        return [s['recipe'] for s in self.samples]

    def _resize(self, img: np.ndarray) -> np.ndarray:
        W, H = self.image_size[1], self.image_size[0]
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

    def _eds_stack(self, paths, align=None) -> np.ndarray:
        """align: dict(s, tx, ty) with x_sem = s*x_eds + t on the 758x1010 EDS grid -> resample into the SEM frame."""
        maps = []
        for e in ELEMENTS:
            g = cv2.cvtColor(_load_rgb(paths[e]), cv2.COLOR_RGB2GRAY)
            if align is not None:
                g = cv2.resize(g, (1010, 758), interpolation=cv2.INTER_AREA)
                M = np.float32([[align['s'], 0, align['tx']], [0, align['s'], align['ty']]])
                g = cv2.warpAffine(g, M, (1010, 758), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            g = self._resize(g)
            g = np.where(g < 5, 0, g).astype(np.float32) / 255.0
            maps.append(g)
        return np.stack(maps, -1)  # (H, W, 7)

    @staticmethod
    def _paint_streaks(sem: np.ndarray) -> np.ndarray:
        """Synthetic SEM charging artefacts: horizontal dark/bright tails that start at a random point and
        decay to the right. Applied to the SEM only, so the model learns they carry no composition signal."""
        H, W = sem.shape[:2]
        k = H / 224.0
        xs = np.arange(W, dtype=np.float32)
        gain = np.ones((H, W), np.float32)
        dots = np.zeros((H, W), np.float32)
        for _ in range(np.random.randint(3, 16)):
            y = np.random.randint(0, H)
            th = max(1, int(round(np.random.uniform(2, 7) * k)))
            x0 = np.random.randint(0, W)
            tau = np.random.uniform(0.05, 0.4) * W
            amp = np.random.uniform(-0.85, 0.35)
            prof = np.where(xs >= x0, np.exp(-(xs - x0) / tau), 0.0).astype(np.float32)
            y0, y1 = max(0, y - th), min(H, y + th + 1)
            gain[y0:y1] *= (1 + amp * prof)[None, :]
            if np.random.rand() < 0.5:                       # bright particle at the streak origin
                cv2.circle(dots, (int(x0), int(y)), max(1, int(round(np.random.uniform(1, 2.5) * k))), 1.0, -1)
        gain = cv2.GaussianBlur(gain, (0, 0), 0.8 * k)
        dots = cv2.GaussianBlur(dots, (0, 0), 0.6 * k)
        f = sem.astype(np.float32) * gain[..., None]
        f = f * (1 - dots[..., None]) + 255 * dots[..., None]
        return np.clip(f, 0, 255).astype(np.uint8)

    def _elastic_affine(self, sem: np.ndarray, eds: np.ndarray):
        """Joint random rotation (any angle) + scale + elastic displacement of SEM (uint8 HxWx3) and EDS (HxWx7)."""
        H, W = sem.shape[:2]
        ang = np.random.uniform(-180, 180)
        sc = np.random.uniform(0.85, 1.15)
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, sc)
        gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
        ones = np.ones_like(gx)
        # inverse map: for every output pixel, where to sample in the input
        Minv = cv2.invertAffineTransform(M)
        mx = Minv[0, 0] * gx + Minv[0, 1] * gy + Minv[0, 2] * ones
        my = Minv[1, 0] * gx + Minv[1, 1] * gy + Minv[1, 2] * ones
        if np.random.rand() < 0.7:
            sigma = np.random.uniform(8, 16)
            amp = np.random.uniform(2, 8) * (H / 224.0)
            for d in (mx, my):
                f = cv2.GaussianBlur(np.random.uniform(-1, 1, (H, W)).astype(np.float32), (0, 0), sigma)
                f /= (np.abs(f).max() + 1e-6)
                d += amp * f
        mx, my = mx.astype(np.float32), my.astype(np.float32)
        sem_o = cv2.remap(sem, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        eds_o = np.stack([cv2.remap(eds[..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                          for c in range(eds.shape[-1])], -1)
        return sem_o, eds_o

    def _load_resized(self, s):
        """Resized SEM (uint8 HxWx3) and EDS (float32 HxWx7). Cached on disk under $COFFEE_PRECACHE
        (default $COFFEE_CACHE/pre, i.e. <repository>/cache/pre, if that directory exists) — decoding the
        1920x2560 SEM JPEG dominates the data-loading time otherwise."""
        root = os.environ.get('COFFEE_PRECACHE', str(Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache') / 'pre'))
        sid = f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}"
        sub = f'{self.image_size[0]}x{self.image_size[1]}' + (f'_{self._align_tag}' if self.eds_align else '')
        f = Path(root) / sub / f'{sid}.npz' if os.path.isdir(root) else None
        if f is not None and f.exists():
            z = np.load(f)
            return z['sem'], z['eds'].astype(np.float32)
        sem = self._resize(_load_rgb(s['sem']))
        align = None
        if self.eds_align is not None:
            align = self.eds_align[str(Path(s['sem']).parent.relative_to(self.root))]
        eds = self._eds_stack(s['eds'], align)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.stem + f'.{os.getpid()}.tmp.npz')
            np.savez(tmp, sem=sem, eds=eds.astype(np.float16))
            os.replace(tmp, f)
        return sem, eds

    def _crystal_channels(self, s, hw):
        name = f"Table_{s['recipe'][0]}__Sample_{s['recipe'][1]}__{s['rep']}"
        z = np.load(Path(self.crystal_dir) / f'{name}.npz')
        lab = z['lab448']
        if lab.shape != tuple(hw):
            lab = cv2.resize(lab.astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        ex = []
        if self.crystal_extra in ('mask', 'mask_phase'):
            from skimage.segmentation import find_boundaries
            ex += [(lab > 0).astype(np.float32), find_boundaries(lab, mode='inner').astype(np.float32)]
        if self.crystal_extra == 'mask_phase':
            p = np.load(Path(self.crystal_phase_dir) / f'{name}.npz')['probs']
            n = int(max(lab.max(), z['ids'].max() if len(z['ids']) else 0)) + 1
            lut = np.zeros((n, p.shape[1]), np.float32); lut[z['ids']] = p
            ph = lut[lab]
            ex += [ph[..., k] for k in range(p.shape[1])]
        return lab, (np.stack(ex, -1) if ex else None)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        sem, eds = self._load_resized(s)
        if self.augment and self.sem_streak_p > 0 and np.random.rand() < self.sem_streak_p:
            sem = self._paint_streaks(sem)
        if self.sem_destripe > 1:
            from scipy.ndimage import median_filter
            sem = median_filter(sem, size=(self.sem_destripe, 1, 1), mode='reflect')
        if self.augment and self.target_npz:
            if self._tnpz is None:
                z = np.load(self.target_npz)
                self._tnpz = (z['eds'], {str(k): i for i, k in enumerate(z['sample_ids'])})
            j = self._tnpz[1][f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}"]
            eds = np.ascontiguousarray(self._tnpz[0][j].astype(np.float32).transpose(1, 2, 0))
            if eds.shape[:2] != sem.shape[:2]:
                eds = cv2.resize(eds, (sem.shape[1], sem.shape[0]), interpolation=cv2.INTER_AREA)
        if self.augment and self.target_smooth > 0:
            eds = cv2.GaussianBlur(eds, (0, 0), self.target_smooth)
        if self.augment and self.aug_extra == 'elastic':
            sem, eds = self._elastic_affine(sem, eds)
        if self.augment and self.crop > 0:
            H, W = sem.shape[:2]
            y0 = np.random.randint(0, H - self.crop + 1)
            x0 = np.random.randint(0, W - self.crop + 1)
            sem = sem[y0:y0 + self.crop, x0:x0 + self.crop]
            eds = eds[y0:y0 + self.crop, x0:x0 + self.crop]
        nE = eds.shape[-1]
        if self.crystal_dir is not None:
            assert not (self.augment and (self.crop > 0 or self.aug_extra == 'elastic')), 'crystal ids need rot90/flip-only augmentation'
            lab, extra = self._crystal_channels(s, sem.shape[:2])
            eds = np.concatenate([eds, lab[..., None].astype(np.float32)] + ([extra] if extra is not None else []), -1)
        out = self.geo(image=sem, eds=eds)
        sem_t = self.sem_post(image=out['image'])['image']
        eds_all = np.ascontiguousarray(out['eds'])
        eds_t = torch.from_numpy(np.ascontiguousarray(eds_all[..., :nE])).permute(2, 0, 1).float().clamp_(0, 1)
        item = {
            'sem': sem_t,
            'eds': eds_t,
            'conc': torch.tensor(s['conc'], dtype=torch.float32),
            'recipe': s['recipe'],
            'sample_id': f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}",
        }
        if self.crystal_dir is not None:
            item['inst'] = torch.from_numpy(np.rint(eds_all[..., nE]).astype(np.int64))
            if eds_all.shape[-1] > nE + 1:
                item['extra'] = torch.from_numpy(np.ascontiguousarray(eds_all[..., nE + 1:])).permute(2, 0, 1).float()
        if self.load_phone:
            item['phone'] = self.phone_post(image=self._resize(_load_rgb(s['phone'])))['image']
        return item


def collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else v
    return out
