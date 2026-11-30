"""Concept datasets for Step 3.

A concept tensor has 14 channels: 7 element maps + 7 per-pixel std maps across
the K cached samples (zeros for deterministic sources and for the oracle).
Training-time geometric augmentation (rot90 / flips) is applied jointly to the
SEM tensor and the concept tensor so they stay aligned.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.dataset import CoffeeRingDataset, collate  # noqa: F401  (collate re-exported)

MODES = ('sem_only', 'cfm', 'unet', 'oracle', 'maps_only', 'oracle_maps')   # oracle_maps: true EDS maps, no SEM


def load_phase_maps(npz_path):
    """Crystal phase maps (scripts/phase_maps.py): maps uint8 (N, P, 224, 224), one channel per phase."""
    z = np.load(npz_path)
    return {'maps': z['maps'], 'index': {str(s): i for i, s in enumerate(z['sample_ids'])}}


def load_maps(npz_path):
    z = np.load(npz_path)
    ids = [str(s) for s in z['sample_ids']]
    out = {'samples': z['samples'], 'index': {sid: i for i, sid in enumerate(ids)}}
    if 'std' in z.files:
        out['std'] = z['std']          # total predictive std (MC + Poisson), uint8
    return out


class ConceptDataset(Dataset):
    def __init__(self, root, recipe_keys, mode, maps=None, augment=False, image_size=(224, 224),
                 train_concept='mean', phase=None, aux=None):
        """train_concept: 'mean'  -> training input is the K-sample mean map + std map (deterministic, low noise);
                          'sample' -> a random one of the K samples + std map (noisier; the old behaviour)."""
        assert mode in MODES, mode
        assert train_concept in ('mean', 'sample')
        self.train_concept = train_concept
        self.phase = phase          # optional crystal phase maps appended as extra concept channels
        self.aux = aux              # optional {sample_id: float vector} numeric side input
        self.base = CoffeeRingDataset(root, recipe_keys, image_size, augment=False)
        self.mode = mode
        self.maps = maps
        self.augment = augment
        if mode in ('cfm', 'unet', 'maps_only'):
            assert maps is not None, f'mode {mode} needs cached maps'
            missing = [s for s in [self.base.samples[i] for i in range(len(self.base))]
                       if f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}" not in maps['index']]
            assert not missing, f'{len(missing)} samples missing from cache'
        self.K = 1 if maps is None else int(maps['samples'].shape[1])

    def __len__(self):
        return len(self.base)

    def _concept_all_base(self, idx):
        """All K concept tensors for item idx: (K, 14, H, W) float."""
        item = self.base[idx]
        H, W = item['eds'].shape[-2:]
        if self.mode == 'sem_only':
            return item, torch.zeros(1, 14, H, W)
        if self.mode in ('oracle', 'oracle_maps'):
            return item, torch.cat([item['eds'], torch.zeros_like(item['eds'])], 0)[None]
        j = self.maps['index'][item['sample_id']]
        s = torch.from_numpy(self.maps['samples'][j]).float() / 255.0  # (K,7,H,W)
        if 'std' in self.maps:
            std = (torch.from_numpy(self.maps['std'][j]).float() / 255.0)[None].expand(s.shape[0], -1, -1, -1)
        else:
            std = s.std(0, keepdim=True).expand(s.shape[0], -1, -1, -1) if s.shape[0] > 1 else torch.zeros_like(s)
        return item, torch.cat([s, std], 1)

    def concept_all(self, idx):
        item, c = self._concept_all_base(idx)
        if self.phase is not None:
            ph = torch.from_numpy(self.phase['maps'][self.phase['index'][item['sample_id']]]).float() / 255.0   # (P,H,W)
            c = torch.cat([c, ph[None].expand(c.shape[0], -1, -1, -1)], 1)
        return item, c

    def __getitem__(self, idx):
        item, concepts = self.concept_all(idx)
        if self.train_concept == 'mean' or not self.augment:
            concept = torch.cat([concepts[:, :7].mean(0), concepts[0, 7:]], 0)   # mean map + std map
        else:
            concept = concepts[np.random.randint(concepts.shape[0])]
        sem = item['sem']
        if self.augment:
            r = np.random.randint(4)
            sem, concept = torch.rot90(sem, r, (1, 2)), torch.rot90(concept, r, (1, 2))
            if np.random.rand() < 0.5:
                sem, concept = torch.flip(sem, (2,)), torch.flip(concept, (2,))
        out = {'sem': sem, 'concept': concept, 'conc': item['conc'], 'sample_id': item['sample_id']}
        if self.aux is not None:
            out['aux'] = self.aux_vec(item['sample_id'])
        return out

    def aux_vec(self, sid):
        return None if self.aux is None else torch.as_tensor(self.aux[sid], dtype=torch.float32)
