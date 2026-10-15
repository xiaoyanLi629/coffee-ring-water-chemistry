import numpy as np
import torch
import cv2
import pandas as pd
import pytest

from data.constants import ELEMENTS
from data.dataset import CoffeeRingDataset, concentrations_from_recipe


def make_fake_root(tmp_path, n_recipes=2):
    rows = []
    yy, xx = np.mgrid[0:64, 0:64]
    for t in range(1, n_recipes + 1):
        sdir = tmp_path / f"Table_{t}" / "Sample_1" / "1_rep"
        sdir.mkdir(parents=True)
        # SEM: R channel encodes x, G channel encodes y
        sem = np.stack([xx * 2 + 40, yy * 2 + 40, np.zeros_like(xx)], -1).astype(np.uint8)   # mid-range so photometric aug cannot clip
        cv2.imwrite(str(sdir / "sem.jpg"), cv2.cvtColor(sem, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])
        cv2.imwrite(str(sdir / "image.jpg"), cv2.cvtColor(sem, cv2.COLOR_RGB2BGR))
        for e in ELEMENTS:
            m = (xx * 2 + 40).astype(np.uint8)     # every EDS map encodes x as well
            cv2.imwrite(str(sdir / f"{e}.jpeg"), cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])
        rows.append(dict(Table=t, Sample_ID=1, NaHCO3_mM=0.25 * t, MgCl2_mM=0.25, MgSO4_mM=0.5, CaCl2_mM=1.5))
    pd.DataFrame(rows).to_csv(tmp_path / "organized_recipes_detailed.csv", index=False)
    return tmp_path


def test_concentration_order():
    row = dict(NaHCO3_mM=0.25, MgCl2_mM=0.25, MgSO4_mM=0.5, CaCl2_mM=1.5)
    c = concentrations_from_recipe(row)
    assert len(c) == 7
    assert c[ELEMENTS.index("Ca")] == 1.5
    assert c[ELEMENTS.index("Cl")] == 2 * 0.25 + 2 * 1.5
    assert c[ELEMENTS.index("Mg")] == 0.75
    assert c[ELEMENTS.index("S")] == 0.5
    assert c[ELEMENTS.index("O")] == 3 * 0.25 + 4 * 0.5


def test_sem_eds_stay_aligned_under_augmentation(tmp_path):
    root = make_fake_root(tmp_path)
    ds = CoffeeRingDataset(root, recipe_keys=[(1, 1)], image_size=(64, 64), augment=True)
    torch.manual_seed(0)
    np.random.seed(0)
    for _ in range(12):
        item = ds[0]
        sem_x = item["sem"][0].flatten().numpy()   # normalised R channel = x coordinate
        eds_x = item["eds"][0].flatten().numpy()   # x coordinate map
        corr = np.corrcoef(sem_x, eds_x)[0, 1]
        assert corr > 0.97, corr   # photometric aug (blur, brightness/contrast) touches SEM only


def test_augmentation_actually_moves_pixels(tmp_path):
    root = make_fake_root(tmp_path)
    ds = CoffeeRingDataset(root, recipe_keys=[(1, 1)], image_size=(64, 64), augment=True)
    torch.manual_seed(1)
    np.random.seed(1)
    firsts = {float(ds[0]["eds"][0, 0, 0]) for _ in range(20)}
    assert len(firsts) > 1   # flips/rotations were applied to the EDS target too


def test_target_vector_matches_recipe(tmp_path):
    root = make_fake_root(tmp_path)
    ds = CoffeeRingDataset(root, recipe_keys=[(2, 1)], image_size=(64, 64), augment=False)
    item = ds[0]
    assert item["conc"].shape == (7,)
    assert item["conc"][1].item() == pytest.approx(1.5)    # Ca
    assert item["conc"][0].item() == pytest.approx(0.5)    # C = NaHCO3 of table 2
    assert item["recipe"] == (2, 1)
    assert item["eds"].shape == (7, 64, 64) and item["sem"].shape == (3, 64, 64)
    assert 0 <= item["eds"].min() and item["eds"].max() <= 1


def test_elastic_crop_keep_alignment_and_shape(tmp_path):
    """aug_extra='elastic' + crop: SEM R channel and every EDS map encode x, so after any joint
    geometric transform they must still agree pixel-wise; the crop fixes the output size."""
    root = make_fake_root(tmp_path)
    ds = CoffeeRingDataset(root, [(1, 1), (2, 1)], image_size=(64, 64), augment=True,
                           crop=32, aug_extra='elastic')
    np.random.seed(3)
    for _ in range(5):
        item = ds[0]
        assert item['sem'].shape == (3, 32, 32) and item['eds'].shape == (7, 32, 32)
        r = item['sem'][0] * 0.229 + 0.485          # un-normalised R channel in [0,1]
        e = item['eds'][0]
        inner = (slice(2, -2), slice(2, -2))
        corr = np.corrcoef(r[inner].flatten().numpy(), e[inner].flatten().numpy())[0, 1]
        assert corr > 0.97, corr


def test_target_smooth_only_in_training(tmp_path):
    root = make_fake_root(tmp_path)
    a = CoffeeRingDataset(root, [(1, 1)], image_size=(64, 64), augment=False, target_smooth=2.0)
    b = CoffeeRingDataset(root, [(1, 1)], image_size=(64, 64), augment=False)
    assert torch.allclose(a[0]['eds'], b[0]['eds'])


def test_streaks_touch_sem_only(tmp_path):
    root = make_fake_root(tmp_path)
    a = CoffeeRingDataset(root, [(1, 1)], image_size=(64, 64), augment=False)
    b = CoffeeRingDataset(root, [(1, 1)], image_size=(64, 64), augment=True, sem_streak_p=1.0)
    b.geo = a.geo; b.sem_post = a.sem_post                     # isolate the streak step
    np.random.seed(0)
    x, y = a[0], b[0]
    assert torch.allclose(x['eds'], y['eds'])
    assert not torch.allclose(x['sem'], y['sem'])


def test_eds_align_identity_and_shift(tmp_path):
    import json
    root = make_fake_root(tmp_path)
    reg = {'droplets': [{'rep': f'Table_{t}/Sample_1/1_rep', 'use': {'s': 1.0, 'tx': 0.0, 'ty': 0.0}} for t in (1, 2)]}
    (tmp_path / 'reg.json').write_text(json.dumps(reg))
    a = CoffeeRingDataset(root, [(1, 1)], image_size=(64, 64))
    b = CoffeeRingDataset(root, [(1, 1)], image_size=(64, 64), eds_align=str(tmp_path / 'reg.json'))
    assert torch.allclose(a[0]['eds'], b[0]['eds'], atol=0.02)          # identity transform ~ no change
    reg['droplets'][0]['use'] = {'s': 1.0, 'tx': 100.0, 'ty': 0.0}       # shift right by 100 EDS-grid px
    (tmp_path / 'reg2.json').write_text(json.dumps(reg))
    c = CoffeeRingDataset(root, [(1, 1)], image_size=(64, 64), eds_align=str(tmp_path / 'reg2.json'))
    assert c[0]['eds'][0, 32, 32] < a[0]['eds'][0, 32, 32]              # x-ramp shifted right -> smaller value at centre
