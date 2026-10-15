import torch

from cbm.model import ConceptRegressor


def test_concept_regressor_shapes():
    m = ConceptRegressor(use_sem=True, pretrained=False)
    y = m(torch.rand(2, 3, 64, 64), torch.rand(2, 14, 64, 64))
    assert y.shape == (2, 7) and (y > 0).all()
    m2 = ConceptRegressor(use_sem=False, pretrained=False)
    assert m2(None, torch.rand(2, 14, 64, 64)).shape == (2, 7)
    assert len(m2.get_backbone_params()) == 0 and len(m.get_backbone_params()) > 0


def test_phase_channels_appended(tmp_path):
    import numpy as np, torch
    from cbm.data import ConceptDataset
    from test_dataset import make_fake_root
    root = make_fake_root(tmp_path)
    ds0 = ConceptDataset(root, [(1, 1)], 'oracle', None, image_size=(64, 64))
    sid = ds0.base[0]['sample_id']
    ph = {'maps': np.full((1, 3, 64, 64), 255, np.uint8), 'index': {sid: 0}}
    ds = ConceptDataset(root, [(1, 1)], 'oracle', None, image_size=(64, 64), phase=ph)
    item, c = ds.concept_all(0)
    assert c.shape[1] == 14 + 3 and torch.allclose(c[0, 14:], torch.ones(3, 64, 64))
    assert ds[0]['concept'].shape[0] == 17
