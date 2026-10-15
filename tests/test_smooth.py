import torch
from common.smooth import gblur, per_image_pearson, image_r_summary


def test_gblur_preserves_mean_and_shape():
    x = torch.rand(2, 7, 32, 32)
    y = gblur(x, 2.0)
    assert y.shape == x.shape
    assert torch.allclose(x.mean(), y.mean(), atol=1e-2)
    assert y.std() < x.std()


def test_per_image_pearson_identity_and_noise():
    x = gblur(torch.rand(3, 7, 32, 32), 3)
    assert torch.allclose(per_image_pearson(x, x), torch.ones(3, 7), atol=1e-4)
    assert per_image_pearson(x, torch.rand(3, 7, 32, 32)).abs().mean() < 0.3
    s = image_r_summary(x, x)
    assert abs(s['img_r_s4'] - 1) < 1e-3 and 'Mg' in s['img_r_s0_per_element']
