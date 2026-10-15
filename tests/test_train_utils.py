import torch

from common.train_utils import build_scheduler, EMA, EarlyStopper
from common.eval_step2 import score_step2


def test_scheduler_uses_total_epochs():
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(m.parameters(), lr=1.0)
    s = build_scheduler(opt, total_epochs=100)
    assert s.T_max == 100


def test_ema_tracks_model():
    m = torch.nn.Linear(2, 2)
    ema = EMA(m, decay=0.5, warmup=False)
    init = m.weight.detach().clone()
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema.update(m)
    assert torch.allclose(ema.shadow.weight, 0.5 * init + 0.5)


def test_ema_warmup_tracks_model_closely_at_start():
    m = torch.nn.Linear(2, 2)
    ema = EMA(m, decay=0.999, warmup=True)
    init = m.weight.detach().clone()
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema.update(m)   # first update: effective decay = 2/11
    d = 2 / 11
    assert torch.allclose(ema.shadow.weight, d * init + (1 - d))


def test_early_stopper():
    es = EarlyStopper(patience=2)
    assert es.step(1.0) and not es.step(2.0) and not es.step(3.0) and es.should_stop


def test_score_step2_reports_uncertainty_correlation():
    torch.manual_seed(0)
    t = torch.rand(6, 7, 16, 16)
    noise = torch.linspace(0.02, 0.3, 6)[:, None, None, None] * torch.randn_like(t)
    p = (t + noise).clamp(0, 1)
    std = noise.abs()
    out = score_step2(p, t, pred_std=std)
    assert 'mIoU' in out and 'C_pearson' in out and 'mean_pearson' in out
    assert out['uncertainty_error_spearman'] > 0.5
