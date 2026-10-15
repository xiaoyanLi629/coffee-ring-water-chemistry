#!/usr/bin/env python
"""Parameter counts and inference time per SEM image (batch 1, 448 px) of the end-to-end model and the SEM-only baselines.
usage: DEV=cuda|cpu model_cost.py   -> results/analysis/model_cost_<dev>.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch

os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from data.splits import load_split  # noqa
from e2e.data import E2EDataset  # noqa
from e2e.model import E2EModel  # noqa

dev = os.environ.get('DEV', 'cuda'); torch.set_grad_enabled(False)
ph = json.loads((ROOT / 'results/crystal_phases_v2.json').read_text()); proto = np.log(np.array(ph['centroids_enrichment'], np.float32))
ck = torch.load(ROOT / 'results/cv5/e2e_v10/fold0/best.pt', map_location='cpu', weights_only=False); a = ck['args']
m = E2EModel(proto, R=a['R'], iters=a['iters'], emb=a['emb'], use_crystals=True, seeds='pred', seed_thr=a['seed_thr'], head_dropout=a['head_dropout'],
             sem_branch=bool(a['sem_branch']), map_stats=bool(a['map_stats']), phase_feat=bool(a['phase_feat']), pretrained=False)
m.load_state_dict(ck['state_dict'], strict=False); m.eval().to(dev)
_, _, te = load_split(str(ROOT / 'data/splits/cv5_seed2026.json'), 0)
ds = E2EDataset(str(ROOT / 'data'), te[:2], False, str(ROOT / 'data/derived/eds_registration.json'), drop_key='drop_hull')
real = [ds[i] for i in range(4)]
x = torch.randn(1, 3, 448, 448, device=dev)


def timeit(f, n):
    for i in range(2): f(i)
    if dev == 'cuda': torch.cuda.synchronize()
    t = time.time()
    for i in range(n): f(i)
    if dev == 'cuda': torch.cuda.synchronize()
    return (time.time() - t) / n


n = 20 if dev == 'cuda' else 4
cnt = lambda mod: int(sum(p.numel() for p in mod.parameters()))
res = {'device': dev, 'gpu': torch.cuda.get_device_name(0) if dev == 'cuda' else None, 'torch_threads': torch.get_num_threads()}
run = lambda i: m(real[i % 4]['sem'][None].to(dev), real[i % 4]['inst'][None].to(dev))
res['e2e'] = dict(params_M=cnt(m) / 1e6, params_unet_M=cnt(m.unet) / 1e6, params_sem_branch_M=cnt(m.sem_branch) / 1e6 if m.sem_branch is not None else 0.0,
                  sec_per_image=timeit(run, n), n_seeds_examples=[int(run(i)['inst'].max()) for i in range(4)])
res['e2e']['ensemble7_sec_per_image'] = 7 * res['e2e']['sec_per_image']; res['e2e']['ensemble7_params_M'] = 7 * res['e2e']['params_M']
for b in ['resnet50.a1_in1k', 'convnext_tiny.fb_in22k_ft_in1k', 'tf_efficientnetv2_s.in21k_ft_in1k', 'vit_small_patch16_224.augreg_in21k_ft_in1k',
          'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k']:
    kw = dict(img_size=448) if ('vit' in b or 'swin' in b) else {}
    bm = timm.create_model(b, pretrained=False, num_classes=7, **kw).eval().to(dev)
    res[b.split('.')[0]] = dict(params_M=cnt(bm) / 1e6, sec_per_image=timeit(lambda i: bm(x), n))
    del bm
out = ROOT / f'results/analysis/model_cost_{dev}.json'; out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
