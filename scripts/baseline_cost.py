#!/usr/bin/env python
"""Parameters and GPU inference time (448x448, batch 1, eval) of the SEM-only baselines that model_cost.py does not cover;
merged into results/analysis/model_cost_cuda.json under the backbone name (same timing protocol as model_cost.py)."""
import json, time
from pathlib import Path
import timm, torch
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'results/analysis/model_cost_cuda.json'
dev = 'cuda'; x = torch.randn(1, 3, 448, 448, device=dev); n = 20
def timeit(f):
    with torch.no_grad():
        for i in range(2): f()
        torch.cuda.synchronize(); t = time.time()
        for i in range(n): f()
        torch.cuda.synchronize()
    return (time.time() - t) / n
res = json.loads(OUT.read_text())
for b in ['resnet101.a1h_in1k', 'densenet121.ra_in1k', 'regnety_032.ra_in1k', 'efficientnet_b4.ra2_in1k', 'convnext_small.fb_in22k_ft_in1k',
          'vit_small_patch14_dinov2.lvd142m']:
    kw = dict(img_size=448) if 'vit' in b else {}
    m = timm.create_model(b, pretrained=False, num_classes=7, **kw).eval().to(dev)
    res[b.split('.')[0]] = dict(params_M=sum(p.numel() for p in m.parameters()) / 1e6, sec_per_image=timeit(lambda: m(x)))
    print(b, res[b.split('.')[0]]); del m
OUT.write_text(json.dumps(res, indent=1))
