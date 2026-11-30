#!/usr/bin/env python
"""Check (post hoc, reading stored predictions only) how the lower 95% bound of the 7-run ensemble differences and of the
recipe-split primary comparison depends on the bootstrap random stream.  usage (cwd = revision/work):
  python scripts/rev_ms/ens_boot_check.py --out ../manuscript_rev/paper/analysis/ens_boot_check.json"""
import argparse, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
sys.path.insert(0, str(Path('scripts/rev').resolve()))
import numpy as np
import eval_common as E
import eval_config as C
meta = E.Meta(); res = Path('results/cv5')
sp = E.Split('recipe', 'data/splits/cv5_seed2026.json', meta)
cfg = C.DEFAULT['formal']
def grp(name, runs): return E.load_group(name, res, runs, sp, 'test', meta)
def diff_ci(o, b, seed, n):
    rs = E.recipe_resamples(o.ids, n_boot=n, seed=seed)
    d = E.boot_values(o, 'fold', rs)['R2_mean3'] - E.boot_values(b, 'fold', rs)['R2_mean3']
    return E.ci_of(d)[0]
out = {}
ours = grp('ours', cfg['ensembles']['Ours, 7-run ensemble']['recipe']).ensemble()
for lab, v in cfg['ensembles'].items():
    if lab.startswith('Ours'): continue
    b = grp(lab, v['recipe']).ensemble()
    p = E.evaluate(ours, 'fold')['mean']['R2_mean3'] - E.evaluate(b, 'fold')['mean']['R2_mean3']
    row = {'delta': p, 'seed0_1000': diff_ci(ours, b, 0, 1000), 'seeds1to20_lower': [diff_ci(ours, b, s, 1000)[0] for s in range(1, 21)]}
    out[lab] = row
    print(lab, json.dumps({k: (v if k != 'seeds1to20_lower' else [round(x, 4) for x in v]) for k, v in row.items()}), flush=True)
single = grp('ours1', [f'main_recipe_s{i}' for i in range(5)]); swin = grp('swin1', [f'base_swin_tiny_patch4_window7_224_s{i}' for i in range(5)])
out['primary_recipe_lower_seeds0to10'] = [diff_ci(single, swin, s, 1000)[0] for s in range(11)]
print('primary', [round(x, 5) for x in out['primary_recipe_lower_seeds0to10']])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
if Path(a.out).exists(): raise SystemExit(f'{a.out} exists, not overwritten')
Path(a.out).write_text(json.dumps(out, indent=1))
