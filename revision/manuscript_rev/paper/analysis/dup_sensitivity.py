#!/usr/bin/env python
"""Post hoc sensitivity analysis added while fixing the revised manuscript (not part of the pre-specified protocol).
Re-scores the two primary comparisons from the stored test predictions after removing from the test sets the droplets that
share byte-identical data files; no model is retrained.  Also counts how often donors from another recipe table share the
imaging day.  Reads existing results only; writes one JSON file given by --out.
usage (cwd = revision/work):  python scripts/rev_ms/dup_sensitivity.py --out ../manuscript_rev/paper/analysis/dup_sensitivity.json
"""
import argparse, csv, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
sys.path.insert(0, str(Path('scripts/rev').resolve()))
import numpy as np
import eval_common as E

meta = E.Meta()
res = Path('results/cv5')
splits = {'recipe': E.Split('recipe', 'data/splits/cv5_seed2026.json', meta),
          'session': E.Split('session', 'data/splits/session5.json', meta)}
runs = {'recipe': {'ours': [f'main_recipe_s{i}' for i in range(5)], 'base': [f'base_swin_tiny_patch4_window7_224_s{i}' for i in range(5)], 'base_label': 'Swin-T'},
        'session': {'ours': [f'main_session_s{i}' for i in range(5)], 'base': [f'base_sess_tf_efficientnetv2_s_s{i}' for i in range(5)], 'base_label': 'EfficientNetV2-S'}}
DUP_ALL = ['T1_S3_5_rep', 'T1_S4_1_rep', 'T2_S16_2_rep', 'T4_S20_3_rep', 'T4_S20_4_rep', 'T5_S22_2_rep']
DUP_PAIR = ['T1_S3_5_rep', 'T1_S4_1_rep']
KEYS = ['R2_mean3', 'R2_NaHCO3', 'R2_CaCl2', 'R2_MgSO4', 'MAE_NaHCO3', 'MAE_CaCl2', 'MAE_MgSO4']
out = {'note': 'post hoc; test droplets removed, no retraining', 'dup_all': DUP_ALL, 'dup_pair': DUP_PAIR, 'splits': {}}
for sp, r in runs.items():
    mode = E.PRIMARY_MODE[sp]
    ours = E.load_group('ours', res, r['ours'], splits[sp], 'test', meta)
    base = E.load_group('base', res, r['base'], splits[sp], 'test', meta)
    E.check_same_droplets([ours, base])
    all_ids = sorted(i for f in ours.ids for i in f)
    sets = {'all test droplets': [], 'without all droplets with identical files': DUP_ALL}
    if sp == 'recipe': sets['without the pair sharing all EDS maps'] = DUP_PAIR
    out['splits'][sp] = {'baseline': r['base_label'], 'mode': mode, 'rows': {}}
    for lab, drop in sets.items():
        keep = [i for i in all_ids if i not in drop]
        o, b = ours.subset(keep), base.subset(keep)
        eo, eb = E.evaluate(o, mode)['mean'], E.evaluate(b, mode)['mean']
        rs = E.recipe_resamples(o.ids)
        bo, bb = E.boot_values(o, mode, rs), E.boot_values(b, mode, rs)
        row = {'n_test': len(keep), 'n_removed_from_test': len(all_ids) - len(keep), 'ours': {k: eo[k] for k in KEYS}, 'base': {k: eb[k] for k in KEYS}, 'diff': {}}
        for k in ('R2_mean3',):
            ci, bad = E.ci_of(bo[k] - bb[k])
            row['diff'][k] = {'delta': eo[k] - eb[k], 'ci95': ci, 'n_nonfinite': bad}
        out['splits'][sp]['rows'][lab] = row
rows = [x for x in csv.DictReader(open('results/rev_extra/donors_recipe.csv')) if x['part'] == 'test']
d = {}
for lab, keep in (('R10', lambda x: x['set'] == 'R10'), ('R5', lambda x: x['set'] == 'R10' and int(x['order']) < 5)):
    o = [x for x in rows if keep(x) and x['same_table'] == '0']
    d[lab] = {'other_table_pairs': len(o), 'same_day': sum(x['same_day'] == '1' for x in o), 'same_detector': sum(x['same_detector'] == '1' for x in o)}
d['sets_present'] = sorted(set(x['set'] for x in rows))
out['donors_other_table'] = d
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
if Path(a.out).exists(): raise SystemExit(f'{a.out} exists, not overwritten')
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
