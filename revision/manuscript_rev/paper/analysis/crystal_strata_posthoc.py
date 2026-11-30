#!/usr/bin/env python
"""Post hoc (not pre-registered) breakdown of the AI-assisted crystal reference, main windows, certain particles:
rim and interior windows, window-averaged detection and detection without window A05, from the per-window rows stored in
results/rev_eval/crystal.json. Pooling and the window bootstrap (1000 draws, seed 20261128) as in eval_crystal.py.
usage: python3 crystal_strata_posthoc.py crystal.json out.json"""
import json, sys
import numpy as np

c = json.loads(open(sys.argv[1]).read())
per = c['windows']
MAIN = [f'A{i:02d}' for i in range(1, 17)]
SRC = dict(model=[f'model_s{s}' for s in range(5)], eds_z4=['eds_z4'], eds_z3=['eds_z3'])
SEL = dict(all=lambda x: True, large=lambda x: x['tier'] == 'L', medium=lambda x: x['tier'] == 'M')


def nd(ids, srcs, sel):
    a = np.array([[(sum(per[i]['pred'][s]['det'][j] for j, x in enumerate(per[i]['refs']) if sel(x) and not x['uncertain']),
                    sum(1 for x in per[i]['refs'] if sel(x) and not x['uncertain'])) for s in srcs] for i in ids], float)
    return a[..., 0], a[..., 1]


def ratio(n, d):
    num, den = n.sum(-2), d.sum(-2)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan).mean(-1)


def boot(ids, srcs, sel):
    n, d = nd(ids, srcs, sel)
    idx = np.random.default_rng(20261128).integers(0, len(ids), (1000, len(ids)))
    b = ratio(n[idx], d[idx]); b = b[np.isfinite(b)]
    return dict(value=float(ratio(n, d)), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n_particles=int(d[:, 0].sum()), n_windows=int((d[:, 0] > 0).sum()))


def window_mean(ids, srcs, sel):
    n, d = nd(ids, srcs, sel)
    keep = d[:, 0] > 0
    return dict(value=float((n[keep] / d[keep]).mean(0).mean()), n_windows=int(keep.sum()))


groups = {'pooled': MAIN, 'without_A05': [w for w in MAIN if w != 'A05'], 'rim': [w for w in MAIN if per[w]['kind'] == 'rim'],
          'interior': [w for w in MAIN if per[w]['kind'] == 'interior']}
out = dict(note='post hoc; not in the protocol', source='results/rev_eval/crystal.json: windows', groups={})
for g, ids in groups.items():
    out['groups'][g] = dict(windows=ids, detection={k: {s: boot(ids, v, f) for s, v in SRC.items()} for k, f in SEL.items()})
out['window_mean'] = {k: {s: window_mean(MAIN, v, f) for s, v in SRC.items()} for k, f in SEL.items()}
cnt = {w: sum(1 for x in per[w]['refs'] if not x['uncertain']) for w in MAIN}
out['certain_per_window'] = cnt
out['A05_certain'] = cnt['A05']; out['certain_total'] = sum(cnt.values()); out['A05_kind'] = per['A05']['kind']
json.dump(out, open(sys.argv[2], 'w'), indent=1)
# check against the stored pooled values
tab = c['tables']['main windows, certain particles']['metrics']
for k, m in (('all', 'detection, all'), ('large', 'detection, large')):
    for s in SRC:
        a, b = out['groups']['pooled']['detection'][k][s]['value'], tab[m][s]['value']
        assert abs(a - b) < 1e-9, (k, s, a, b)
for g in groups:
    print(g, len(groups[g]), {k: {s: (round(v['value'], 3), [round(x, 2) for x in v['ci']], v['n_particles']) for s, v in out['groups'][g]['detection'][k].items()} for k in ('all', 'large')})
print('window mean', {k: {s: round(v['value'], 3) for s, v in d.items()} for k, d in out['window_mean'].items()})
print('A05', out['A05_certain'], 'of', out['certain_total'], out['A05_kind'], cnt)
