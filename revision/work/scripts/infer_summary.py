#!/usr/bin/env python
"""Numbers quoted in the paper from the whole-dataset inference of the single model (results/analysis/infer_e2e_v10.npz,
written by e2e_infer_all.py): radial-profile agreement per element, concept intervention R^2 per salt, Spearman correlation
of predicted phase fractions with the salt levels, and attention mass per phase.
Writes results/analysis/infer_summary.json (read by make_numbers.py)."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / 'results/analysis'
EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']; SK = ['NaHCO3', 'CaCl2', 'MgSO4']; PH = ['gypsum', 'halite', 'other']


def to_salts(y):
    """7 element concentrations (mM) -> the 3 varied salts (mean of the two elements that depend on each salt alone)."""
    y = np.atleast_2d(y)
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)


def main():
    z = np.load(AN / 'infer_e2e_v10.npz', allow_pickle=True)
    # radial profiles normalised by their droplet mean: median per-droplet Pearson r, predicted vs EDS
    corr = {}
    for i, el in enumerate(EL):
        pp = z['prof_pred'][:, i]; pt = z['prof_true'][:, i]
        npp = pp / np.maximum(pp.mean(1, keepdims=True), 1e-6); npt = pt / np.maximum(pt.mean(1, keepdims=True), 1e-6)
        corr[el] = float(np.median([pearsonr(a, b)[0] for a, b in zip(npp, npt) if a.std() > 0 and b.std() > 0]))
    Ys = to_salts(z['target']); fr = z['phase_frac']

    def r2s(P):   # per-salt R^2, mean over the five folds
        out = []
        for f in range(5):
            k = z['fold'] == f; Pk, Yk = to_salts(P[k]), to_salts(z['target'][k])
            out.append(1 - ((Pk - Yk) ** 2).sum(0) / ((Yk - Yk.mean(0)) ** 2).sum(0))
        return np.mean(out, 0)
    conds = ['conc', 'conc_true_MgS', 'conc_true_maps', 'conc_swap_maps']
    out = dict(radial_median_r=corr, intervention_R2_salt={c: r2s(z[c]).tolist() for c in conds},
               phase_salt_spearman={PH[k]: {SK[j]: float(spearmanr(Ys[:, j], fr[:, k])[0]) for j in range(3)} for k in range(3)},
               attention_by_phase=np.nanmean(z['att_phase'], 0).tolist())
    (AN / 'infer_summary.json').write_text(json.dumps(out, indent=1))
    print('wrote', AN / 'infer_summary.json')


if __name__ == '__main__':
    main()
