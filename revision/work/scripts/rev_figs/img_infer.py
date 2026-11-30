#!/usr/bin/env python
"""Collect, for the example droplets, everything the image figures show (single model = main_recipe_s0, the model of the
fold in which the droplet is a test droplet).

From the stored GPU outputs of the revision (not recomputed):
  crystal_main_b8/identity.npz  seeds, grown regions (A largest and above the film), droplet > 0.5, phase probabilities,
                                gated attention, region radius and area (untransformed image, batch of the training evaluation)
  iv maps224.npz                element maps averaged over the 8 transforms, 224 px
  pred_test.npz                 concentrations (8-fold test-time augmentation), single model and 7-run ensemble
Recomputed here on the CPU (not stored by the revision runs): droplet probability and radial coordinate, seed
probability. The CPU pass is compared with the stored outputs and the differences are written to infer_check.json.
Writes img_data/droplets/<sid>.npz.
"""
import json
import sys
import time

import numpy as np

import img_common as C
import torch

sys.path.insert(0, str(C.WORK / 'scripts/rev_extra'))
sys.path.insert(0, str(C.WORK / 'src'))
import infer_crystal as IC                                      # noqa: E402  loader and model builder of the revision
from data.dataset import CoffeeRingDataset                      # noqa: E402
from e2e.data import E2EDataset                                 # noqa: E402

THREADS = 8
MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]; STD = np.array([0.229, 0.224, 0.225])[:, None, None]


def stored(path, sid):
    z = np.load(path)
    ids = [str(s) for s in z['sample_ids']]; i = ids.index(sid)
    off = z['offsets']; s = slice(off[i], off[i + 1])
    d = {k: z[k][s] for k in ('ids', 'pi', 'r', 'area', 'att', 'mu')}
    d.update(seeds=z['seeds'][i], argm=z['region_argmax'][i], half=z['region_half'][i], droplet=z['droplet'][i])
    return d


def dataset_item(sid, f, a):
    ds = E2EDataset(str(C.WORK / 'data'), [C.key_of(sid)], False, str(C.WORK / 'data/derived/eds_registration.json'),
                    crystal_dir=C.WORK / a['crystal_dir'], target_dir=C.WORK / a['target_dir'], size=896, drop_key=a['drop_key'])
    assert len(ds) == 1
    it = ds[0]; assert it['sample_id'] == sid
    return it


def main(sids):
    torch.set_num_threads(THREADS)
    outdir = C.DATA / 'droplets'; outdir.mkdir(parents=True, exist_ok=True)
    checks = {}
    models = {}
    for sid in sids:
        t0 = time.time()
        f = C.fold_of(sid)
        if f not in models:
            ck, path = IC.load_checkpoint('main_recipe_s0', f, C.CV)
            models[f] = (IC.build_model(ck, 'cpu'), ck['args'], [np.asarray(x) for x in ck['ystats']])
        model, a, ys = models[f]
        it = dataset_item(sid, f, a)
        sem = it['sem'][None]; inst = torch.zeros((1, 896, 896), dtype=torch.long)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=True):
            out = model(sem, inst)
        B = stored(C.B8 / 'main_recipe_s0' / f'fold{f}' / 'identity.npz', sid)
        mz = np.load(C.IV / 'main_recipe_s0' / f'fold{f}' / 'maps224.npz'); j = [str(s) for s in mz['sample_ids']].index(sid)
        maps224 = mz['maps'][j].astype(np.float32)
        hz = np.load(C.IV / 'main_recipe_s0' / f'fold{f}' / 'heads.npz'); k = [str(s) for s in hz['sample_ids']].index(sid)
        ids, P, Y = C.pred_fold('main_recipe_s0', f); i = list(ids).index(sid)
        conc_s0, target = P[i], Y[i]
        ids, Pe, _ = C.ensemble_fold(f); conc_ens = Pe[list(ids).index(sid)]
        # CPU identity pass against the stored GPU identity pass
        dp = out['dp'][0].float().numpy(); inside = dp > 0.5; g = B['droplet']
        cpu_conc = out['conc'][0].float().numpy() * ys[1] + ys[0]
        hp = hz['pred'][k]                                       # (8, 7) stored standardised predictions per transform
        stored_identity = hp[0] * hz['y_std'] + hz['y_mean']
        stored_tta = hp.mean(0) * hz['y_std'] + hz['y_mean']
        cpu_maps = torch.nn.functional.avg_pool2d(out['maps'], 4)[0].float().numpy()
        n_cpu = int((out['crystals'][0]['ids'].numel()) if out['crystals'][0] is not None else 0)
        checks[sid] = dict(fold=f, droplet_iou_cpu_vs_stored=float((inside & g).sum() / max((inside | g).sum(), 1)),
                           n_seeds_cpu=n_cpu, n_seeds_stored=int(len(B['ids'])),
                           conc_identity_cpu_minus_stored_max_mM=float(np.abs(cpu_conc - stored_identity).max()),
                           conc_tta_stored_heads_minus_pred_test_max_mM=float(np.abs(stored_tta - conc_s0).max()),
                           maps_cpu_identity_vs_stored_tta_r=float(np.corrcoef(cpu_maps.ravel(), maps224.ravel())[0, 1]),
                           seconds=round(time.time() - t0, 1))
        # registered EDS on the 448 grid (display) and the targets
        base = CoffeeRingDataset(str(C.WORK / 'data'), [C.key_of(sid)], (448, 448), augment=False,
                                 eds_align=str(C.WORK / 'data/derived/eds_registration.json'))
        eds448 = base[0]['eds'].numpy()
        drop448, salt448 = C.targets(sid)
        grey = (it['sem'].numpy() * STD + MEAN).clip(0, 1).mean(0)
        np.savez_compressed(outdir / f'{sid}.npz', sid=sid, fold=f, sem896=np.round(grey * 255).astype(np.uint8),
                            eds448=eds448.astype(np.float16), eds896=it['eds'].numpy().astype(np.float16), drop448=drop448,
                            salt448=salt448.astype(np.float32), maps224=maps224.astype(np.float16),
                            dp=dp.astype(np.float16), rmap=out['rmap'][0].float().numpy().astype(np.float16),
                            seedp=torch.sigmoid(out['seed_logit'][0].float()).numpy().astype(np.float16),
                            seeds=B['seeds'], argm=B['argm'], half=B['half'], droplet=B['droplet'], ids=B['ids'], pi=B['pi'], r=B['r'],
                            area=B['area'], att=B['att'], mu=B['mu'], proto=model.proto.detach().numpy(),
                            ref896=it['ref'].numpy().astype(np.int32), conc_s0=conc_s0, conc_ens=conc_ens, target=target)
        print(sid, json.dumps(checks[sid]), flush=True)
    p = C.DATA / 'infer_check.json'
    old = json.loads(p.read_text()) if p.is_file() else {}
    old.update(checks)
    p.write_text(json.dumps(old, indent=1))


if __name__ == '__main__':
    sel = json.loads((C.DATA / 'selection.json').read_text())
    default = sorted(sel['candidates']) + ['T4_S16_1_rep', 'T3_S21_2_rep', sel['arch']['sid']]
    main(list(dict.fromkeys(sys.argv[1:] or default)))
