"""Run-name configuration of the evaluation scripts. Defaults below; `--config file.json` is merged over them (dicts are
merged key by key, other values replaced), `--preset old` points at the runs of the first submission (read-only checks).
`python scripts/rev/eval_config.py [--preset old] [--config x.json]` prints the effective configuration.

A run entry is a name prefix (the seed runs prefix, prefix_s0, prefix_s1, ... below the results directory are found), an
explicit list of run directory names, or a dict with its own results directory and file names (eval_common.run_entry).
Every run directory holds fold0..fold4 with pred_val.npz / pred_test.npz. The defaults are the run names of scripts/rev/jobs.py.
"""
import argparse
import copy
import json

NETS = ['resnet50', 'resnet101', 'densenet121', 'regnety_032', 'efficientnet_b4', 'tf_efficientnetv2_s', 'convnext_tiny',
        'convnext_small', 'vit_small_patch16_224', 'vit_small_patch14_dinov2', 'swin_tiny_patch4_window7_224']
LABEL = {'resnet50': 'ResNet-50', 'resnet101': 'ResNet-101', 'densenet121': 'DenseNet-121', 'regnety_032': 'RegNetY-3.2GF',
         'efficientnet_b4': 'EfficientNet-B4', 'tf_efficientnetv2_s': 'EfficientNetV2-S', 'convnext_tiny': 'ConvNeXt-T',
         'convnext_small': 'ConvNeXt-S', 'vit_small_patch16_224': 'ViT-S/16', 'vit_small_patch14_dinov2': 'DINOv2 ViT-S/14',
         'swin_tiny_patch4_window7_224': 'Swin-T'}
LR_OLD = {n: f'lr3e5_{n}' for n in ('vit_small_patch16_224', 'vit_small_patch14_dinov2')}   # first submission: both ViTs at lr 3e-5
# revision (protocol revision 3, item 2): DINOv2-S stays at lr 3e-5, ViT-S/16 uses lr 2e-4 (better on the old validation sets)
LR = {'vit_small_patch14_dinov2': 'lr3e5_vit_small_patch14_dinov2'}


def _baselines(recipe, session, lr=LR):
    return {n: {'recipe': recipe.format(net=lr.get(n, n)), 'session': session.format(net=lr.get(n, n))} for n in NETS}


DEFAULT = {
    'results': 'results/cv5',
    'out': 'results/rev_eval',
    'meta': None,                                   # samples.csv; None = search the usual places
    'splits': {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json', 'sessiondev': 'cache/splits/session_dev5.json'},
    'dev': {
        # {family}: 'ours' or a baseline net name; {cand}: C0..C5 or a combination such as C1C5; {tag}: recipe | sessiondev
        'run': 'dev_{family}_{cand}_{tag}',
        'overrides': {},                            # 'family/cand/tag' -> run entry, where the template does not fit
        'seeds': 5,
        'families': {'ours': ['C0', 'C1', 'C2', 'C3', 'C4', 'C5'],
                     'swin_tiny_patch4_window7_224': ['C0', 'C3', 'C5'],           # protocol section 2: the three strongest baselines
                     'convnext_tiny': ['C0', 'C3', 'C5'],                          # get the input-level changes C3 (896) and C5
                     'vit_small_patch14_dinov2': ['C0', 'C3', 'C5']},
    },
    'formal': {
        'ours': {'recipe': 'main_recipe', 'session': 'main_session'},
        # recipe-split test predictions of per-fold (nested) choices that differ from the global one (jobs.py, final stage)
        'nested': 'nested_ours_{cand}',
        'nested_file': 'pred_test.npz',
        'baselines': _baselines('base_{net}', 'base_sess_{net}'),
        # label -> {'recipe': [run names]}: mean prediction of the listed runs (composition of the ensemble of the first submission)
        'ensembles': {'Ours, 7-run ensemble': {'recipe': [f'main_recipe_s{i}' for i in range(3)] + [f'main_recipe_tv_s{i}' for i in range(4)]},
                      # baselines: the same composition (protocol revision 4)
                      **{f'{LABEL[n]}, 7-run ensemble': {'recipe': [f'base_{LR.get(n, n)}_s{i}' for i in range(3)] + [f'base_tv_{LR.get(n, n)}_s{i}' for i in range(4)]}
                         for n in ('swin_tiny_patch4_window7_224', 'convnext_tiny', 'vit_small_patch14_dinov2', 'tf_efficientnetv2_s')}},
        # controls / ablations / sensitivity runs reported by eval_secondary.py and eval_day.py: recipe prefix abl_<x>, session
        # prefix sess_<x> (names of jobs.py); entries without complete runs are listed as "not available" and skipped
        'controls': dict(
            {lab: {'recipe': f'abl_{x}', 'session': f'sess_{x}'} for lab, x in [
                ('No global bypass', 'noglobal'), ('No global bypass, concept gradient cut', 'noglobal_detach'), ('No crystal branch', 'nocrystal'),
                ('No EDS-pretrained init', 'noinit'), ('Step losses off, no init', 'conconly'), ('Step losses off, init kept', 'conconly_init'),
                ('No SEM branch', 'nosem')]},
            **{lab: {'recipe': f'abl_{x}'} for lab, x in [
                ('No map loss', 'nomap'), ('No map loss, init kept', 'nomap_init'), ('No ring statistics', 'nostats'), ('No concept CNN', 'noconcept'),
                ('Mean pooling', 'meanpool'), ('No radial prior', 'noradial'), ('Fixed disks', 'fixeddisk'), ('One growth round', 'iters1'),
                ('Cellpose seeds', 'cellpose'), ('Window radius 6', 'r6'), ('Window radius 15', 'r15'), ('Window radius 20', 'r20'),
                ('Hot-spot threshold z=3', 'z3'), ('Hot-spot threshold z=5', 'z5'), ('896 input', '896')]},
            **{'ConvNeXt-T, train+val': {'recipe': 'base_tv_convnext_tiny'}, 'EfficientNetV2-S, train+val': {'recipe': 'base_tv_tf_efficientnetv2_s'}}),
    },
}

_OLD_CTRL = {'No crystal branch': 'nocrystal', 'No EDS-pretrained init': 'noinit', 'Step losses off, no init': 'conconly',
             'Step losses off, init kept': 'conconly_init', 'No SEM branch': 'nosem'}
PRESETS = {
    'old': {
        'results': '../../results/cv5',             # first submission (read only; old droplet targets and old pretraining)
        'formal': {
            'ours': {'recipe': 'e2e_v10', 'session': 'sess_v10'},
            'baselines': _baselines('base_{net}', 'base_sess_{net}', LR_OLD),
            'ensembles': {'Ours, 7-run ensemble': {'recipe': ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1',
                                                              'e2e_v10tv_s2', 'e2e_v10tv_s3']}},
            'controls': {k: {'recipe': f'abl10_{v}', 'session': f'sess10_{v}'} for k, v in _OLD_CTRL.items()},
        },
    },
}
REPLACE = {('formal', 'controls'), ('formal', 'ensembles'), ('dev', 'families')}      # these dicts are replaced as a whole


def merge(a, b, path=()):
    for k, v in b.items():
        if v is None and path == ('formal', 'baselines'):      # "net": null removes a baseline
            a.pop(k, None)
        elif isinstance(v, dict) and isinstance(a.get(k), dict) and path + (k,) not in REPLACE:
            merge(a[k], v, path + (k,))
        else:
            a[k] = copy.deepcopy(v)
    return a


def load_config(path=None, preset=None):
    cfg = copy.deepcopy(DEFAULT)
    if preset:
        merge(cfg, PRESETS[preset])
    if path:
        merge(cfg, json.loads(open(path).read()))
    return cfg


def apply_final_meta(cfg, path):
    """jobs.py --stage final writes <list>.meta.json; baseline groups it re-uses with test-time augmentation only
    (baseline_mode reuse_tta) are read from results/cv5_tta."""
    names = json.loads(open(path).read()).get('names') or {}
    reused = {g for g, d in (names.get('baseline_results') or {}).items() if d.rstrip('/').endswith('cv5_tta')}
    n = 0
    for group in list(cfg['formal']['baselines'].values()) + list(cfg['formal'].get('controls', {}).values()):
        for split, spec in list(group.items()):
            if isinstance(spec, str) and spec in reused:
                group[split] = dict(runs=spec, results='results/cv5_tta', file='pred_test_tta.npz', marker='metrics_tta.json'); n += 1
    return n


def add_args(ap):
    ap.add_argument('--config', help='json merged over the default configuration (eval_config.py)')
    ap.add_argument('--preset', choices=sorted(PRESETS), help='old: runs of the first submission, for checks')
    ap.add_argument('--results', help='results directory (default from the configuration; relative to the project root)')
    ap.add_argument('--out', help='output directory (default results/rev_eval)')
    ap.add_argument('--meta', help='metadata samples.csv')
    ap.add_argument('--final_meta', help='final.meta.json of jobs.py (only needed with baseline_mode reuse_tta), e.g. ../queue/lists/final.meta.json')
    ap.add_argument('--split', action='append', default=[], metavar='TAG=PATH', help='override a split file, e.g. sessiondev=cache/splits/x.json')


def from_args(args, root):
    """-> (cfg, results dir, out dir) with paths resolved against the project root."""
    cfg = load_config(args.config, args.preset)
    for kv in args.split:
        k, v = kv.split('=', 1); cfg['splits'][k] = v
    if args.meta: cfg['meta'] = args.meta
    if args.final_meta: apply_final_meta(cfg, root / args.final_meta)
    res = (root / (args.results or cfg['results'])).resolve()
    out = root / (args.out or (cfg['out'] if not args.preset else cfg['out'] + '_' + args.preset))
    return cfg, res, out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); add_args(ap); a = ap.parse_args()
    print(json.dumps(load_config(a.config, a.preset), indent=1))
