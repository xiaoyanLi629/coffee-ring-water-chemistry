#!/usr/bin/env python
"""Inference and training cost (the protocol described in revision/README.md, 14th revision, section 4.4).

Timing, on one GPU used by nothing else, batch size 1, SEM frames of fold-0 training droplets of the recipe split (drawn
from all of them with a fixed seed), 10 warm-up calls, then 100 timed images; precision as in the evaluation of each model:
  main model main_recipe_s0 (896): one forward; 8-transform augmentation; the 7-run ensemble (main_recipe_s0-s2 and
  main_recipe_tv_s0-s3, members run one after another), augmented as evaluated and, for reference, without augmentation;
  all 11 baselines at their formal input size, one forward and 8-transform augmentation (bfloat16 autocast);
  the staged pipeline of the first submission (stage 1 448, stage 2 224; float32), one forward and augmented.
A timed call starts with the input tensor on the device and ends with the concentrations (mM) in host memory. Reported:
median and interquartile range (ms), parameter counts (also U-Net and SEM branch), peak allocated / reserved GPU memory of
that object alone. Preprocessing (decode, enhancement filters, JPEG round trip, resize and normalisation of the raw SEM
image) is timed separately on the CPU with 1 and with --cv_threads OpenCV threads. Training time per fold: epoch seconds
from the formal train.log files, job wall time from revision/queue/done, and the number of queue jobs that shared the GPU.

Writes one JSON per object to <rows>/ (finished objects are skipped) and <out>/cost_rev.json, .md.
Defaults: rows results/rev_extra/cost, out results/rev_eval_extra.

usage (cwd = revision/work):
  formal   : CUDA_VISIBLE_DEVICES=0 python scripts/rev_extra/cost_rev.py --device cuda        (run last, GPU to itself)
  self-test: CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 python scripts/rev_extra/cost_rev.py --selftest --device cpu
"""
import argparse
import ast
import datetime
import gc
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_ring_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')                # so that CUDA and nvidia-smi number the cards alike

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import albumentations as A  # noqa: E402
from albumentations.pytorch import ToTensorV2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                              # revision/work
REV = ROOT.parent
SELFTEST = (REV / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from baselines.tta import DIHEDRAL, dihedral, predict  # noqa: E402
from baselines.models.unet_baseline import UNetBaseline  # noqa: E402
from cbm.model import ConceptRegressor  # noqa: E402
from data.constants import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from e2e.model import E2EModel  # noqa: E402
from eval_common import md_table, sha256, write_json  # noqa: E402
from eval_config import LABEL, NETS, load_config  # noqa: E402

SPLIT = 'data/splits/cv5_seed2026.json'
MAIN_RUN = 'main_recipe_s0'
STAGE1 = 'unet_pc448_reg'
STAGE2 = 'step3_unet_pc448_reg'
DROPLET_SEED = 20261129                                                  # draw of the timed fold-0 training droplets
EPOCH_LINE = re.compile(r'^ep\s+(\d+)\s.*\s(\d+(?:\.\d+)?)s(?: \*)?\s*$')


class Stop(RuntimeError):
    pass


def check(cond, msg):
    if not cond:
        raise Stop(msg)


def inside(p, d):
    return Path(p).resolve().is_relative_to(Path(d).resolve())


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def quart(x):
    q = np.percentile(np.asarray(x, float), [25, 50, 75])
    return dict(median=float(q[1]), q25=float(q[0]), q75=float(q[2]), mean=float(np.mean(x)), n=len(x))


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


# ---------------------------------------------------------------- GPU exclusivity
def smi(query, kind='gpu', device=None):
    cmd = ['nvidia-smi', f'--query-{kind}={query}', '--format=csv,noheader,nounits'] + (['-i', device] if device else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    check(r.returncode == 0, f'nvidia-smi failed: {r.stderr.strip()}')
    return [l.strip() for l in r.stdout.splitlines() if l.strip()]


def gpu_state():
    """state of the card that CUDA device 0 of this process will be; call before CUDA is initialised."""
    dev = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
    name, used, util, driver = [v.strip() for v in smi('name,memory.used,utilization.gpu,driver_version', device=dev)[0].split(',')]
    apps = smi('pid,used_memory', kind='compute-apps', device=dev)
    return dict(device=dev, name=name, memory_used_MiB=int(float(used)), utilisation_percent=util, driver=driver, compute_apps=apps)


def check_idle(args, when):
    """gpu_state() plus the idle rule (no compute process listed, at most 1000 MiB in use); stops unless --allow_shared."""
    s = gpu_state()
    s['busy'] = bool(s['compute_apps']) or s['memory_used_MiB'] > 1000
    print(f'GPU {when}: {s}', flush=True)
    check(not s['busy'] or args.allow_shared, f'the GPU is not idle ({when}): {s}; the specification requires a card to itself')
    return s


# ---------------------------------------------------------------- inputs
def train_droplets(data_root, n):
    """n fold-0 training droplets drawn without replacement from all of them (fixed seed), in the drawn order. The time of the
    end-to-end model grows with the number of crystals, so the first n of the sorted list (Tables 1 and 2 only) would not do."""
    keys = json.loads((ROOT / SPLIT).read_text())['folds'][0]['train']
    out = []
    for t, s in sorted((int(k[0]), int(k[1])) for k in keys):
        d = data_root / f'Table_{t}' / f'Sample_{s}'
        out += [f'Table_{t}/Sample_{s}/{r}' for r in sorted(os.listdir(d)) if r.endswith('_rep') and (d / r / 'sem.jpg').is_file()]
    check(len(out) >= n, f'only {len(out)} training droplets in fold 0, {n} needed')
    return [out[i] for i in np.random.default_rng(DROPLET_SEED).permutation(len(out))[:n]]


_POST = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
_SEM = {}


def sem_inputs(data_root, rels, size):
    """list of (1,3,size,size) tensors, made like the dataset of the runs."""
    key = (size, len(rels))
    if key not in _SEM:
        out = []
        for rel in rels:
            im = cv2.imread(str(data_root / rel / 'sem.jpg'))
            check(im is not None, f'cannot read {rel}/sem.jpg')
            rgb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)
            out.append(_POST(image=rgb)['image'][None])
        _SEM[key] = out
    return _SEM[key]


# ---------------------------------------------------------------- models and their calls (as in the evaluation code)
def load_e2e(results, run, dev):
    path = results / run / 'fold0/best.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    check(a['size'] == 896 and a['seeds'] == 'pred' and a['sem_branch'] == 1 and a['map_stats'] == 1 and a['substrate_stats'] == 0
          and a['pool_region'] == 0 and a['amp'] == 1 and a['fold'] == 0, f'{path}: unexpected arguments of the main model')
    ph = json.loads((ROOT / a['proto'].format(fold=0)).read_text())
    model = E2EModel.from_args(a, np.log(np.array(ph['centroids_enrichment'], np.float32)), pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    return model.to(dev).eval(), [y.to(dev) for y in ck['ystats']]


def e2e_call(model, ystats, tta, dev):
    ym, ys = ystats

    def one(x):
        inst = torch.zeros((x.shape[0],) + x.shape[-2:], dtype=torch.long, device=x.device)
        cs, ms = [], []
        for k, fl in (DIHEDRAL if tta else DIHEDRAL[:1]):
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                o = model(dihedral(x, k, fl), dihedral(inst, k, fl))
            cs.append(o['conc'].float())
            m = o['maps']
            if fl: m = torch.flip(m, (-1,))
            ms.append(torch.rot90(m, -k, (-2, -1)))
        if tta:
            _maps = torch.stack(ms).mean(0)                              # the evaluation averages the maps as well
        return torch.stack(cs).mean(0) * ys + ym
    return one


def baseline_info(results, run):
    """backbone and input size of a baseline run, from the argument line of its fold-0 train.log."""
    line = None
    with open(results / run / 'fold0/train.log') as f:
        for l in f:
            if l.startswith('args {'): line = l
    check(line is not None, f'{run}: no argument line in fold0/train.log')
    a = ast.literal_eval(line[5:].strip())
    return a['backbone'], int(a['size'])


def load_baseline(results, run, dev):
    bb, size = baseline_info(results, run)
    kw = dict(img_size=size) if 'vit' in bb or 'swin' in bb else {}
    model = timm.create_model(bb, pretrained=False, num_classes=7, drop_rate=0.2, **kw)
    ck = torch.load(results / run / 'fold0/best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    return model.to(dev).eval(), [y.to(dev) for y in ck['ystats']], bb, size


def baseline_call(model, ystats, tta, dev):
    mu, sd = ystats

    def one(x):
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            out = predict(model, x, tta)[1]
        return out * sd + mu
    return one


def load_staged(old, dev):
    s1 = torch.load(old / STAGE1 / 'fold0/best.pt', map_location='cpu', weights_only=False)
    net = UNetBaseline(pretrained=False, encoder=s1['args']['encoder'], in_channels=3)
    net.load_state_dict(s1['state_dict'], strict=True)
    s2 = torch.load(old / STAGE2 / 'fold0/best.pt', map_location='cpu', weights_only=False)
    reg = ConceptRegressor(use_sem=s2['use_sem'], concept_channels=s2['concept_channels'], pretrained=False)
    reg.load_state_dict(s2['state_dict'], strict=True)
    return net.to(dev).eval(), reg.to(dev).eval()


def staged_call(net, reg, tta):
    def one(x):
        x448, x224 = x
        out = []
        for k, fl in (DIHEDRAL if tta else DIHEDRAL[:1]):
            m = F.avg_pool2d(net(dihedral(x448, k, fl))['element_maps'].clamp(0, 1), 2)
            m = (m * 255).round().clamp(max=255) / 255.0
            out.append(reg(dihedral(x224, k, fl), torch.cat([m, torch.zeros_like(m)], 1)))
        return torch.stack(out).mean(0)
    return one


# ---------------------------------------------------------------- timing
def to_dev(x, dev):
    return tuple(t.to(dev) for t in x) if isinstance(x, tuple) else x.to(dev)


@torch.no_grad()
def time_call(call, inputs, args, dev):
    sync = (lambda: torch.cuda.synchronize()) if dev.type == 'cuda' else (lambda: None)
    for i in range(args.warmup):
        call(to_dev(inputs[i % len(inputs)], dev)).cpu()
    ms = []
    for i in range(args.n):
        x = to_dev(inputs[args.warmup + i], dev)
        sync()
        t0 = time.perf_counter()
        y = call(x).cpu()
        sync()
        ms.append(1000 * (time.perf_counter() - t0))
        check(torch.isfinite(y).all(), 'non-finite output during timing')
    return ms


def settings(args, dev):
    return dict(device=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else None, n=args.n, warmup=args.warmup,
                torch=torch.__version__, timm=timm.__version__, script_sha256=sha256(__file__))


def timed_object(args, dev, key, meta, build):
    """one table row: build() loads the model(s) and returns (call, inputs, parameter dict). Skipped if already done."""
    f = args.rows / f'time_{key}.json'
    want = settings(args, dev)
    if f.is_file() and not args.overwrite:
        old = json.loads(f.read_text())
        if old['settings'] == want:
            print(f'{key}: finished, skipped', flush=True)
            return old
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    t0 = time.time()
    call, inputs, params = build()
    ms = time_call(call, inputs, args, dev)
    row = dict(key=key, **meta, params=params, ms=quart(ms), ms_per_image=[round(v, 4) for v in ms], settings=want,
               gpu_busy_before=args.gpu_busy, created=now())                # True only for rows timed under --allow_shared
    if dev.type == 'cuda':
        row.update(peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2 ** 20, peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2 ** 20,
                   allocated_before_loading_MiB=before / 2 ** 20)
    del call, inputs
    gc.collect()
    write_json(f, row)
    print(f"{key}: median {row['ms']['median']:.2f} ms [{row['ms']['q25']:.2f}, {row['ms']['q75']:.2f}]"
          + (f", peak {row['peak_allocated_MiB']:.0f} MiB" if dev.type == 'cuda' else '') + f' ({time.time() - t0:.0f}s)', flush=True)
    return row


def time_models(args, dev, cfg):
    rels = train_droplets(args.data_root, args.warmup + args.n)
    rows = []

    def main_params(m):
        total = n_params(m)
        parts = dict(unet=n_params(m.unet), sem_backbone=n_params(m.sem_branch), sem_projection=n_params(m.sem_proj))
        return dict(total=total, **parts, other=total - sum(parts.values()))

    for tta in (False, True):
        def build(tta=tta):
            m, y = load_e2e(args.results, MAIN_RUN, dev)
            return e2e_call(m, y, tta, dev), sem_inputs(args.data_root, rels, 896), main_params(m)
        rows.append(timed_object(args, dev, f"main_{'tta8' if tta else 'single'}",
                                 dict(model='本模型（单个）', runs=[MAIN_RUN], size=896, precision='bfloat16 autocast (_rest float32)', tta=8 if tta else 1), build))
    members = cfg['formal']['ensembles']['Ours, 7-run ensemble']['recipe']
    check(len(members) == 7, f'unexpected ensemble members {members}')
    for tta in (True, False):
        def build(tta=tta):
            loaded = [load_e2e(args.results, r, dev) for r in members]
            calls = [e2e_call(m, y, tta, dev) for m, y in loaded]
            params = dict(total=sum(n_params(m) for m, _ in loaded), members=len(loaded), per_member=main_params(loaded[0][0]))
            return (lambda x: torch.stack([c(x) for c in calls]).mean(0)), sem_inputs(args.data_root, rels, 896), params
        rows.append(timed_object(args, dev, f"ensemble7_{'tta8' if tta else 'single'}",
                                 dict(model='本模型 7 次集成（顺序执行）', runs=members, size=896, precision='bfloat16 autocast (_rest float32)', tta=8 if tta else 1), build))
    for net in NETS:
        prefix = cfg['formal']['baselines'][net]['recipe']
        run = f'{prefix}_s0'
        bb, size = baseline_info(args.results, run)
        for tta in (False, True):
            def build(tta=tta, run=run):
                m, y, _, size = load_baseline(args.results, run, dev)
                return baseline_call(m, y, tta, dev), sem_inputs(args.data_root, rels, size), dict(total=n_params(m))
            rows.append(timed_object(args, dev, f"base_{net}_{'tta8' if tta else 'single'}",
                                     dict(model=LABEL[net], backbone=bb, runs=[run], size=size, precision='bfloat16 autocast', tta=8 if tta else 1), build))
    for tta in (False, True):
        def build(tta=tta):
            net, reg = load_staged(args.old, dev)
            inputs = list(zip(sem_inputs(args.data_root, rels, 448), sem_inputs(args.data_root, rels, 224)))
            return staged_call(net, reg, tta), inputs, dict(total=n_params(net) + n_params(reg), stage1_unet=n_params(net), stage2=n_params(reg),
                                                            stage2_sem_backbone=n_params(reg.sem_backbone))
        rows.append(timed_object(args, dev, f"staged_{'tta8' if tta else 'single'}",
                                 dict(model='分阶段流程（第一次投稿）', runs=[STAGE1, STAGE2], size='448 + 224', precision='float32（GPU 卷积为 PyTorch 默认的 TF32）',
                                      tta=8 if tta else 1), build))
    return rows


# ---------------------------------------------------------------- preprocessing on the CPU
def time_preprocessing(args):
    f = args.rows / 'preprocessing.json'
    want = dict(n=args.n, warmup=args.warmup, cv_threads=[1, args.cv_threads], script_sha256=sha256(__file__), opencv=cv2.__version__)
    if f.is_file() and not args.overwrite:
        old = json.loads(f.read_text())
        if old['settings'] == want:
            print('preprocessing: finished, skipped', flush=True)
            return old
    rels = train_droplets(args.data_root, args.warmup + args.n)
    raw = []
    for rel in rels:                                                     # file reading is not timed (it measures the storage)
        with open(args.raw_root / rel / 'sem.jpg', 'rb') as fh:
            raw.append(np.frombuffer(fh.read(), np.uint8))
    steps = ['decode', 'enhancement', 'jpeg_round_trip', 'resize_normalise_896', 'resize_normalise_448', 'resize_normalise_224']
    out = {}
    before = cv2.getNumThreads()
    for threads in want['cv_threads']:
        cv2.setNumThreads(threads)
        T = {s: [] for s in steps}
        for i, buf in enumerate(raw):
            t = [time.perf_counter()]
            gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE); t.append(time.perf_counter())
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            result = cv2.addWeighted(enhanced, 0.7, cv2.equalizeHist(enhanced), 0.3, 0)
            denoised = cv2.bilateralFilter(result, 9, 75, 75); t.append(time.perf_counter())
            dec = cv2.imdecode(cv2.imencode('.jpg', denoised)[1], cv2.IMREAD_GRAYSCALE); t.append(time.perf_counter())
            for size in (896, 448, 224):
                _POST(image=cv2.resize(cv2.cvtColor(dec, cv2.COLOR_GRAY2RGB), (size, size), interpolation=cv2.INTER_AREA)); t.append(time.perf_counter())
            if i >= args.warmup:
                for j, s in enumerate(steps):
                    T[s].append(1000 * (t[j + 1] - t[j]))
        common = np.array(T['decode']) + T['enhancement'] + T['jpeg_round_trip']
        out[str(threads)] = dict(steps={s: quart(v) for s, v in T.items()},
                                 total_main_896=quart(common + T['resize_normalise_896']), total_baseline_448=quart(common + T['resize_normalise_448']),
                                 total_staged_448_224=quart(common + T['resize_normalise_448'] + np.array(T['resize_normalise_224'])))
        print(f"preprocessing, {threads} OpenCV thread(s): main model input median {out[str(threads)]['total_main_896']['median']:.1f} ms", flush=True)
    cv2.setNumThreads(before)
    cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), None) if os.path.isfile('/proc/cpuinfo') else None
    res = dict(settings=want, cpu=cpu, raw_image_size='2560 x 1920', by_threads=out, droplets=rels[args.warmup:], created=now())
    write_json(f, res)
    return res


# ---------------------------------------------------------------- training time of the formal runs
def parse_epochs(path):
    """seconds of the epochs of the last complete attempt in a train.log; only epoch lines are looked at."""
    ep = {}
    with open(path) as f:
        for line in f:
            if not line.startswith('ep '):
                continue
            m = EPOCH_LINE.match(line.rstrip('\n'))
            if m:
                k = int(m.group(1))
                if k == 1: ep = {}
                ep[k] = float(m.group(2))
    return [ep[k] for k in sorted(ep)]


def read_all(fn, items):
    """fn over items in 32 threads (many small files on slow shared storage)."""
    with ThreadPoolExecutor(32) as pool:
        return list(pool.map(fn, items))


def queue_records(queue):
    out = {}
    for j in read_all(lambda f: json.loads(f.read_text()), sorted((queue / 'done').glob('*.json'))):
        if 'seconds' not in j or 'time' not in j or not j['seconds']:
            continue
        end = datetime.datetime.strptime(j['time'], '%Y-%m-%d %H:%M:%S').timestamp()
        out[j['id']] = dict(host=j['runner'].rsplit('-', 2)[0], gpu=j.get('gpu'), start=end - j['seconds'], end=end, seconds=j['seconds'])
    return out


def gpu_names(queue):
    out = {}
    for f in sorted((queue / 'logs').glob('runner_*.log')):
        host = f.name[len('runner_'):].split('_')[0]
        with open(f) as fh:
            for line in fh:
                m = re.search(r'gpu True (.+)$', line.strip())
                if m: out[host] = m.group(1); break
    return out


def sharing(rec, groups):
    """time-weighted mean number of queue jobs (the job itself included) on the same card while it ran."""
    same = groups[(rec['host'], rec['gpu'])]
    return sum(max(0.0, min(rec['end'], o['end']) - max(rec['start'], o['start'])) for o in same) / max(rec['end'] - rec['start'], 1e-9)


def training_time(args, cfg):
    queue = args.queue
    recs = queue_records(queue)
    cards = {}
    for r in recs.values():
        cards.setdefault((r['host'], r['gpu']), []).append(r)
    names = gpu_names(queue)
    f = cfg['formal']
    groups = [('本模型，按配方', 'e2e', f['ours']['recipe']), ('本模型，按天留出', 'e2e', f['ours']['session']),
              ('本模型，训练加验证（集成成员）', 'e2e', f['ours']['recipe'] + '_tv')]
    for net in NETS:
        for split, lab in (('recipe', '按配方'), ('session', '按天留出')):
            groups.append((f'{LABEL[net]}，{lab}', 'base', f['baselines'][net][split]))
    for label, v in f['ensembles'].items():
        for p in sorted({re.sub(r'_s\d+$', '', r) for r in v['recipe'] if '_tv_' in r and not r.startswith('main_')}):
            groups.append((f'{label.split(",")[0]}，训练加验证', 'base', p))
    runs = sorted(os.listdir(args.results))
    table, perfold = [], []
    logs = [args.results / r / f'fold{k}/train.log' for _, _, prefix in groups for r in runs
            if re.fullmatch(re.escape(prefix) + r'_s\d+', r) for k in range(5)]
    epochs = dict(zip(logs, read_all(lambda p: parse_epochs(p) if p.is_file() else None, logs)))
    print(f'read {len(recs)} queue records and {len(logs)} training logs', flush=True)
    for label, kind, prefix in groups:
        mine = [r for r in runs if re.fullmatch(re.escape(prefix) + r'_s\d+', r)]
        rows = []
        for run in mine:
            for k in range(5):
                sec = epochs[args.results / run / f'fold{k}/train.log']
                if not sec:
                    continue
                rec = recs.get(f'final.{kind}.{run}.f{k}')
                row = dict(group=label, run=run, fold=k, epochs=len(sec), epoch_seconds_median=float(np.median(sec)), train_minutes=sum(sec) / 60,
                           job_minutes=None if rec is None else rec['seconds'] / 60, jobs_on_card=None if rec is None else sharing(rec, cards),
                           gpu=None if rec is None else names.get(rec['host']))
                rows.append(row)
        if not rows:
            table.append(dict(group=label, prefix=prefix, n_fold_runs=0))
            continue
        col = lambda key: [r[key] for r in rows if r[key] is not None]
        table.append(dict(group=label, prefix=prefix, runs=mine, n_fold_runs=len(rows), epochs=sorted({r['epochs'] for r in rows}),
                          seconds_per_epoch=quart(col('epoch_seconds_median')), train_minutes_per_fold=quart(col('train_minutes')),
                          job_minutes_per_fold=quart(col('job_minutes')) if col('job_minutes') else None,
                          jobs_on_card=quart(col('jobs_on_card')) if col('jobs_on_card') else None,
                          jobs_on_card_range=[min(col('jobs_on_card')), max(col('jobs_on_card'))] if col('jobs_on_card') else None,
                          gpus=sorted({r['gpu'] for r in rows if r['gpu']})))
        perfold += rows
    missing = sum(1 for r in perfold if r['job_minutes'] is None)
    return dict(table=table, per_fold=perfold, n_without_queue_record=missing, queue=str(queue),
                note='train_minutes = sum of the epoch seconds in train.log (training and per-epoch validation, without start-up and the final '
                     'evaluation); job_minutes = wall time of the queue job; jobs_on_card = time-weighted number of finished queue jobs on the same '
                     'card, the job itself included (failed or abandoned attempts are not counted)')


# ---------------------------------------------------------------- report
def report(args, rows, pre, train, gpu):
    res = dict(created=now(), selftest=args.selftest, gpu_before=gpu.get('before'), gpu_before_models=gpu.get('before_models'),
               gpu_after=gpu.get('after'), timing=rows, preprocessing=pre,
               training={k: v for k, v in train.items()}, script_sha256=sha256(__file__))
    write_json(args.out / 'cost_rev.json', res)
    ms = lambda q: f"{q['median']:.1f} [{q['q25']:.1f}, {q['q75']:.1f}]"
    md = ['# 推理与训练成本（第 14 次修订 4.4 节）', '']
    if args.selftest: md += ['**自检输出（CPU、少量图像），时间数字无意义。**', '']
    card = rows[0]['settings']['gpu'] or 'CPU'
    shared = [r['key'] for r in rows if r.get('gpu_busy_before')]
    occupancy = '' if not rows[0]['settings']['gpu'] else (
        f"有 {len(shared)} 个对象是在该卡并非独占时计时的（使用了 --allow_shared），时间数字受其他任务影响：{'、'.join(shared)}。" if shared else
        '开始计时前检查过该卡没有列出其他计算进程且显存占用不超过 1000 MiB。')
    md += [f'## 推理耗时', '', f'设备 {card}，批大小 1，第 0 折训练液滴（固定种子 {DROPLET_SEED} 从该折全部训练液滴中无放回抽取）预热 {args.warmup} 次后计时 {args.n} 张。'
           '计时从输入张量在设备上开始，到浓度回到内存结束，不含读图和预处理。' + occupancy, '',
           md_table(['对象', '输入', '增强', '精度', '参数量 (百万)', '单张耗时 ms，中位数 [四分位距]', '峰值显存 MiB（分配 / 保留）'],
                    [[r['model'], r['size'], f"{r['tta']} 倍" if r['tta'] > 1 else '无', r['precision'], f"{r['params']['total'] / 1e6:.2f}", ms(r['ms']),
                      f"{r['peak_allocated_MiB']:.0f} / {r['peak_reserved_MiB']:.0f}" if 'peak_allocated_MiB' in r else '--'] for r in rows])]
    p = rows[0]['params']
    md += [f"本模型单个模型的参数量为 {p['total'] / 1e6:.2f} 百万，其中 U-Net {p['unet'] / 1e6:.2f} 百万，SEM 分支主干 {p['sem_backbone'] / 1e6:.2f} 百万，"
           f"SEM 分支投影层 {p['sem_projection'] / 1e6:.2f} 百万，其余部分 {p['other'] / 1e6:.2f} 百万。7 次集成的参数量是单个模型的 7 倍。", '',
           '## 预处理（CPU）', '', f"处理器 {pre['cpu']}。原始 SEM 图 {pre['raw_image_size']}，读盘时间不计。单位 ms，中位数 [四分位距]。", '',
           md_table(['步骤'] + [f'OpenCV {t} 线程' for t in pre['by_threads']],
                    [[name] + [ms(pre['by_threads'][t]['steps'][key]) for t in pre['by_threads']] for key, name in
                     [('decode', '解码（灰度）'), ('enhancement', 'CLAHE、直方图均衡、加权与双边滤波'), ('jpeg_round_trip', 'JPEG 编解码'),
                      ('resize_normalise_896', '缩放到 896 并归一化'), ('resize_normalise_448', '缩放到 448 并归一化'), ('resize_normalise_224', '缩放到 224 并归一化')]] +
                    [[name] + [ms(pre['by_threads'][t][key]) for t in pre['by_threads']] for key, name in
                     [('total_main_896', '合计：本模型输入'), ('total_baseline_448', '合计：448 输入'), ('total_staged_448_224', '合计：分阶段流程输入')]]),
           '## 训练耗时（正式运行的 train.log 与队列记录）', '']
    body = []
    for t in train['table']:
        if not t['n_fold_runs']:
            body.append([t['group'], 0] + ['--'] * 5); continue
        body.append([t['group'], t['n_fold_runs'], '/'.join(map(str, t['epochs'])), ms(t['seconds_per_epoch']), ms(t['train_minutes_per_fold']),
                     ms(t['job_minutes_per_fold']) if t['job_minutes_per_fold'] else '--',
                     f"{t['jobs_on_card']['median']:.1f}（{t['jobs_on_card_range'][0]:.1f} 至 {t['jobs_on_card_range'][1]:.1f}）" if t['jobs_on_card'] else '--'])
    cards = sorted({g for t in train['table'] for g in t.get('gpus', [])})
    md += [md_table(['组', '折运行数', '轮数', '每轮秒数', '每折训练分钟（各轮合计）', '每折任务总分钟', '同卡并行任务数，中位数（范围）'], body),
           f"训练用显卡：{'，'.join(cards) if cards else '未能查到'}。每轮秒数和分钟数是在多个任务共用一张卡的条件下得到的，不能当作独占单卡的训练耗时。"
           '每折训练分钟是 train.log 中各轮用时之和，不含启动和最后的评价；任务总分钟取自队列完成记录。并行任务数按同一张卡上已完成任务的时间重叠计算，含任务本身，失败或被放弃的尝试未计入。'
           + (f"有 {train['n_without_queue_record']} 个折运行没有队列记录。" if train['n_without_queue_record'] else ''), '']
    tmp = args.out / 'cost_rev.md.tmp'; tmp.write_text('\n'.join(md) + '\n'); tmp.replace(args.out / 'cost_rev.md')
    print(f'wrote {args.out}/cost_rev.json and .md')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default='results/cv5'); ap.add_argument('--old', default='../../results/cv5')
    ap.add_argument('--data', default='data'); ap.add_argument('--release', default=None); ap.add_argument('--queue', default='../queue')
    ap.add_argument('--rows', default=None); ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--n', type=int, default=100); ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--parts', nargs='+', default=['models', 'preprocess', 'training'], choices=['models', 'preprocess', 'training'],
                    help='parts to (re)measure; the report needs all three, measured now or earlier')
    ap.add_argument('--cv_threads', type=int, default=16); ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--allow_shared', action='store_true', help='time although the GPU is not idle (the output records it)')
    ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('--selftest', action='store_true', help='CPU, few images, output below revision/cache/_selftest_extra')
    args = ap.parse_args()
    if args.selftest:
        args.n, args.warmup = min(args.n, 2), min(args.warmup, 1)
    elif (args.n, args.warmup) != (100, 10) or ('models' in args.parts and args.device != 'cuda'):
        ap.error('the specification is a GPU, 10 warm-up calls and 100 timed images; other settings are self-test options')
    args.results, args.old = (ROOT / args.results).resolve(), (ROOT / args.old).resolve()
    args.data_root = (ROOT / args.data).resolve()
    args.raw_root = (Path(args.release).resolve() if args.release else (ROOT.parents[2] / 'CoffeeRing_Crystallization_Dataset/release').resolve()) / 'raw'
    args.queue = (ROOT / args.queue).resolve()
    args.rows = (ROOT / args.rows).resolve() if args.rows else (SELFTEST / 'cost' if args.selftest else ROOT / 'results/rev_extra/cost')
    args.out = (ROOT / args.out).resolve() if args.out else (SELFTEST / 'rev_eval_extra' if args.selftest else ROOT / 'results/rev_eval_extra')
    if args.selftest and not (inside(args.rows, SELFTEST) and inside(args.out, SELFTEST)):
        ap.error(f'self-test output must lie below {SELFTEST}')
    if not args.selftest and not (inside(args.rows, ROOT / 'results/rev_extra') and inside(args.out, ROOT / 'results/rev_eval_extra')):
        ap.error('formal output must lie below results/rev_extra and results/rev_eval_extra')
    args.rows.mkdir(parents=True, exist_ok=True); args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    gpu = {}
    args.gpu_busy = False
    timing_gpu = 'models' in args.parts and args.device.startswith('cuda')
    if timing_gpu:
        gpu['before'] = check_idle(args, 'at the start')                 # fail early; checked again right before the timing
    dev = torch.device(args.device)
    torch.set_num_threads(min(args.threads, 16))
    cv2.setNumThreads(0)
    if 'training' in args.parts:
        write_json(args.rows / 'training.json', training_time(args, cfg))
        print('training times extracted', flush=True)
    if 'preprocess' in args.parts:
        time_preprocessing(args)
    if 'models' in args.parts:
        if timing_gpu:
            gpu['before_models'] = check_idle(args, 'before the model timing')    # the two parts above take minutes and use no GPU
            args.gpu_busy = gpu['before']['busy'] or gpu['before_models']['busy']
            check(torch.cuda.is_available(), 'no GPU available')                  # first CUDA call of this process
        rows = time_models(args, dev, cfg)
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
            gpu['after'] = dict(compute_apps=smi('pid,used_memory', kind='compute-apps', device=gpu['before']['device']),
                                memory_used_MiB=int(float(smi('memory.used', device=gpu['before']['device'])[0])),
                                own_reserved_MiB=torch.cuda.memory_reserved() / 2 ** 20)
        write_json(args.rows / 'models.json', dict(order=[r['key'] for r in rows], gpu=gpu,
                                                   droplets=train_droplets(args.data_root, args.warmup + args.n)[args.warmup:]))
    need = [args.rows / 'models.json', args.rows / 'preprocessing.json', args.rows / 'training.json']
    if not all(f.is_file() for f in need):
        print(f'report not written yet, missing {[f.name for f in need if not f.is_file()]}')
        return
    index = json.loads(need[0].read_text())
    rows = [json.loads((args.rows / f'time_{k}.json').read_text()) for k in index['order']]
    report(args, rows, json.loads(need[1].read_text()), json.loads(need[2].read_text()), index['gpu'])


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr, flush=True); sys.exit(1)
