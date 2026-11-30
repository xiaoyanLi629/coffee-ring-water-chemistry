#!/usr/bin/env python
"""SEM-only inference from the raw instrument images (the protocol described in revision/README.md, 14th revision, section 4.3:
no EDS is needed at test time and the input preprocessing is reproducible).

The script has its own minimal loader. As images it opens only
  CoffeeRing_Crystallization_Dataset/release/raw/Table_*/Sample_*/*_rep/sem.jpg  (checked against release/MD5SUMS first)
  data/Table_*/Sample_*/*_rep/sem.jpg                                              (the project images, only for comparison)
and otherwise only checkpoints, the split file, the phase-centroid files named in the checkpoints and the stored predictions
it is compared with. No EDS map, mask or training-target array is read or built: every file is opened through Python, and an
audit hook refuses any other file below the data, release, mask and cache directories.
Preprocessing (correct_sem_image of dataset_paper/experiment/image_correction.py, git commit 240ef28): grey-scale read;
CLAHE (clip limit 3.0, 8x8 tiles); histogram equalisation of that result; 0.7 x CLAHE + 0.3 x equalised; bilateral filter
(9, 75, 75); then, in memory, JPEG encoding and decoding at OpenCV's default quality, three channels, INTER_AREA resize to
896, ImageNet normalisation; the seed input is all zeros (the model predicts its seeds).
Reports (1) per droplet the mean and maximum grey-level difference between the regenerated and the project image and whether
they are identical; (2) main_recipe_s0 on every fold with the 8-fold augmentation, compared with its stored predictions (in
training-set SDs and mM) and per-salt R^2 (fold mean). Differences beyond the tolerance of protocol 0.3 item 5 (mean 0.02,
maximum 0.5 SD) are reported, not treated as an error.

Writes <rows>/image_compare.json, <rows>/main_recipe_s0/fold{k}/pred_{part}_semonly.npz + done_{part}.json (resumable) and
<out>/sem_only_check.json, .md.   Defaults: rows results/rev_extra/sem_only, out results/rev_eval_extra.

usage (cwd = revision/work):
  formal   : python scripts/rev_extra/sem_only_check.py --device cuda
  self-test: CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 python scripts/rev_extra/sem_only_check.py --selftest --device cpu \
                 --folds 0 --limit 16
The self-test uses validation droplets only and writes below revision/cache/_selftest_extra/.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_ring_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import albumentations as A  # noqa: E402
from albumentations.pytorch import ToTensorV2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                              # revision/work
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from baselines.tta import DIHEDRAL, dihedral  # noqa: E402
from data.constants import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from e2e.model import E2EModel  # noqa: E402
from eval_common import SALTS, fmt, mae_runs, md_table, r2_runs, sha256, to_salts, write_json  # noqa: E402

RUN = 'main_recipe_s0'
SPLIT = 'data/splits/cv5_seed2026.json'
SIZE = 896
BATCH = 8                                                               # batch of the training run's evaluation


class Stop(RuntimeError):
    pass


def check(cond, msg):
    if not cond:
        raise Stop(msg)


def inside(p, d):
    return Path(p).resolve().is_relative_to(Path(d).resolve())


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------- file guard
class Guard:
    """audit hook: below the guarded directories only the listed kinds of files may be opened; every opening is counted."""

    def __init__(self, data_root, release):
        self.data, self.raw = os.path.realpath(data_root), os.path.realpath(release / 'raw')
        self.md5 = os.path.realpath(release / 'MD5SUMS')
        split = os.path.realpath(ROOT / SPLIT)
        guarded = [data_root, release, ROOT.parent / 'droplet_mask', ROOT.parent / 'cache/targets_z3', ROOT.parent / 'cache/targets_z5',
                   ROOT.parent / 'cache/crystal_ds3', ROOT.parent / 'cache/crystal_inputs', Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache')]
        self.guarded = [os.path.realpath(g) + os.sep for g in guarded]
        self.allowed = {split, self.md5}
        self.opened = {'release raw sem.jpg': set(), 'project data sem.jpg': set(), 'split file': set(), 'release MD5SUMS': set()}
        self.split = split

    def __call__(self, event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = os.path.realpath(os.fsdecode(args[0]))
        if not any(p.startswith(g) for g in self.guarded):
            return
        if os.path.basename(p) == 'sem.jpg' and p.startswith(self.raw + os.sep):
            self.opened['release raw sem.jpg'].add(p)
        elif os.path.basename(p) == 'sem.jpg' and p.startswith(self.data + os.sep):
            self.opened['project data sem.jpg'].add(p)
        elif p == self.split:
            self.opened['split file'].add(p)
        elif p == self.md5:
            self.opened['release MD5SUMS'].add(p)
        else:
            raise PermissionError(f'sem_only_check: opening {p} is not allowed (SEM images, MD5SUMS and the split file only)')

    def summary(self):
        return {k: len(v) for k, v in self.opened.items()}


def read_bytes(path):
    with open(path, 'rb') as f:                                         # images are read through Python so that the guard sees them
        return np.frombuffer(f.read(), np.uint8)


# ---------------------------------------------------------------- preprocessing
def correct_sem(gray):
    """correct_sem_image of image_correction.py (commit 240ef28), applied to the grey-scale array."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    equalized = cv2.equalizeHist(enhanced)
    result = cv2.addWeighted(enhanced, 0.7, equalized, 0.3, 0)
    return cv2.bilateralFilter(result, 9, 75, 75)


def regenerate(raw_bytes):
    """raw sem.jpg -> (grey image after correction and a default-quality JPEG round trip in memory, encoded buffer)."""
    gray = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
    check(gray is not None, 'a raw SEM image cannot be decoded')
    ok, buf = cv2.imencode('.jpg', correct_sem(gray))
    check(ok, 'JPEG encoding failed')
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE), buf


_POST = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


def model_input(gray):
    """regenerated grey image -> normalised (3, 896, 896) tensor (same resize and normalisation as the training dataset)."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return _POST(image=cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA))['image']


# ---------------------------------------------------------------- droplets
def droplets(raw_root, fold, part):
    """sample ids and relative directories of one split part: every replicate directory of the part's recipes that holds sem.jpg."""
    with open(ROOT / SPLIT) as f:
        keys = json.load(f)['folds'][fold][part]
    out = []
    for key in keys:
        t, s = int(key[0]), int(key[1])
        d = raw_root / f'Table_{t}' / f'Sample_{s}'
        reps = sorted(r for r in os.listdir(d) if r.endswith('_rep') and (d / r / 'sem.jpg').is_file())
        if len(key) == 3: reps = [r for r in reps if int(r.split('_')[0]) == int(key[2])]
        out += [(f'T{t}_S{s}_{r}', f'Table_{t}/Sample_{s}/{r}') for r in reps]
    return sorted(out)


def check_md5(release, raw_root, rels):
    sums = {}
    for line in (release / 'MD5SUMS').read_text().splitlines():
        h, p = line.split(None, 1)
        sums[p.strip().lstrip('*')] = h
    bad = []
    for rel in rels:
        name = f'raw/{rel}/sem.jpg'
        check(name in sums, f'{name} is not listed in MD5SUMS')
        if hashlib.md5(read_bytes(raw_root / rel / 'sem.jpg').tobytes()).hexdigest() != sums[name]:
            bad.append(name)
    check(not bad, f'MD5 of {len(bad)} raw SEM images differs from MD5SUMS, e.g. {bad[:3]}')
    return dict(n_checked=len(rels), n_listed_sem=sum(1 for p in sums if p.startswith('raw/') and p.endswith('/sem.jpg')), all_match=True)


def compare_images(args, items):
    """-> per-droplet comparison of the regenerated image with the decoded project image."""
    rows = []
    t0 = time.time()
    for n, (sid, rel) in enumerate(items, 1):
        new, buf = regenerate(read_bytes(args.raw_root / rel / 'sem.jpg'))
        stored_bytes = read_bytes(args.data_root / rel / 'sem.jpg')
        old = cv2.imdecode(stored_bytes, cv2.IMREAD_UNCHANGED)
        channels = 1 if old.ndim == 2 else old.shape[2]
        if old.ndim == 3: old = cv2.imdecode(stored_bytes, cv2.IMREAD_GRAYSCALE)
        check(new.shape == old.shape, f'{sid}: regenerated image is {new.shape}, project image {old.shape}')
        d = np.abs(new.astype(np.int16) - old.astype(np.int16))
        rows.append(dict(sample_id=sid, mean_abs_diff=float(d.mean()), max_abs_diff=int(d.max()), identical=bool(not d.any()),
                         same_file_bytes=bool(buf.tobytes() == stored_bytes.tobytes()), stored_channels=int(channels)))
        if n % 100 == 0: print(f'  compared {n}/{len(items)} images ({time.time() - t0:.0f}s)', flush=True)
    return rows


# ---------------------------------------------------------------- model
def build_model(args, fold, dev):
    path = args.results / RUN / f'fold{fold}/best.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    want = dict(fold=fold, split=SPLIT, size=SIZE, seeds='pred', sem_branch=1, map_stats=1, substrate_stats=0, pool_region=0,
                tta=1, amp=1, seed=0)
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    check(not bad, f'{path}: unexpected checkpoint arguments (found, expected): {bad}')
    with open(ROOT / a['proto'].format(fold=fold)) as f:
        ph = json.load(f)
    check([n.split()[0] for n in ph['names']] == ['gypsum', 'halite', 'other'], f'{a["proto"]}: unexpected cluster order')
    model = E2EModel.from_args(a, np.log(np.array(ph['centroids_enrichment'], np.float32)), pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(dev).eval()
    return model, ck, path


@torch.no_grad()
def predict_tta(model, sem, ystats, dev, amp):
    """augmentation mean (mM) as evaluate(tta=True) of src/e2e/train.py: bfloat16 autocast, standardised outputs averaged."""
    x = sem.to(dev)
    inst = torch.zeros((x.shape[0],) + x.shape[-2:], dtype=torch.long, device=dev)
    cs = []
    for k, fl in DIHEDRAL:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bool(amp)):
            o = model(dihedral(x, k, fl), dihedral(inst, k, fl))
        cs.append(o['conc'].float())
    return torch.stack(cs).mean(0).cpu() * ystats[1].cpu() + ystats[0].cpu()


def run_fold(args, fold, dev):
    part = args.part
    out = args.rows / RUN / f'fold{fold}'
    done = out / f'done_{part}.json'
    path = args.results / RUN / f'fold{fold}/best.pt'
    digest = sha256(path)
    if done.is_file() and not args.overwrite:
        old = json.loads(done.read_text())
        check(old['checkpoint_sha256'] == digest and old['limit'] == args.limit, f'{done} was made from another checkpoint or --limit')
        print(f'fold {fold}: finished, skipped', flush=True)
        return
    t0 = time.time()
    items = droplets(args.raw_root, fold, part)
    if args.limit: items = items[:args.limit]
    stored_file = args.results / RUN / f'fold{fold}/pred_{part}.npz'
    with np.load(stored_file) as z:
        where = {str(s): i for i, s in enumerate(z['sample_ids'])}
        ids = [s for s, _ in items]
        check(set(ids) <= set(where) and (args.limit or len(where) == len(ids)), f'{stored_file}: droplets differ from the raw images of the split fold')
        o = [where[s] for s in ids]
        stored, target = z['pred'][o], z['target'][o]
    model, ck, _ = build_model(args, fold, dev)
    pred = []
    for i in range(0, len(items), BATCH):
        sem = torch.stack([model_input(regenerate(read_bytes(args.raw_root / rel / 'sem.jpg'))[0]) for _, rel in items[i:i + BATCH]])
        pred.append(predict_tta(model, sem, ck['ystats'], dev, ck['args']['amp']))
    pred = torch.cat(pred).numpy()
    check(np.isfinite(pred).all(), 'non-finite predictions')
    atomic_npz(out / f'pred_{part}_semonly.npz', pred=pred, pred_stored=stored, target=target, sample_ids=np.array(ids),
               train_sd=ck['ystats'][1].numpy())
    write_json(done, dict(fold=fold, part=part, n=len(ids), limit=args.limit, checkpoint=str(path), checkpoint_sha256=digest, stored=str(stored_file),
                          files_opened_by_this_process=args.guard.summary(),
                          epoch=int(ck['epoch']), device=str(dev), torch=torch.__version__, opencv=cv2.__version__,
                          seconds=round(time.time() - t0, 1), script_sha256=sha256(__file__), created=now()))
    d = np.abs(pred - stored) / ck['ystats'][1].numpy()
    print(f'fold {fold}: n={len(ids)} |SEM-only - stored| mean {d.mean():.5f} SD, max {d.max():.5f} SD ({time.time() - t0:.0f}s)', flush=True)


def summarise(args, images, md5, guard):
    part = args.part
    per_fold, all_d, all_mm, all_salt, r2n, r2s, maen, maes = [], [], [], [], [], [], [], []
    for k in args.folds:
        with np.load(args.rows / RUN / f'fold{k}' / f'pred_{part}_semonly.npz') as z:
            p, s, t, sd = z['pred'].astype(np.float64), z['pred_stored'].astype(np.float64), z['target'].astype(np.float64), z['train_sd'].astype(np.float64)
        diff = np.abs(p - s)
        dsd = diff / sd
        dsalt = np.abs(to_salts(p) - to_salts(s))
        all_d.append(dsd); all_mm.append(diff); all_salt.append(dsalt)
        T = to_salts(t)
        r2n.append(r2_runs(to_salts(p)[None], T)[0]); r2s.append(r2_runs(to_salts(s)[None], T)[0])
        maen.append(mae_runs(to_salts(p)[None], T)[0]); maes.append(mae_runs(to_salts(s)[None], T)[0])
        per_fold.append(dict(fold=k, n=len(p), mean_abs_diff_std=float(dsd.mean()), max_abs_diff_std=float(dsd.max()),
                             max_abs_diff_element_mM=float(diff.max()), within_tolerance=bool(dsd.mean() <= 0.02 and dsd.max() <= 0.5)))
    d, mm, salt = np.concatenate(all_d), np.concatenate(all_mm), np.concatenate(all_salt)
    mean = lambda v: np.mean(v, 0)
    overall = dict(n=int(len(d)), mean_abs_diff_std=float(d.mean()), max_abs_diff_std=float(d.max()),
                   mean_abs_diff_element_mM=float(mm.mean()), max_abs_diff_element_mM=float(mm.max()),
                   salt_mean_abs_diff_mM={n: float(salt[:, j].mean()) for j, n in enumerate(SALTS)},
                   salt_max_abs_diff_mM={n: float(salt[:, j].max()) for j, n in enumerate(SALTS)},
                   tolerance=dict(mean_std=0.02, max_std=0.5), folds_within_tolerance=int(sum(f['within_tolerance'] for f in per_fold)),
                   within_tolerance=bool(all(f['within_tolerance'] for f in per_fold)),
                   R2_sem_only={n: float(mean(r2n)[j]) for j, n in enumerate(SALTS)}, R2_stored={n: float(mean(r2s)[j]) for j, n in enumerate(SALTS)},
                   MAE_sem_only={n: float(mean(maen)[j]) for j, n in enumerate(SALTS)}, MAE_stored={n: float(mean(maes)[j]) for j, n in enumerate(SALTS)})
    mad = np.array([r['mean_abs_diff'] for r in images['rows']])
    img = dict(n=len(mad), mean_abs_grey_diff=float(mad.mean()), largest_droplet_mean=float(mad.max()),
               max_abs_grey_diff=int(max(r['max_abs_diff'] for r in images['rows'])),
               n_identical=int(sum(r['identical'] for r in images['rows'])), n_same_file_bytes=int(sum(r['same_file_bytes'] for r in images['rows'])),
               opencv=images['opencv'])
    res = dict(created=now(), part=part, folds=args.folds, limit=args.limit, run=RUN, md5=md5, images=img, predictions=dict(overall=overall, per_fold=per_fold),
               files_opened_in_guarded_directories=guard.summary(), script_sha256=sha256(__file__))
    o = overall
    md = ['# 仅 SEM 推理核查（第 14 次修订 4.3 节）', '']
    if args.selftest: md += ['**自检输出，只用验证液滴，不是结果。**', '']
    md += [f"原始 SEM 图与 release/MD5SUMS 一致（核对 {md5['n_checked']} 张）。按 correct_sem_image 的步骤从原始图再生输入图，并与项目 data/ 中的图比较解码后的灰度："
           f"{img['n']} 张的平均绝对灰度差为 {img['mean_abs_grey_diff']:.4f}（单张均值最大 {img['largest_droplet_mean']:.4f}），单像素最大差 {img['max_abs_grey_diff']}，"
           f"解码后完全相同 {img['n_identical']} 张，文件字节完全相同 {img['n_same_file_bytes']} 张（OpenCV {img['opencv']}）。", '',
           f"用再生图对 {RUN} 做带 8 倍增强的推理，与已存预测相比（{o['n']} 滴）：以训练集标准差为单位的平均绝对差 {o['mean_abs_diff_std']:.5f}，最大 {o['max_abs_diff_std']:.5f}"
           f"（容差为每折均值不超过 0.02、最大不超过 0.5，{o['folds_within_tolerance']}/{len(per_fold)} 折在容差内）；元素浓度的平均绝对差 {o['mean_abs_diff_element_mM']:.5f} mM，最大 {o['max_abs_diff_element_mM']:.5f} mM。"
           + ('' if o['within_tolerance'] else '差异超出第 0.3 节的容差，大小如上，按规格如实报告。'), '',
           md_table(['盐', 'R2 仅 SEM', 'R2 已存预测', 'MAE 仅 SEM (mM)', 'MAE 已存预测 (mM)', '预测平均差 (mM)', '预测最大差 (mM)'],
                    [[n, fmt(o['R2_sem_only'][n], 4), fmt(o['R2_stored'][n], 4), f"{o['MAE_sem_only'][n]:.4f}", f"{o['MAE_stored'][n]:.4f}",
                      f"{o['salt_mean_abs_diff_mM'][n]:.5f}", f"{o['salt_max_abs_diff_mM'][n]:.5f}"] for n in SALTS]),
           'R2 与 MAE 按折计算后取平均，只含单个模型（种子 0）。', '',
           md_table(['折', '滴数', '平均差 (SD)', '最大差 (SD)', '最大元素差 (mM)', '在容差内'],
                    [[f['fold'], f['n'], f"{f['mean_abs_diff_std']:.5f}", f"{f['max_abs_diff_std']:.5f}", f"{f['max_abs_diff_element_mM']:.5f}",
                      '是' if f['within_tolerance'] else '否'] for f in per_fold]),
           f'脚本每次运行都限制文件访问：数据、发布集、掩膜和缓存目录内只允许打开 sem.jpg、release/MD5SUMS 和划分文件，打开其他文件即报错中止；灰度比较读取原始图与项目图各 {img["n"]} 张。'
           '本次运行在这些目录内打开过：' + '，'.join(f'{k} {v} 个' for k, v in guard.summary().items()) + '（续跑时已完成的步骤不再读图）。没有读取任何 EDS 图或目标数组。', '']
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / 'sem_only_check.json', res)
    tmp = args.out / 'sem_only_check.md.tmp'; tmp.write_text('\n'.join(md) + '\n'); tmp.replace(args.out / 'sem_only_check.md')
    print(f'images: {img}')
    print(f"predictions ({part}): mean {o['mean_abs_diff_std']:.5f} SD, max {o['max_abs_diff_std']:.5f} SD, within tolerance {o['within_tolerance']}")
    print(f'files opened in guarded directories: {guard.summary()}')
    print(f'wrote {args.out}/sem_only_check.json and .md')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--release', default=None, help='default <completed>/CoffeeRing_Crystallization_Dataset/release')
    ap.add_argument('--data', default='data'); ap.add_argument('--results', default='results/cv5')
    ap.add_argument('--rows', default=None); ap.add_argument('--out', default=None)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--device', default='cuda'); ap.add_argument('--threads', type=int, default=16); ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('--selftest', action='store_true', help='validation droplets only, output below revision/cache/_selftest_extra')
    ap.add_argument('--limit', type=int, default=0, help='self-test only: first N droplets of every fold')
    args = ap.parse_args()
    if not args.selftest and (args.limit or sorted(args.folds) != [0, 1, 2, 3, 4]):
        ap.error('--limit and a subset of folds are self-test options')
    args.part = 'val' if args.selftest else 'test'
    release = Path(args.release).resolve() if args.release else (ROOT.parents[2] / 'CoffeeRing_Crystallization_Dataset/release').resolve()
    args.raw_root, args.data_root = release / 'raw', (ROOT / args.data).resolve()
    args.results = (ROOT / args.results).resolve()
    args.rows = (ROOT / args.rows).resolve() if args.rows else (SELFTEST / 'sem_only' if args.selftest else ROOT / 'results/rev_extra/sem_only')
    args.out = (ROOT / args.out).resolve() if args.out else (SELFTEST / 'rev_eval_extra' if args.selftest else ROOT / 'results/rev_eval_extra')
    if args.selftest and not (inside(args.rows, SELFTEST) and inside(args.out, SELFTEST)):
        ap.error(f'self-test output must lie below {SELFTEST}')
    if not args.selftest and not (inside(args.rows, ROOT / 'results/rev_extra') and inside(args.out, ROOT / 'results/rev_eval_extra')):
        ap.error('formal output must lie below results/rev_extra and results/rev_eval_extra')
    dev = torch.device(args.device)
    cv2.setNumThreads(min(args.threads, 16))                            # the filters give the same result with any thread count
    if dev.type == 'cpu':
        torch.set_num_threads(min(args.threads, 16))
    else:
        check(torch.cuda.is_available(), 'no GPU available')
    args.guard = guard = Guard(args.data_root, release)
    sys.addaudithook(guard)
    print(f'sem_only_check: part={args.part} folds={args.folds} device={dev} release={release}', flush=True)

    per_fold = {k: droplets(args.raw_root, k, args.part)[:args.limit or None] for k in args.folds}
    items = sorted(x for k in args.folds for x in per_fold[k])
    if not args.selftest:                                               # the test folds are disjoint and cover all droplets
        check(len(set(items)) == len(items), 'a droplet appears in two folds')
        check(len(items) == 625, f'expected 625 test droplets over the 5 folds, found {len(items)}')
    items = sorted(set(items))                                          # validation folds overlap (self-test with several folds)
    t0 = time.time()
    md5 = check_md5(release, args.raw_root, [rel for _, rel in items])       # protocol: before anything else is done with them
    print(f'MD5 check passed: {md5} ({time.time() - t0:.0f}s)', flush=True)
    f = args.rows / f'image_compare{"_val" if args.selftest else ""}.json'
    images = json.loads(f.read_text()) if f.is_file() and not args.overwrite else None
    if images is None or [r['sample_id'] for r in images['rows']] != [s for s, _ in items]:
        images = dict(opencv=cv2.__version__, script_sha256=sha256(__file__), created=now(), rows=compare_images(args, items))
        write_json(f, images)
    for k in args.folds:
        run_fold(args, k, dev)
    summarise(args, images, md5, guard)


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr, flush=True); sys.exit(1)
