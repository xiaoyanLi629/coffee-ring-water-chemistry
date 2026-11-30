#!/usr/bin/env python
"""Dry run of real job lists on the CPU: same ids, dependencies, memory figures, priorities, inputs and output paths, but
every command is replaced by a dummy that only creates the expected files in a sandbox. Several schedulers share the
list; half way all of them are killed (as in a power cycle) and new ones are started with the same lists. Nothing is
trained and nothing is ever powered off.

usage (project root):  python scripts/rev/sched_dummytest.py ../queue/lists/dev.jsonl [more lists] [--dir ../tmp_sched_dummy]

Checked: every job finishes; a job with a done marker at the kill is not started again; interrupted jobs start again and
their old output directory is renamed; nothing runs before its dependencies are finished or twice at a time; per
scheduler never more than --max_per_gpu jobs or more memory than the pretend card holds; and the evaluation scripts
(eval_config.py / eval_common.discover) find every run they expect from the files that were created.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RQ = HERE / 'run_queue.py'
CARD, MARGIN, MAX_PER_GPU = 96000, 3000, 4

DUMMY = r'''
import json, os, random, sys, time
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text())
rec = dict(id=spec['id'], pid=os.getpid(), runner=os.getppid(), gpu=os.environ.get('REV_GPU'), start=time.time())
tag = f"{spec['id']}@{os.getpid()}@{time.time_ns()}"
led = Path(spec['ledger']); (led / (tag + '.start')).write_text(json.dumps(rec))
missing = [n for n in spec['needs'] if not os.path.exists(n)]
if missing:
    sys.exit(f'inputs missing at start: {missing}')
out = Path(spec['out']); out.mkdir(parents=True, exist_ok=True)
(out / 'started').write_text(tag)
time.sleep(random.uniform(0.5, 3.0))
for o in spec['outputs']:
    if isinstance(o, dict):
        d = Path(o['glob']).parent; d.mkdir(parents=True, exist_ok=True)
        for i in range(o['min_count']):
            (d / o['glob'].rsplit('/', 1)[1].replace('*', f'dummy{i}')).write_text('x')
    else:
        Path(o).parent.mkdir(parents=True, exist_ok=True); Path(o).write_text('x')
(led / (tag + '.end')).write_text(json.dumps(dict(rec, end=time.time())))
'''

results = []


def check(name, cond, detail=''):
    results.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name + ('' if cond else f'  :: {str(detail)[-2000:]}'), flush=True)


def build(lists, base):
    """-> jobs of the dummy list; creates the sandbox with placeholders for every input that no listed job produces."""
    jobs = {}
    for p in lists:
        for line in Path(p).read_text().splitlines():
            if line.strip() and not line.startswith('#'):
                j = json.loads(line); jobs.setdefault(j['id'], j)
    work, led, specs = base / 'work', base / 'ledger', base / 'specs'
    for d in (work, led, specs):
        d.mkdir(parents=True, exist_ok=True)
    (work / 'dummy.py').write_text(DUMMY)
    norm = lambda p: os.path.normpath(p)
    produced = set()
    for j in jobs.values():
        for o in j['outputs']:
            produced.add(norm(o['glob'].rsplit('/', 1)[0] if isinstance(o, dict) else o))
        produced.add(norm(j['out']))
    made = set()
    for j in jobs.values():
        for n in j['needs']:
            if norm(n) in produced or norm(n) in made:
                continue
            made.add(norm(n))
            p = Path(norm(work / n))
            assert base in p.parents, f'{j["id"]}: input {n} lies outside the sandbox'
            if p.suffix:
                p.parent.mkdir(parents=True, exist_ok=True); p.write_text('placeholder')
            else:
                p.mkdir(parents=True, exist_ok=True)
    out = []
    for j in jobs.values():
        outputs = [dict(o, min_count=3) if isinstance(o, dict) else o for o in j['outputs']]
        spec = specs / f'{j["id"]}.json'
        spec.write_text(json.dumps(dict(id=j['id'], needs=j['needs'], out=j['out'], outputs=outputs, ledger=str(led))))
        out.append(dict(j, cwd=str(work), outputs=outputs, env={}, cmd=[sys.executable, 'dummy.py', str(spec)]))
    (base / 'list.jsonl').write_text(''.join(json.dumps(j) + '\n' for j in out))
    return {j['id']: j for j in out}


def start_runners(base, n, label):
    argv = [sys.executable, '-u', str(RQ), str(base / 'list.jsonl'), '--queue_dir', str(base / 'queue'), '--safe_root', str(base),
            '--fake_gpus', str(CARD), '--mem_margin', str(MARGIN), '--max_per_gpu', str(MAX_PER_GPU), '--poll', '0.3',
            '--start_gap', '0.01', '--settle', '0.05', '--stale_min', '1', '--status_every', '5', '--min_free_gb', '1',   # 1 min:
            # the shared storage can stall for tens of seconds under this load (the real default is 10 min)
            '--kill_grace', '2', '--stuck_min', '2']
    return [subprocess.Popen(argv, stdout=open(base / f'{label}{k}.log', 'w'), stderr=subprocess.STDOUT) for k in range(n)]


def ledger(base):
    starts, ends = {}, {}
    for p in (base / 'ledger').iterdir():
        tag, kind = p.name.rsplit('.', 1)
        try:
            (starts if kind == 'start' else ends)[tag] = json.loads(p.read_text())
        except ValueError:
            pass                                      # killed while writing this record
    return starts, ends


def check_eval_names(base, jobs):
    """The runs eval_*.py read must be exactly what the lists create (names, seeds, prediction files, markers)."""
    sys.path.insert(0, str(HERE))
    from eval_common import N_FOLDS, discover, run_entry
    from eval_config import load_config
    cfg = load_config()
    res = base / 'work' / 'results' / 'cv5'
    stages = {j['stage'] for j in jobs.values()}
    miss, n = [], 0

    def need(label, spec, part, n_seeds=None, folds=range(N_FOLDS)):
        nonlocal n
        where, runs, fname, marker = run_entry(spec, res, part)
        complete, incomplete = discover(where, runs, fname, folds=folds, marker=marker)
        n += 1
        if not complete or incomplete or (n_seeds and len(complete) != n_seeds):
            miss.append(f'{label}: {spec} {part}: {len(complete)} complete (want {n_seeds or ">=1"}), incomplete {incomplete[:3]}')
    if 'dev' in stages:
        groups = {j['group'] for j in jobs.values() if j['stage'] == 'dev'}
        for fam, cands in cfg['dev']['families'].items():
            for c in cands:
                for tag, part in (('recipe', 'val'), ('sessiondev', 'test')):
                    prefix = cfg['dev']['run'].format(family=fam, cand=c, tag=tag)
                    if any(g.startswith(prefix + '_s') for g in groups):
                        need(f'dev {fam} {c}', prefix, part, cfg['dev']['seeds'])
        wrong = [j['group'] for j in jobs.values() if j['stage'] == 'dev' and j['group'].count('_recipe_s') and (res / j['group'] / f'fold{j["fold"]}' / 'pred_test.npz').exists()]
        check('eval names: recipe development runs create no test predictions', not wrong, wrong[:3])
    if 'final' in stages:
        nested = sorted({j['group'].rsplit('_s', 1)[0] for j in jobs.values() if j['group'].startswith('nested_ours_')})
        for tag in ('recipe', 'session'):
            need(f'ours {tag}', cfg['formal']['ours'][tag], 'test', 5)
            for net, v in cfg['formal']['baselines'].items():
                need(f'{net} {tag}', v[tag], 'test', 5)
                need(f'{net} {tag}', v[tag], 'val', 5)
        have896 = any(j['group'].startswith('abl_896_') for j in jobs.values())
        for lab, v in list(cfg['formal']['controls'].items()) + list(cfg['formal']['ensembles'].items()):
            if lab == '896 input' and not have896:
                continue                              # listed only when the main model is not 896
            for tag, spec in v.items():
                need(f'{lab} {tag}', spec, 'test')
        for name in nested:                           # nested choices: only the folds that differ from the main model
            folds = sorted({j['fold'] for j in jobs.values() if j['group'].rsplit('_s', 1)[0] == name})
            need(name, name, 'test', 5, folds=folds)
    check(f'eval names: all {n} run entries that eval_*.py expect are found complete', n and not miss, miss[:6])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('lists', nargs='+')
    ap.add_argument('--dir', default=str(HERE.parents[2] / 'tmp_sched_dummy'))
    ap.add_argument('--runners', type=int, default=3)
    ap.add_argument('--kill_at', type=float, default=0.4, help='fraction of done jobs at which every scheduler is killed')
    ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    base = Path(a.dir).resolve()
    shutil.rmtree(base, ignore_errors=True)
    jobs = build(a.lists, base)
    done_dir = base / 'queue' / 'done'
    n_done = lambda: len(list(done_dir.glob('*.json'))) if done_dir.is_dir() else 0
    print(f'{len(jobs)} jobs from {len(a.lists)} list(s); {a.runners} schedulers, kill at {a.kill_at:.0%}', flush=True)
    t0 = time.time()
    first = start_runners(base, a.runners, 'before')
    def in_flight():                                   # attempts that have begun to write their output directory and not ended
        names = set(os.listdir(base / 'ledger'))
        count = 0
        for tag in (n[:-6] for n in names if n.endswith('.start') and n[:-6] + '.end' not in names):
            try:
                count += (base / 'work' / jobs[tag.split('@')[0]]['out'] / 'started').read_text() == tag
            except OSError:
                pass
        return count
    while any(p.poll() is None for p in first) and time.time() - t0 < 3600:
        if n_done() >= a.kill_at * len(jobs) and in_flight() >= a.runners:
            break
        time.sleep(0.3)
    for p in first:                                   # power cycle: no signal handler runs, jobs die with their scheduler
        p.send_signal(signal.SIGKILL)
    for p in first:
        p.wait()
    t_kill = time.time()
    time.sleep(1.5)
    done_at_kill = {p.stem for p in done_dir.glob('*.json')}
    starts, ends = ledger(base)
    interrupted = {v['id'] for tag, v in starts.items() if tag not in ends}
    claimed_open = interrupted - done_at_kill
    started_before = {v['id'] for v in starts.values()}
    nonempty = lambda d: d.is_dir() and any(d.iterdir())
    expect_rename = [i for i in claimed_open if nonempty(base / 'work' / jobs[i]['out'])
                     and (jobs[i]['fresh'] is True or not all((base / 'work' / o).exists() for o in jobs[i]['outputs'] if isinstance(o, str)))]
    print(f'killed at {len(done_at_kill)} done jobs after {t_kill - t0:.0f} s; {len(interrupted)} jobs were interrupted', flush=True)
    check('the kill happened in the middle of the list, with jobs in flight', 0 < len(done_at_kill) < len(jobs) and claimed_open, (len(done_at_kill), len(claimed_open)))
    left = subprocess.run(['pgrep', '-af', str(base / 'specs')], capture_output=True, text=True).stdout.strip()
    check('no job process survives the killed schedulers', not left, left[:500])
    second = start_runners(base, a.runners, 'after')                  # the same lists again, new schedulers
    codes = [p.wait(timeout=7200) for p in second]
    print(f'finished after {time.time() - t0:.0f} s', flush=True)
    starts, ends = ledger(base)
    done = {p.stem for p in done_dir.glob('*.json')}
    check('restarted schedulers finish with exit 0', codes == [0] * a.runners, [codes] + [(base / f'after{k}.log').read_text()[-600:] for k in range(a.runners)])
    check(f'all {len(jobs)} jobs done', done == set(jobs), sorted(set(jobs) - done)[:5])
    failed = list((base / 'queue' / 'failed').glob('*.json'))
    check('no failed attempt (every input existed when its job started)', not failed, [p.read_text()[:600] for p in failed[:2]])
    n = Counter(v['id'] for v in starts.values())
    check('a job with a done marker at the kill was not started again', all(n[i] == 1 for i in done_at_kill), [(i, n[i]) for i in done_at_kill if n[i] != 1][:5])
    check(f'every one of the {len(claimed_open)} interrupted jobs ran a second time', all(n[i] == 2 for i in claimed_open), [(i, n[i]) for i in claimed_open if n[i] != 2][:5])
    check('jobs not started before the kill ran exactly once', all(n[i] == 1 for i in jobs if i not in started_before), [(i, n[i]) for i in jobs if i not in started_before and n[i] != 1][:5])
    renamed = [i for i in expect_rename if list((base / 'work' / jobs[i]['out']).parent.glob(Path(jobs[i]['out']).name + '.partial-*'))]
    check(f'half-written output directories of interrupted attempts were renamed, not reused ({len(renamed)} of {len(expect_rename)})',
          expect_rename and renamed == expect_rename, sorted(set(expect_rename) - set(renamed))[:3])
    ok_end = {}
    for tag, v in ends.items():
        ok_end[v['id']] = min(v['end'], ok_end.get(v['id'], 1e18))
    early = [(v['id'], d) for v in starts.values() for d in jobs[v['id']]['deps'] if d in jobs and ok_end.get(d, 1e18) > v['start']]
    check('nothing started before its dependencies were finished', not early, early[:5])
    spans = [(v['start'], ends[tag]['end'] if tag in ends else t_kill, v['id'], v['runner'], v['gpu']) for tag, v in starts.items()]
    by_id = defaultdict(list)
    for s in spans:
        by_id[s[2]].append(s)
    twice = [i for i, v in by_id.items() if any(x[0] < y[1] and y[0] < x[1] for k, x in enumerate(v) for y in v[k + 1:])]
    check('no job ran twice at the same time', not twice, twice[:5])
    events = defaultdict(list)
    for s, e, i, r, g in spans:
        if g:
            events[r, g] += [(s, 1, jobs[i]['gpu_mem']), (e, -1, -jobs[i]['gpu_mem'])]
    worst_n = worst_m = 0
    for ev in events.values():
        cur_n = cur_m = 0
        for _, dn, dm in sorted(ev):
            cur_n += dn; cur_m += dm; worst_n = max(worst_n, cur_n); worst_m = max(worst_m, cur_m)
    check(f'per scheduler and card at most {worst_n} jobs and {worst_m} MiB reserved', worst_n <= MAX_PER_GPU and worst_m <= CARD - MARGIN, (worst_n, worst_m))
    stalls = [l for k in range(a.runners) for l in (base / f'after{k}.log').read_text().splitlines() if 'is abandoned' in l]
    print(f'     claims taken over after the restart: {len(stalls)} (the {len(claimed_open)} interrupted jobs)')
    shares = Counter(v['runner'] for v in starts.values())
    check(f'the work was shared between the schedulers {sorted(shares.values())}', len(shares) >= a.runners, shares)
    check_eval_names(base, jobs)
    r = subprocess.run([sys.executable, str(RQ), str(base / 'list.jsonl'), '--queue_dir', str(base / 'queue'), '--status'], capture_output=True, text=True)
    print(r.stdout)
    bad = [name for name, ok in results if not ok]
    print(f'{len(results) - len(bad)} of {len(results)} checks passed' + (f'; FAILED: {bad}' if bad else ''))
    if not bad and not a.keep:
        shutil.rmtree(base, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
