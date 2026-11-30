#!/usr/bin/env python
"""Tests of scripts/rev/run_queue.py and run_queue.sh with dummy CPU jobs (no GPU, nothing is ever powered off:
every shutdown command used here is a harmless stand-in that only writes a marker file).

usage (project root):  python scripts/rev/sched_selftest.py [--dir ../tmp_sched_selftest] [--only A,C] [--keep]
The test directory must lie on the shared storage inside revision/ so that the claim files are tested on the real file system.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RQ = HERE / 'run_queue.py'
SH = HERE / 'run_queue.sh'
PY = sys.executable

DUMMY = r'''
import argparse, json, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--id'); ap.add_argument('--out'); ap.add_argument('--sleep', type=float, default=0.3)
ap.add_argument('--fail_first', type=int, default=0); ap.add_argument('--oom_first', type=int, default=0)
ap.add_argument('--no_output', type=int, default=0); ap.add_argument('--need', action='append', default=[])
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / 'started').write_text('x')
attempts = Path('attempts'); attempts.mkdir(exist_ok=True)
n = len(list(attempts.glob(a.id + '.*')))
(attempts / f'{a.id}.{time.time_ns()}.{os.getpid()}').write_text('')
for f in a.need:
    assert Path(f).exists(), f'dependency output {f} missing'
rec = dict(id=a.id, pid=os.getpid(), gpu=os.environ.get('REV_GPU'), cvd=os.environ.get('CUDA_VISIBLE_DEVICES'), start=time.time(),
           hf=os.environ.get('HF_HUB_OFFLINE'), omp=os.environ.get('OMP_NUM_THREADS'))
time.sleep(a.sleep)
rec['end'] = time.time()
runs = Path('runs'); runs.mkdir(exist_ok=True)
(runs / f'{a.id}.{os.getpid()}.json').write_text(json.dumps(rec))
if n < a.oom_first:
    sys.exit('RuntimeError: CUDA out of memory. Tried to allocate 2 GiB')
if n < a.fail_first:
    sys.exit('deliberate failure')
if not a.no_output:
    (out / 'metrics.json').write_text('{}')
'''

FAST = ['--poll', '0.5', '--start_gap', '0.05', '--settle', '0.3', '--kill_grace', '2', '--shutdown_delay', '0.5',
        '--status_every', '1', '--min_free_gb', '1', '--mem_margin', '1000']
results = []


def check(name, cond, detail=''):
    results.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name + ('' if cond else f'  :: {str(detail)[-2500:]}'), flush=True)


class T:
    def __init__(self, base, name):
        self.d = base / name
        shutil.rmtree(self.d, ignore_errors=True)
        (self.d / 'work').mkdir(parents=True)
        self.w, self.q = self.d / 'work', self.d / 'queue'
        (self.w / 'dummy.py').write_text(DUMMY)
        self.jobs = []

    def job(self, id, mem=0, deps=(), prio=3, timeout=5, args=(), out=None, needs=(), fresh=True, outputs=None, exe=PY, stage='test'):
        out = out or f'out/{id}'
        cmd = [exe, 'dummy.py', '--id', id, '--out', out] + [str(x) for x in args]
        self.jobs.append(dict(id=id, stage=stage, kind='dummy', group=id, fold=0, cwd=str(self.w), cmd=cmd, env={}, out=out, done=f'done/{id}.json',
                              outputs=outputs or [f'{out}/metrics.json'], needs=list(needs), deps=list(deps), gpu_mem=mem, timeout_min=timeout,
                              fresh=fresh, priority=prio))

    def write(self, name='list.jsonl'):
        (self.d / name).write_text('# test list\n' + ''.join(json.dumps(j) + '\n' for j in self.jobs))
        return str(self.d / name)

    def argv(self, *extra):
        return [PY, '-u', str(RQ), str(self.d / 'list.jsonl'), '--queue_dir', str(self.q), '--safe_root', str(self.d)] + FAST + list(extra)

    def run(self, *extra, timeout=240):
        self.write()
        r = subprocess.run(self.argv(*extra), capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr

    def popen(self, *extra, log='runner.log'):
        f = open(self.d / log, 'w')
        return subprocess.Popen(self.argv(*extra), stdout=f, stderr=subprocess.STDOUT, text=True)

    def runs(self):
        return [json.loads(p.read_text()) for p in (self.w / 'runs').glob('*.json')]

    def attempts(self, id):
        return len(list((self.w / 'attempts').glob(id + '.*')))

    def done(self):
        return {p.stem for p in (self.q / 'done').glob('*.json')}

    def fails(self, id):
        return [json.loads(p.read_text()) for p in sorted((self.q / 'failed').glob(id + '.g*.json'))]

    def log(self, name='runner.log'):
        return (self.d / name).read_text()


def wait_for(cond, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.2)
    return False


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False


def peak(runs, key):
    """Largest sum of key(run) over runs that overlap in time, per GPU."""
    best = Counter()
    for r in runs:
        cur = Counter()
        for o in runs:
            if o['gpu'] == r['gpu'] and o['start'] <= r['start'] < o['end']:
                cur[o['gpu']] += key(o)
        for g, v in cur.items():
            best[g] = max(best[g], v)
    return best


def test_A(base):
    """dependencies, GPU memory and slot limits, CPU slot, priority, environment, shutdown stand-in after completion"""
    t = T(base, 'A')
    t.job('pre', mem=8000, prio=0, args=['--sleep', 1.5])
    t.job('seed', mem=0, deps=['pre'], prio=1, args=['--sleep', 1, '--need', 'out/pre/metrics.json'])
    for i in range(10):
        t.job(f'small{i}', mem=10000, deps=['seed'] if i < 3 else [], args=['--sleep', 3] + (['--need', 'out/seed/metrics.json'] if i < 3 else []))
    for i in range(3):
        t.job(f'big{i}', mem=35000, prio=2, args=['--sleep', 3])
    for i in range(3):
        t.job(f'cpu{i}', mem=0, args=['--sleep', 1])
    marker = t.d / 'poweroff'
    rc, out = t.run('--fake_gpus', '48000,96000', '--max_per_gpu', '4', '--shutdown', '1', '--shutdown_cmd', f'touch {marker}')
    R = t.runs(); mem = {j['id']: j['gpu_mem'] for j in t.jobs}
    check('A all jobs done, exit 0', rc == 0 and len(t.done()) == len(t.jobs), out)
    check('A every job ran exactly once', sorted(Counter(r['id'] for r in R).values()) == [1] * len(t.jobs), Counter(r['id'] for r in R))
    gpu = [r for r in R if r['gpu'] != '']
    pm = peak(gpu, lambda r: mem[r['id']]); pn = peak(gpu, lambda r: 1)
    check('A reserved memory stays within card size - margin', pm['0'] <= 47000 and pm['1'] <= 95000, pm)
    check('A at most 4 jobs per GPU, and concurrency really used', max(pn.values()) <= 4 and max(pn.values()) >= 3, pn)
    cpu = [r for r in R if r['gpu'] == '']
    check('A CPU jobs one at a time', max(peak(cpu, lambda r: 1).values()) == 1 and len(cpu) == 4)
    by = {r['id']: r for r in R}
    check('A dependencies respected', by['seed']['start'] >= by['pre']['end'] and all(by[f'small{i}']['start'] >= by['seed']['end'] for i in range(3)))
    check('A priority: pretraining and large jobs start before ordinary ones', by['pre']['start'] <= min(r['start'] for r in R) + 0.01 and
          max(by[f'big{i}']['start'] for i in range(2)) < max(by[f'small{i}']['start'] for i in range(3, 10)))
    check('A environment: offline HF, OMP threads, no real GPU under --fake_gpus', all(r['hf'] == '1' and r['omp'] and r['cvd'] == '' for r in R), R[:1])
    check('A shutdown command run after completion', marker.exists(), out)
    check('A summary and status files written', list((t.q / 'summary').glob('*.txt')) and list((t.q / 'status').glob('*.txt')))
    rc, out = t.run('--fake_gpus', '48000,96000')
    check('A second start skips finished jobs', rc == 0 and len(t.runs()) == len(t.jobs) and 'different command' not in out, out)
    t.jobs[0]['cmd'] = t.jobs[0]['cmd'] + ['--sleep', '0.1']
    rc, out = t.run('--fake_gpus', '48000,96000')
    check('A a done job whose command changed in the list is reported, not silently accepted or rerun', rc == 0 and len(t.runs()) == len(t.jobs)
          and 'different command' in out and 'pre' in out, out)


def test_B(base):
    """failure handling: retry once, give up, blocked dependants, timeout, missing outputs, out-of-memory, unsafe paths, partial outputs"""
    t = T(base, 'B')
    outside = Path(tempfile.mkdtemp(prefix='outside_', dir=base))      # outside the safe root t.d, still inside --dir
    (outside / 'precious').write_text('keep me')
    (t.w / 'link_outside').symlink_to(outside)
    t.job('flaky', args=['--fail_first', 1])
    t.job('broken', args=['--fail_first', 9])
    t.job('child', deps=['broken'])
    t.job('grandchild', deps=['child'])
    t.job('slow', args=['--sleep', 60], timeout=0.03)
    t.job('silent', args=['--no_output', 1])
    t.job('oom', mem=10000, args=['--oom_first', 1])
    t.job('unsafe_abs', out=str(outside))
    t.job('unsafe_link', out='link_outside')
    t.job('unsafe_dots', out=os.path.relpath(outside, t.w))
    t.job('partial', args=[])
    t.job('resume', fresh='incomplete')
    t.job('keepdir', fresh='incomplete', outputs=['out/keepdir/metrics.json', 'out/keepdir/meta.json'])
    t.job('needs_missing', needs=['no/such/file'])
    for name, files in (('partial', ['old.txt', 'metrics.json']), ('resume', ['old.txt']), ('keepdir', ['old.txt', 'metrics.json', 'meta.json'])):
        d = t.w / 'out' / name; d.mkdir(parents=True)
        for f in files:
            (d / f).write_text('old')
    t0 = time.time()
    rc, out = t.run('--stuck_min', '0.1', '--fake_gpus', '96000')
    done = t.done()
    check('B exit code 10 and the runner stops by itself', rc == 10 and time.time() - t0 < 120, out)
    check('B a job that fails once is retried and finishes', 'flaky' in done and t.attempts('flaky') == 2 and len(t.fails('flaky')) == 1, out)
    check('B a job that keeps failing is tried exactly twice', 'broken' not in done and t.attempts('broken') == 2 and len(t.fails('broken')) == 2)
    check('B dependants of a failed job are blocked and never run', t.attempts('child') == 0 and t.attempts('grandchild') == 0)
    check('B timeout kills the job (twice) ', t.attempts('slow') == 2 and all('timeout' in f['reason'] for f in t.fails('slow')), t.fails('slow'))
    left = subprocess.run(['pgrep', '-af', f'dummy.py --id slow --out out/slow'], capture_output=True, text=True).stdout
    check('B no process of the timed-out job survives', not left.strip(), left)
    check('B exit code 0 without outputs counts as failure', 'silent' not in done and 'outputs missing' in t.fails('silent')[0]['reason'])
    f = t.fails('oom')
    check('B out-of-memory is recognised, the retry reserves the whole card', 'oom' in done and f and f[0]['oom'] and 'reserve 95000 MiB' in (t.q / 'logs/jobs/oom.g2.log').read_text(), f)
    check('B outputs outside the safe root are refused before anything runs', all(t.attempts(i) == 0 and 'refused' in t.fails(i)[0]['reason'] for i in ('unsafe_abs', 'unsafe_link', 'unsafe_dots')))
    check('B the outside directory is untouched', sorted(p.name for p in outside.iterdir()) == ['precious'] and not list(outside.parent.glob(outside.name + '.partial*')))
    names = lambda i: sorted(p.name for p in (t.w / 'out').glob(i + '*'))
    check('B fresh: the old output directory is renamed, not deleted', 'partial' in done and len(names('partial')) == 2 and (t.w / 'out' / names('partial')[1] / 'old.txt').exists() and not (t.w / 'out/partial/old.txt').exists(), names('partial'))
    check('B fresh=incomplete: an incomplete directory is renamed', len(names('resume')) == 2 and not (t.w / 'out/resume/old.txt').exists(), names('resume'))
    check('B fresh=incomplete: a complete directory is left in place', names('keepdir') == ['keepdir'] and (t.w / 'out/keepdir/old.txt').exists() and 'keepdir' in done, names('keepdir'))
    check('B missing input that nobody produces: stops as stuck', 'needs_missing' not in done and 'stuck' in out and 'no/such/file' in out, out)
    rc, out = t.run('--status', '--fake_gpus', '96000')
    check('B --status lists failed and blocked jobs', rc == 0 and 'failed  broken' in out and 'blocked' in out, out)
    n_before = t.attempts('broken')
    rc, out = t.run('--reset_failed', '^(broken|child)$')
    check('B --reset_failed clears the records', rc == 0 and not t.fails('broken') and 'reset broken' in out, out)
    rc, out = t.run('--stuck_min', '0.02', '--fake_gpus', '96000')
    check('B a reset job runs again', t.attempts('broken') == n_before + 2, out)
    (t.w / 'out/silent').mkdir(parents=True, exist_ok=True); (t.w / 'out/silent/metrics.json').write_text('{}')
    rc, out = t.run('--adopt')
    check('B --adopt marks a job whose outputs exist', rc == 0 and 'silent' in t.done() and 'adopted silent' in out, out)
    (t.w / 'out/silent/metrics.json').unlink()
    rc, out = t.run('--dry_run')
    check('B a done marker without its output is not trusted', 'done marker but misses' in out, out)
    shutil.rmtree(outside, ignore_errors=True)


def test_B2(base):
    """after an out-of-memory failure the retry has a card to itself, also when the estimate says that others would fit"""
    t = T(base, 'B2')
    t.job('oom', mem=10000, prio=0, args=['--oom_first', 1, '--sleep', 1.5])
    for i in range(14):
        t.job(f'n{i}', mem=10000, args=['--sleep', 0.8])
    rc, out = t.run('--fake_gpus', '96000', '--max_per_gpu', '4')
    R = t.runs()
    retry = max((r for r in R if r['id'] == 'oom'), key=lambda r: r['start'])
    over = [r['id'] for r in R if r is not retry and r['id'] != 'oom' and r['start'] < retry['end'] and retry['start'] < r['end']]
    check('B2 every job finishes', rc == 0 and len(t.done()) == 15, out)
    check('B2 nothing shares the card with the retry after out-of-memory', not over and t.attempts('oom') == 2, over)


def test_B3(base):
    """jobs that end at once (refused) while the pause between starts is longer than --stuck_min do not count as stuck"""
    t = T(base, 'B3')
    for i in range(3):
        t.job(f'bad{i}', prio=0, out='..')                  # resolves to the safe root itself: refused
    t.job('good')
    rc, out = t.run('--start_gap', '2', '--stuck_min', '0.02', '--fake_gpus', '96000')
    check('B3 every ready job is attempted before the runner stops', rc == 10 and 'good' in t.done() and all(len(t.fails(f'bad{i}')) == 2 for i in range(3))
          and 'stuck' not in out, out)


def test_C(base, n_runners=4, n_jobs=60):
    """several runners on the same list at the same time: every job runs exactly once"""
    t = T(base, 'C')
    for i in range(10):
        t.job(f'p{i}', prio=0, mem=1000, args=['--sleep', 0.5])
    for i in range(n_jobs):
        t.job(f'j{i}', mem=1000, deps=[f'p{i % 10}'], args=['--sleep', 0.4 + (i % 3) * 0.4, '--need', f'out/p{i % 10}/metrics.json'])
    t.write()
    before = set(os.listdir(t.d))
    procs = [t.popen('--fake_gpus', '96000', '--stale_min', '1', log=f'runner{k}.log') for k in range(n_runners)]
    codes = [p.wait(timeout=420) for p in procs]
    R = t.runs(); c = Counter(r['id'] for r in R)
    logs = [t.log(f'runner{k}.log') for k in range(n_runners)]
    check(f'C {n_runners} runners finish with exit 0', codes == [0] * n_runners, [codes] + [l[-800:] for l in logs])
    check('C all jobs done', len(t.done()) == len(t.jobs), len(t.done()))
    check('C no job ran twice', len(c) == len(t.jobs) and max(c.values()) == 1 and all(t.attempts(j['id']) == 1 for j in t.jobs), c.most_common(5))
    share = [sum(1 for l in x.splitlines() if ' start ' in l) for x in logs]
    check(f'C the work is shared between the runners {share}', sum(share) == len(t.jobs) and sum(s > 0 for s in share) >= 2, share)
    print('     claims lost in races:', sum(x.count('lost to another runner') for x in logs))


def test_D(base):
    """a runner and its jobs vanish (instance gone): another runner takes over after the heartbeat is stale"""
    t = T(base, 'D')
    t.job('long', mem=1000, args=['--sleep', 6])
    t.write()
    a = t.popen('--fake_gpus', '96000', '--stale_min', '0.1', log='a.log')
    ok = wait_for(lambda: (t.w / 'out/long/started').exists() and 'start long' in t.log('a.log'))
    pid = int(t.log('a.log').split('pid ')[1].split(')')[0])
    os.kill(a.pid, signal.SIGKILL); a.wait()              # only the scheduler is killed
    check('D the job process dies with its scheduler (no orphan keeps writing)', wait_for(lambda: not alive(pid), 5))
    t0 = time.time()
    rc, out = t.run('--fake_gpus', '96000', '--stale_min', '0.1')
    check('D job taken over after the runner died', ok and rc == 0 and 'taking over' in out and 'long' in t.done(), out)
    check('D takeover waits for the stale time and is not counted as a failure', time.time() - t0 >= 6 and not t.fails('long'), time.time() - t0)


def test_E(base):
    """a frozen runner loses its job to another one and kills its own copy when it wakes up (fencing)"""
    t = T(base, 'E')
    t.job('long', mem=1000, args=['--sleep', 25])
    t.write()
    a = t.popen('--fake_gpus', '96000', '--stale_min', '0.1', log='a.log')
    wait_for(lambda: 'start long' in t.log('a.log'))
    os.kill(a.pid, signal.SIGSTOP)
    b = t.popen('--fake_gpus', '96000', '--stale_min', '0.1', log='b.log')
    took = wait_for(lambda: 'start long' in t.log('b.log'))
    os.kill(a.pid, signal.SIGCONT)
    ra, rb = a.wait(timeout=120), b.wait(timeout=120)
    check('E second runner takes the job of the frozen one', took and 'taking over' in t.log('b.log'), t.log('b.log'))
    check('E the woken runner kills its copy and writes no marker', 'another runner took this job over' in t.log('a.log') and 'done  long' not in t.log('a.log'), t.log('a.log'))
    done = json.loads((t.q / 'done/long.json').read_text())
    check('E exactly one finished run, marked by the second runner', rb == 0 and ra == 0 and len(t.runs()) == 1 and done['gen'] == 2, (ra, rb, done, len(t.runs())))


def test_F(base):
    """SIGTERM: jobs killed, claims released, exit 130, no power-off; a waiting runner picks the job up at once"""
    t = T(base, 'F')
    t.job('long', mem=1000, args=['--sleep', 8])
    t.write()
    marker = t.d / 'poweroff'
    a = t.popen('--fake_gpus', '96000', '--shutdown', '1', '--shutdown_cmd', f'touch {marker}', log='a.log')
    wait_for(lambda: 'start long' in t.log('a.log') and (t.w / 'out/long/started').exists())
    pid = int(t.log('a.log').split('pid ')[1].split(')')[0])
    a.send_signal(signal.SIGTERM)
    rc = a.wait(timeout=60)
    check('F SIGTERM gives exit 130 and no power-off', rc == 130 and not marker.exists(), t.log('a.log'))
    check('F the job process is gone and the claim released', wait_for(lambda: not Path(f'/proc/{pid}').exists(), 5) and (t.q / 'claims/long.g1.released').exists())
    t0 = time.time()
    rc, out = t.run('--fake_gpus', '96000', '--stale_min', '10')
    check('F the next runner starts the released job immediately', rc == 0 and time.time() - t0 < 60 and t.fails('long') == [], out)


def test_G(base):
    """power-off paths with stand-in commands; protection of the shared machine; idle exit; filters"""
    t = T(base, 'G')
    t.job('x', exe='/no/such/python')
    marker = t.d / 'poweroff'
    rc, out = t.run('--shutdown', '1', '--shutdown_cmd', f'touch {marker}', '--fake_gpus', '96000')
    check('G preflight failure: exit 11 and power-off', rc == 11 and marker.exists() and 'not executable' in out, out)
    t = T(base, 'G0'); t.job('x')
    fake = t.d / 'fake_shutdown'; fake.write_text(f'touch {t.d}/poweroff\n'); fake.chmod(0o755)     # no "#!" line, like AutoDL's
    rc, out = t.run('--shutdown', '1', '--shutdown_cmd', str(fake), '--fake_gpus', '96000')
    check('G a shutdown script without a "#!" line is run', rc == 0 and (t.d / 'poweroff').exists(), out)
    sys.path.insert(0, str(HERE))
    import run_queue as rq
    calls = []
    real_run = rq.subprocess.run
    done_ok = subprocess.CompletedProcess([], 0)
    rq.subprocess.run = lambda *a, **k: calls.append(a) or done_ok   # nothing can be executed while the real command is tested
    try:
        for cmd in ('/usr/bin/shutdown', 'shutdown -h now', 'bash -c /usr/bin/shutdown', '/sbin/poweroff', 'sh -c "sleep 1; shutdown -h now"'):
            ns = rq.parser().parse_args(['l', '--shutdown', '1', '--shutdown_cmd', cmd, '--shutdown_delay', '0'])
            r = rq.Runner(ns, {}, None)
            protected = rq.protected_host
            r.power_off()
            rq.protected_host = lambda: True
            r.power_off()
            rq.protected_host = protected
        on_shared = rq.protected_host()
    finally:
        rq.subprocess.run = real_run
    expected = 0 if on_shared else 5
    check(f'G real power-off commands are refused on the protected host (this host protected: {on_shared})', len(calls) == expected, calls)
    check('G power-off detection', all(rq.is_power_cmd(c) for c in ('/usr/bin/shutdown', 'shutdown', 'sh -c "sleep 1; shutdown -h now"', '/opt/x/reboot'))
          and not any(rq.is_power_cmd(c) for c in ('touch /tmp/x/poweroff', 'echo /data/shutdown', 'touch marker')))
    if on_shared:
        t = T(base, 'G2'); t.job('gpujob', mem=1000)
        rc, out = t.run()
        check('G GPU jobs are refused on the shared machine', rc == 11 and 'no GPU jobs here' in out and t.attempts('gpujob') == 0, out)
        t.job('cpujob'); rc, out = t.run('--cpu_only', '--stuck_min', '0.05')
        check('G --cpu_only runs just the CPU jobs', t.done() == {'cpujob'} and t.attempts('gpujob') == 0 and rc == 0, (rc, out))
    t = T(base, 'G3')
    t.job('long', mem=1000, args=['--sleep', 20]); t.job('other', mem=1000, args=['--sleep', 0.2])
    t.write()
    a = t.popen('--fake_gpus', '96000', '--only', '^long$', log='a.log')
    wait_for(lambda: 'start long' in t.log('a.log'))
    rc, out = t.run('--fake_gpus', '96000', '--idle_exit_min', '0.02')
    check('G --idle_exit_min: leaves when only other runners can progress', rc == 10 and 'idle for' in out and 'long' not in t.done() and 'other' in t.done(), out)
    rc, out = t.run('--fake_gpus', '96000')
    check('G by default a runner waits for jobs held by others', rc == 0 and 'long' in t.done(), out)
    a.wait(timeout=60)
    check('G --only restricts what a runner starts', 'start other' not in t.log('a.log'), t.log('a.log'))


def test_H(base):
    """run_queue.sh: plan, argument validation, watchdog, fallback power-off, background mode (stand-in commands only)"""
    t = T(base, 'H')
    t.job('long', args=['--sleep', 9])
    t.write()
    env = dict(os.environ, PY=PY, GRACE='1', PIDFILE=str(t.d / 'watchdog.pid'), LOCKFILE=str(t.d / 'runner.lock'))
    sh = ['bash', str(SH), '--queue_dir', str(t.q)]
    run = lambda *a, e=env: subprocess.run(sh + list(a), capture_output=True, text=True, env=e, timeout=200)
    on_shared = 'PROTECTED-HOST-ID' in os.uname().nodename
    if on_shared:
        for cmd in ('/usr/bin/shutdown', 'shutdown -h now', 'sh -c /sbin/poweroff'):
            r = run('--print_plan', str(t.d / 'list.jsonl'), e=dict(env, SHUTDOWN_CMD=cmd))
            check(f'H on the shared machine the power-off ({cmd}) and the bootstrap are disabled', r.returncode == 0 and 'shutdown  0 ' in r.stdout and 'bootstrap 0' in r.stdout and 'protected 1' in r.stdout, r.stdout + r.stderr)
        r = run('--print_plan', str(t.d / 'list.jsonl'), e=dict(env, SHUTDOWN_CMD=f'touch {t.d}/poweroff'))
        check('H a stand-in command is not mistaken for a power-off', 'shutdown  1 ' in r.stdout, r.stdout + r.stderr)
    r = run('--shutdown_cmd', f'touch {t.d}/never', str(t.d / 'list.jsonl'), '--no_such_option')
    check('H a bad option stops before the watchdog is armed', r.returncode == 2 and not (t.d / 'watchdog.pid').exists() and not (t.d / 'never').exists(), r.stdout + r.stderr)
    marker = t.d / 'poweroff'
    opts = FAST + ['--safe_root', str(t.d)]
    r = run('--shutdown', '1', '--max_hours', '0.001', '--bootstrap', '0', '--shutdown_cmd', f'touch {marker}', str(t.d / 'list.jsonl'), *opts)
    log = ''.join(p.read_text() for p in (t.q / 'logs').glob('runner_*.log'))
    check('H watchdog fires at the time limit while a job still runs', 'watchdog: 0.001h reached' in log and marker.exists() and r.returncode == 0, log + r.stderr)
    check('H the scheduler and the script then power off as well', 'powering off in' in log and 'fallback power-off' in log, log)
    shutil.rmtree(t.q); marker.unlink(); shutil.rmtree(t.w / 'out')
    r = run('--shutdown', '1', '--max_hours', '1', '--bootstrap', '0', '--bg', '--shutdown_cmd', f'touch {marker}', str(t.d / 'list.jsonl'), *opts)
    quick = r.returncode == 0 and 'background' in r.stdout
    ok = wait_for(marker.exists, 60)
    wd = (t.d / 'watchdog.pid').read_text().strip()
    check('H --bg returns at once, the queue runs and powers off', quick and ok and (t.q / 'done/long.json').exists(), r.stdout + r.stderr)
    alive = Path(f'/proc/{wd}').exists()
    if alive:
        os.killpg(int(wd), signal.SIGKILL)
    check('H the watchdog is a separate process group', alive)
    wait_for(lambda: subprocess.run(['flock', '-n', env['LOCKFILE'], 'true']).returncode == 0, 30)
    r = run('--shutdown', '0', '--bootstrap', '0', str(t.d / 'list.jsonl'), *opts)
    check('H --shutdown 0 arms no watchdog and does not power off', r.returncode == 0 and 'watchdog armed' not in r.stdout and '--shutdown 0: the instance stays on' in r.stdout, r.stdout)


def test_H2(base):
    """run_queue.sh: one per instance; a scheduler stopped by hand does not power off and leaves the watchdog; restart"""
    t = T(base, 'H2')
    t.job('long', args=['--sleep', 8])
    t.write()
    marker = t.d / 'poweroff'
    env = dict(os.environ, PY=PY, GRACE='1', PIDFILE=str(t.d / 'watchdog.pid'), LOCKFILE=str(t.d / 'runner.lock'))
    argv = ['bash', str(SH), '--queue_dir', str(t.q), '--shutdown', '1', '--max_hours', '1', '--bootstrap', '0', '--shutdown_cmd', f'touch {marker}',
            str(t.d / 'list.jsonl'), *FAST, '--safe_root', str(t.d), '--stale_min', '0.1']
    run = lambda a: subprocess.run(a, capture_output=True, text=True, env=env, timeout=200)
    r = run(argv[:2] + ['--bg'] + argv[2:])
    logs = lambda: ''.join(p.read_text() for p in (t.q / 'logs').glob('runner_*.log'))
    started = wait_for(lambda: 'start long' in logs() and (t.w / 'out/long/started').exists())
    wd = (t.d / 'watchdog.pid').read_text().strip()
    r1, r2 = run(argv), run(argv[:2] + ['--bg'] + argv[2:])
    check('H2 a second run_queue.sh on the same instance is refused (foreground and --bg)', started and r1.returncode == 2 and r2.returncode == 2 and
          'another run_queue.sh' in r1.stderr and 'another run_queue.sh' in r2.stderr and (t.d / 'watchdog.pid').read_text().strip() == wd, r1.stderr + r2.stderr)
    me = [int(p) for p in subprocess.run(['pgrep', '-f', f'run_queue.py {t.d}/list.jsonl'], capture_output=True, text=True).stdout.split()]
    pid = int(logs().split('pid ')[1].split(')')[0])
    for p in me:
        os.kill(p, signal.SIGTERM)
    stopped = wait_for(lambda: 'not powering off; the watchdog stays armed' in logs(), 30)
    check('H2 stopped by hand: exit 130, no power-off, watchdog still armed, job gone', len(me) == 1 and stopped and not marker.exists() and alive(int(wd))
          and wait_for(lambda: not alive(pid), 5), logs())
    free = wait_for(lambda: subprocess.run(['flock', '-n', env['LOCKFILE'], 'true']).returncode == 0, 15)
    r = run(argv)                                                  # the same command again, as after a power cycle
    wd2 = (t.d / 'watchdog.pid').read_text().strip()
    check('H2 the same command resumes, replaces the watchdog and powers off at the end', free and r.returncode == 0 and 'replaced the watchdog' in r.stdout
          and not alive(int(wd)) and wd2 != wd and marker.exists() and (t.q / 'done/long.json').exists() and t.attempts('long') == 2, r.stdout + r.stderr)
    if alive(int(wd2)):
        os.killpg(int(wd2), signal.SIGKILL)


def test_I(base):
    """shared storage errors: the runner keeps its job and carries on when the storage works again; after --io_grace_min it gives up"""
    t = T(base, 'I')
    t.job('long', mem=1000, args=['--sleep', 4]); t.job('next', mem=1000, deps=['long'])
    t.write()
    a = t.popen('--fake_gpus', '96000', log='a.log')
    wait_for(lambda: 'start long' in t.log('a.log') and (t.w / 'out/long/started').exists())
    d, bak = t.q / 'failed', t.q / 'failed.bak'
    d.rename(bak); d.write_text('')                       # listing this "directory" now raises OSError
    broke = wait_for(lambda: 'storage error' in t.log('a.log'), 60)
    d.unlink(); bak.rename(d)
    rc = a.wait(timeout=120)
    check('I a storage error is survived and every job still finishes once', broke and rc == 0 and t.done() == {'long', 'next'} and t.attempts('long') == 1, t.log('a.log'))
    t = T(base, 'I2'); t.job('long', mem=1000, args=['--sleep', 60]); t.write()
    marker = t.d / 'poweroff'
    a = t.popen('--fake_gpus', '96000', '--io_grace_min', '0.05', '--shutdown', '1', '--shutdown_cmd', f'touch {marker}', log='a.log')
    wait_for(lambda: 'start long' in t.log('a.log') and (t.w / 'out/long/started').exists())
    pid = int(t.log('a.log').split('pid ')[1].split(')')[0])
    d = t.q / 'failed'; d.rename(t.q / 'failed.bak'); d.write_text('')
    rc = a.wait(timeout=150)
    check('I lasting storage failure: job killed, exit 12, power-off', rc == 12 and marker.exists() and not Path(f'/proc/{pid}').exists(), t.log('a.log'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(HERE.parents[2] / 'tmp_sched_selftest'))
    ap.add_argument('--only'); ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    base = Path(a.dir).resolve(); base.mkdir(parents=True, exist_ok=True)
    tests = {k[5:]: v for k, v in globals().items() if k.startswith('test_')}
    for name in (a.only.split(',') if a.only else sorted(tests)):
        print(f'--- {name}: {tests[name].__doc__}', flush=True)
        t0 = time.time()
        try:
            tests[name](base)
        except Exception as e:
            import traceback; traceback.print_exc()
            check(f'{name} crashed: {e}', False)
        print(f'    ({time.time() - t0:.0f} s)', flush=True)
    bad = [n for n, ok in results if not ok]
    print(f'\n{len(results) - len(bad)} of {len(results)} checks passed' + (f'; FAILED: {bad}' if bad else ''))
    if not bad and not a.keep:
        shutil.rmtree(base, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
