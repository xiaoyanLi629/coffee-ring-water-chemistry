#!/usr/bin/env python
"""Run job lists made by scripts/rev/jobs.py on this instance. The same list may be run by several instances at once.

usage (cwd = revision/work; on a Pro instance start it through scripts/rev/run_queue.sh):
  python scripts/rev/run_queue.py ../queue/lists/dev.jsonl --shutdown 1
  python scripts/rev/run_queue.py ../queue/lists/dev.jsonl --status          # progress, running jobs, failures
  python scripts/rev/run_queue.py ../queue/lists/dev.jsonl --dry_run         # what would start now, writes nothing
  python scripts/rev/run_queue.py ../queue/lists/dev.jsonl --reset_failed 'dev\\.e2e\\.dev_C3.*'
  python scripts/rev/run_queue.py ../queue/lists/prep.jsonl --adopt          # mark jobs whose outputs already exist

Shared state, all in the queue directory (default revision/queue/):
  claims/<id>.g<n>.json      claim number n of a job, created with O_CREAT|O_EXCL; <id>.g<n>.released ends it
  runners/<runner>.json      heartbeat of one running scheduler (rewritten every poll)
  done/<id>.json             done marker, written after exit code 0 with all outputs present
  failed/<id>.g<n>.json      one record per failed attempt; --max_attempts (2) records make the job failed
  status/<runner>.txt|json   current counts and running jobs
  logs/jobs/<id>.g<n>.log    stdout / stderr of an attempt
  summary/<runner>.txt|json  written when the runner stops
A claim whose runner's heartbeat has not changed for --stale_min (or that says it exited) is abandoned: another runner
opens claim n+1. A runner that finds a higher claim number for one of its own jobs kills that job.
A job that finds its output directory non-empty has it renamed to <dir>.partial-... first (jobs with "fresh": true).
A job that failed with a GPU out-of-memory error is retried with a card to itself. On Linux a job process is killed when
its scheduler dies, so that no orphan keeps writing into a run directory that another scheduler takes over.

After a power cycle just start the same lists again: finished jobs are skipped, interrupted ones start from the beginning
(claims of the vanished runner are taken over after --stale_min, at once if its last heartbeat is over an hour old).
Failure records survive a restart; --reset_failed removes them.

The runner stops when every job is done, failed or blocked by a failed dependency; when nothing can progress for
--stuck_min (inputs that nobody is producing); or, only with --idle_exit_min > 0, when all it could do for that long
was wait for other runners. With --shutdown 1 it then powers the instance off (also after a preflight failure or an
internal error). Ctrl-C / SIGTERM kills the jobs, releases the claims and does NOT power off.
Exit codes: 0 all done, 10 failed / blocked / unfinished jobs remain, 11 preflight failed, 12 internal error, 130 stopped.
"""
import argparse
import ctypes
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter, OrderedDict
from pathlib import Path

REV = Path(__file__).resolve().parents[3]
PROTECTED_HOSTS = ('PROTECTED-HOST-ID',)   # the shared machine: never powered off, no GPU jobs
POWER_CMDS = {'shutdown', 'poweroff', 'halt', 'reboot'}
EXIT_OK, EXIT_UNFINISHED, EXIT_PREFLIGHT, EXIT_INTERNAL, EXIT_STOPPED = 0, 10, 11, 12, 130
OOM_RE = re.compile(r'out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED', re.I)
ENV_DEFAULTS = dict(HF_HOME=os.environ.get('HF_HOME') or os.path.expanduser('~/.cache/huggingface'), HF_HUB_OFFLINE='1', OMP_NUM_THREADS='3', NO_ALBUMENTATIONS_UPDATE='1')
LIBC = ctypes.CDLL(None) if sys.platform.startswith('linux') else None


class Stopped(Exception):
    pass


def say(text):
    try:
        print(text, flush=True)
    except OSError:                  # the terminal or pipe is gone: the status and summary files are still written
        pass


def log(msg):
    say(f'{time.strftime("%m-%d %H:%M:%S")} {msg}')


def die_with_parent():
    """In the child, before exec: PR_SET_PDEATHSIG, the job is killed if the scheduler vanishes."""
    LIBC.prctl(1, signal.SIGKILL)


def protected_host():
    name = socket.gethostname() + ' ' + os.environ.get('AutoDLContainerUUID', '')
    return any(p in name for p in PROTECTED_HOSTS)


def is_power_cmd(cmd):
    """True if cmd calls shutdown / poweroff / halt / reboot: as the command itself, by its bare name or from a system
    binary directory, also inside 'sh -c "..."' (a file argument that merely has such a name does not count)."""
    for i, w in enumerate(shlex.split(cmd)):
        if w != cmd and ' ' in w and is_power_cmd(w):
            return True
        if os.path.basename(w) in POWER_CMDS and (i == 0 or os.path.dirname(w) in ('', '/bin', '/sbin', '/usr/bin', '/usr/sbin')):
            return True
    return False


def write_atomic(path, text):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def with_retry(fn, tries=8):
    """Run a write to shared storage again (5, 10, 20, 40, then 60 s apart: about 4 min in all) if it raises OSError."""
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if i == tries - 1:
                raise
            log(f'WARNING shared storage error, retrying: {e}')
            time.sleep(min(60, 5 * 2 ** i))


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


class Snapshot:
    def __init__(self, claims, fails, done):
        self.claims, self.fails, self.done = claims, fails, done


class Queue:
    """The files on shared storage."""

    def __init__(self, root, create=True):
        self.root = Path(root)
        if create:
            for d in ('claims', 'done', 'failed', 'runners', 'status', 'logs/jobs', 'summary', 'lists'):
                (self.root / d).mkdir(parents=True, exist_ok=True)

    def path(self, *p):
        return self.root.joinpath(*p)

    def names(self, sub):
        for i in range(5):
            try:
                return [n for n in os.listdir(self.root / sub) if not n.startswith('.')]
            except FileNotFoundError:
                return []
            except OSError:
                if i == 4:
                    raise
                time.sleep(2)

    def snapshot(self):
        gens, released = {}, set()
        for n in self.names('claims'):
            m = re.fullmatch(r'(.+)\.g(\d+)\.(json|released)', n)
            if not m:
                continue
            id, g = m[1], int(m[2])
            if m[3] == 'json':
                gens[id] = max(g, gens.get(id, 0))
            else:
                released.add((id, g))
        claims = {id: (g, (id, g) in released) for id, g in gens.items()}
        fails = {}
        for n in self.names('failed'):
            m = re.fullmatch(r'(.+)\.g(\d+)\.json', n)
            if m:
                fails.setdefault(m[1], []).append((int(m[2]), n))
        done = {n[:-5] for n in self.names('done') if n.endswith('.json')}
        return Snapshot(claims, {k: [n for _, n in sorted(v)] for k, v in fails.items()}, done)

    def create_exclusive(self, path, obj):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, 'w') as f:
            f.write(json.dumps(obj))
            f.flush()
            os.fsync(f.fileno())
        return True

    def release(self, id, gen, why):
        self.create_exclusive(self.path('claims', f'{id}.g{gen}.released'), dict(why=why, time=time.time()))


class Runner:
    def __init__(self, args, jobs, queue):
        self.a, self.jobs, self.q = args, jobs, queue
        self.order = {id: i for i, id in enumerate(jobs)}
        self.rid = f'{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:4]}'
        self.running = OrderedDict()
        self.claim_cache, self.seen = {}, {}
        self.done_ok, self.need_ok, self.warned = set(), set(), set()
        self.other_cmd = set()       # done jobs whose marker records a different command than the list
        self.fake = [int(x) for x in args.fake_gpus.split(',')] if args.fake_gpus else None
        self.only = re.compile(args.only) if args.only else None
        self.seq = 0
        self.t0 = time.time()
        self.last_start = -1e9
        self.last_progress = time.monotonic()
        self.idle_since = None
        self.history = []        # attempts made by this runner

    # ---------------- shared state ----------------
    def heartbeat(self, state='running'):
        self.seq += 1
        rec = dict(runner=self.rid, host=socket.gethostname(), pid=os.getpid(), seq=self.seq, time=time.time(), state=state,
                   running=list(self.running), lists=self.a.lists)
        try:
            write_atomic(self.q.path('runners', f'{self.rid}.json'), json.dumps(rec))
        except OSError as e:
            log(f'WARNING heartbeat not written: {e}')

    def unchanged_for(self, key, value):
        """Seconds (own monotonic clock, so clock differences between instances do not matter) that key has had this value."""
        now = time.monotonic()
        prev = self.seen.get(key)
        if prev is None or prev[0] != value:
            self.seen[key] = prev = (value, now)
        return now - prev[1]

    def runner_alive(self, owner, hb_cache):
        if owner not in hb_cache:
            hb_cache[owner] = read_json(self.q.path('runners', f'{owner}.json'))
        hb = hb_cache[owner]
        if hb and hb.get('state') != 'running':
            return False
        stale = self.a.stale_min * 60
        if self.unchanged_for(('hb', owner), hb['seq'] if hb else None) > stale:
            return False
        return not (hb and time.time() - hb['time'] > max(3600, 6 * stale))      # old by the wall clock: dead for sure

    def claim_status(self, id, snap, hb_cache):
        """('free', next claim number, previous owner if abandoned) | ('held', n, owner) | ('mine', n, rid)"""
        if id not in snap.claims:
            return 'free', 1, None
        g, released = snap.claims[id]
        if released:
            return 'free', g + 1, None
        rec = self.claim_cache.get((id, g))
        if rec is None:
            rec = read_json(self.q.path('claims', f'{id}.g{g}.json'))
            if rec is None:                                  # being written right now, or broken
                if self.unchanged_for(('empty', id, g), 0) > self.a.stale_min * 60:
                    return 'free', g + 1, '?'
                return 'held', g, '?'
            self.claim_cache[(id, g)] = rec
        owner = rec['runner']
        if owner == self.rid:
            return 'mine', g, owner
        if self.runner_alive(owner, hb_cache):
            return 'held', g, owner
        return 'free', g + 1, owner

    # ---------------- job state ----------------
    def missing_outputs(self, job):
        cwd = Path(job['cwd'])
        miss = []
        for o in job['outputs']:
            if isinstance(o, dict):
                n = sum(1 for _ in cwd.glob(o['glob']))
                if n < o['min_count']:
                    miss.append(f'{o["glob"]} ({n} of {o["min_count"]})')
            else:
                try:
                    if (cwd / o).stat().st_size == 0:
                        miss.append(o + ' (empty)')
                except OSError:
                    miss.append(o)
        return miss

    def is_done(self, id, snap):
        if id in self.done_ok:
            return True
        if id not in snap.done:
            return False
        job = self.jobs.get(id)
        miss = self.missing_outputs(job) if job else []
        if miss:
            if id not in self.warned:
                self.warned.add(id)
                log(f'WARNING {id} has a done marker but misses {miss[:3]}: it will be run again')
            return False
        marker = read_json(self.q.path('done', f'{id}.json')) if job else None
        if marker and 'cmd' in marker and marker['cmd'] != job['cmd']:
            self.other_cmd.add(id)
            log(f'WARNING {id} was finished with a different command than this list has; it is NOT run again '
                '(compare done/<id>.json with the list; to redo it remove that file and its claims)')
        self.done_ok.add(id)
        return True

    def missing_needs(self, job):
        miss = []
        for n in job['needs']:
            p = os.path.join(job['cwd'], n)
            if p in self.need_ok:
                continue
            if os.path.exists(p):
                self.need_ok.add(p)
            else:
                miss.append(n)
        return miss

    def states(self, snap):
        """id -> (done | running | held | ready | waiting | blocked | failed | excluded, detail)"""
        hb_cache, base, out = {}, {}, OrderedDict()
        passive = self.a.status or self.a.dry_run
        for id, job in self.jobs.items():
            if id in self.running:
                base[id] = ('running', '')
            elif self.is_done(id, snap):
                base[id] = ('done', '')
            elif len(snap.fails.get(id, [])) >= self.a.max_attempts:
                base[id] = ('failed', snap.fails[id][-1])
            else:
                kind, g, owner = self.claim_status(id, snap, hb_cache)
                if kind == 'held':
                    base[id] = ('held', owner)
                elif kind == 'mine' and not passive:             # claimed, then a storage error before the job was recorded
                    with_retry(lambda: self.q.release(id, g, 'orphaned'))
                    base[id] = ('pending', '')
                elif kind == 'free' and g > self.a.max_gens:
                    base[id] = ('failed', f'claimed {g - 1} times without finishing')
                else:
                    base[id] = ('pending', '')

        def resolve(id, stack=()):
            if id in out:
                return out[id]
            if id not in self.jobs:                          # dependency from another list
                if id in snap.done:
                    return 'done', ''
                if len(snap.fails.get(id, [])) >= self.a.max_attempts:
                    return 'failed', 'dependency outside the list failed'
                kind = self.claim_status(id, snap, hb_cache)[0]
                return ('held', 'outside the list') if kind == 'held' else ('waiting', f'{id} is not in the list')
            st = base[id]
            if st[0] == 'pending':
                job = self.jobs[id]
                assert id not in stack, f'dependency cycle at {id}'
                deps = [(d, resolve(d, stack + (id,))) for d in job['deps']]
                bad = [d for d, s in deps if s[0] in ('failed', 'blocked')]
                wait = [d for d, s in deps if s[0] != 'done']
                if bad:
                    st = ('blocked', f'dependency {bad[0]}')
                elif (self.only and not self.only.search(id)) or (self.a.cpu_only and job['gpu_mem'] > 0):
                    st = ('excluded', 'filtered out on this runner')
                elif wait:
                    st = ('waiting', f'dependency {wait[0]}')
                else:
                    miss = self.missing_needs(job)
                    st = ('waiting', f'missing input {miss[0]}') if miss else ('ready', '')
            out[id] = st
            return st

        for id in self.jobs:
            resolve(id)
        return OrderedDict((id, out[id]) for id in self.jobs)

    # ---------------- GPUs ----------------
    def gpus(self):
        """[(index, total MiB, used MiB)]"""
        if self.fake:
            res = [(i, t, 0) for i, t in enumerate(self.fake)]
        else:
            try:
                r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.total,memory.used', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=60, check=True)
                res = [tuple(int(v) for v in l.split(',')) for l in r.stdout.strip().splitlines()]
            except (OSError, subprocess.SubprocessError, ValueError) as e:
                log(f'WARNING nvidia-smi failed: {e}')
                return []
        if self.a.gpus != 'all':
            keep = {int(x) for x in self.a.gpus.split(',')}
            res = [g for g in res if g[0] in keep]
        return res

    def pick_gpu(self, need, gpus, own_card=False):
        """-> (GPU index or None, MiB to reserve there). own_card: only an empty card, which is then reserved whole."""
        best = None
        for idx, total, used in gpus:
            mine = [r for r in self.running.values() if r['gpu'] == idx]
            if len(mine) >= self.a.max_per_gpu:
                continue
            if own_card:
                if not mine and used < self.a.mem_margin:
                    return idx, max(need, total - self.a.mem_margin)
                continue
            avail = total - self.a.mem_margin - max(used, sum(r['mem'] for r in mine))     # reservations cover jobs still ramping up
            alone = not mine and need > total - self.a.mem_margin and used < self.a.mem_margin    # larger than the card: try alone
            if (need <= avail or alone) and (best is None or avail > best[0]):
                best = (avail, idx)
        return (None if best is None else best[1]), need

    def need_mem(self, id, snap):
        """-> (MiB, True after an out-of-memory failure: the retry gets a card to itself, whatever the estimate says)"""
        need, oom = self.jobs[id]['gpu_mem'], False
        for n in snap.fails.get(id, []):
            if (read_json(self.q.path('failed', n)) or {}).get('oom'):
                need, oom = int(need * 1.35), True
        return need, oom

    # ---------------- run ----------------
    def try_claim(self, id):
        snap = self.q.snapshot()
        if self.is_done(id, snap) or len(snap.fails.get(id, [])) >= self.a.max_attempts:
            return None
        kind, g, prev = self.claim_status(id, snap, {})
        if kind != 'free' or g > self.a.max_gens:
            return None
        path = self.q.path('claims', f'{id}.g{g}.json')
        if not self.q.create_exclusive(path, dict(runner=self.rid, token=uuid.uuid4().hex, time=time.time())):
            return None
        self.heartbeat()
        time.sleep(self.a.settle)                            # let a competing writer show up before trusting the claim
        snap = self.q.snapshot()
        rec = read_json(path)
        if not rec or rec['runner'] != self.rid or snap.claims.get(id, (0,))[0] != g:
            log(f'claim of {id} lost to another runner')
            return None
        if self.is_done(id, snap) or len(snap.fails.get(id, [])) >= self.a.max_attempts:
            self.q.release(id, g, 'finished by another runner')
            return None
        if prev:
            log(f'{id}: claim of {prev} is abandoned, taking over (claim {g})')
        return g

    def record_failure(self, id, gen, reason, rc=None, tail='', oom=False, seconds=0):
        rec = dict(id=id, runner=self.rid, gen=gen, reason=reason, rc=rc, oom=oom, seconds=round(seconds),
                   time=time.strftime('%F %T'), log=str(self.q.path('logs', 'jobs', f'{id}.g{gen}.log')), tail=tail[-3000:])
        with_retry(lambda: self.q.create_exclusive(self.q.path('failed', f'{id}.g{gen}.json'), rec))
        with_retry(lambda: self.q.release(id, gen, 'failed'))
        self.history.append(dict(id=id, ok=False, reason=reason, seconds=round(seconds)))
        log(f'FAIL  {id} (claim {gen}): {reason}')

    def unsafe_paths(self, job):
        """Outputs (after resolving symlinks) must stay inside --safe_root: the original project is the only copy."""
        cwd, safe = Path(job['cwd']), Path(self.a.safe_root).resolve()
        paths = [job['out']] + [o['glob'].rsplit('/', 1)[0] if isinstance(o, dict) else o for o in job['outputs']]
        bad = []
        for p in paths:
            real = (cwd / p).resolve()
            if real == safe or not real.is_relative_to(safe):
                bad.append(f'{p} -> {real}')
        return bad

    def start(self, id, gpu, gen, mem):
        job = self.jobs[id]
        cwd = Path(job['cwd'])
        try:
            bad = self.unsafe_paths(job)
            out = cwd / job['out']
            if bad or out.is_symlink():
                return self.record_failure(id, gen, f'refused: output resolves outside {self.a.safe_root} or is a symlink: {bad[:2]}')
            fresh = job.get('fresh') is True or (job.get('fresh') == 'incomplete' and bool(self.missing_outputs(job)))
            if fresh and out.is_dir() and any(out.iterdir()):
                dest = out.with_name(f'{out.name}.partial-g{gen}-{time.strftime("%m%d%H%M%S")}')
                out.rename(dest)
                log(f'{id}: moved the output of an earlier attempt to {dest.name}')
            env = dict(os.environ)
            for k, v in ENV_DEFAULTS.items():
                env.setdefault(k, v)
            env.update(job.get('env', {}))
            env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
            env['CUDA_VISIBLE_DEVICES'] = '' if gpu is None or self.fake else str(gpu)
            env['REV_GPU'] = '' if gpu is None else str(gpu)
            logf = open(self.q.path('logs', 'jobs', f'{id}.g{gen}.log'), 'a')
            logf.write(f'# {time.strftime("%F %T")} runner {self.rid} gpu {gpu} reserve {mem} MiB cwd {cwd}\n# {shlex.join(job["cmd"])}\n')
            logf.flush()
            proc = subprocess.Popen(job['cmd'], cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                                    preexec_fn=die_with_parent if LIBC else None)
        except OSError as e:
            return self.record_failure(id, gen, f'could not start: {e}')
        self.running[id] = dict(proc=proc, gpu=gpu, gen=gen, mem=mem, t0=time.monotonic(), logf=logf)
        log(f'start {id} on {"CPU" if gpu is None else f"GPU{gpu}"} (claim {gen}, {mem} MiB, pid {proc.pid}); running {len(self.running)}')

    @staticmethod
    def signal_group(proc, sig):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def kill(self, procs):
        """SIGTERM to every process group, SIGKILL to whatever is left after --kill_grace seconds."""
        for p in procs:
            self.signal_group(p, signal.SIGTERM)
        end = time.monotonic() + self.a.kill_grace
        while time.monotonic() < end and any(p.poll() is None for p in procs):
            time.sleep(0.5)
        for p in procs:
            self.signal_group(p, signal.SIGKILL)             # also data-loader workers that outlive their parent
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                log(f'WARNING pid {p.pid} does not die')

    def lost_claim(self, id, gen):
        newest = max((int(m[1]) for n in self.q.names('claims') if (m := re.fullmatch(re.escape(id) + r'\.g(\d+)\.json', n))), default=gen)
        rec = read_json(self.q.path('claims', f'{id}.g{gen}.json'))
        return newest > gen or bool(rec and rec['runner'] != self.rid)

    def monitor(self):
        for id, r in list(self.running.items()):
            job, proc = self.jobs[id], r['proc']
            seconds = time.monotonic() - r['t0']
            limit = job['timeout_min'] * 60 * self.a.timeout_scale
            reason = None
            if proc.poll() is None:
                if self.lost_claim(id, r['gen']):
                    log(f'{id}: another runner took this job over, killing the local process')
                    self.kill([proc]); r['logf'].close(); del self.running[id]
                    continue
                if seconds <= limit:
                    continue
                reason = f'timeout after {limit / 60:.1f} min'
                self.kill([proc])
            else:
                self.signal_group(proc, signal.SIGKILL)      # leftover workers of this job
            rc = proc.returncode
            r['logf'].close()
            del self.running[id]
            if with_retry(lambda: self.lost_claim(id, r['gen'])):
                log(f'{id}: finished here but another runner owns it now; leaving the markers to it')
                continue
            miss = with_retry(lambda: self.missing_outputs(job)) if reason is None and rc == 0 else []
            if reason is None and rc == 0 and not miss:
                marker = dict(id=id, runner=self.rid, gpu=r['gpu'], gen=r['gen'], seconds=round(seconds), time=time.strftime('%F %T'), cmd=job['cmd'])
                with_retry(lambda: write_atomic(self.q.path('done', f'{id}.json'), json.dumps(marker, indent=1)))
                with_retry(lambda: self.q.release(id, r['gen'], 'done'))
                self.done_ok.add(id)
                self.history.append(dict(id=id, ok=True, seconds=round(seconds)))
                log(f'done  {id} in {seconds / 60:.1f} min; running {len(self.running)}')
                continue
            try:
                with open(self.q.path('logs', 'jobs', f'{id}.g{r["gen"]}.log'), 'rb') as f:
                    f.seek(max(0, os.fstat(f.fileno()).st_size - 20000))
                    tail = f.read().decode(errors='replace')
            except OSError:
                tail = ''
            if reason is None:
                reason = f'exit code {rc}' if rc != 0 else f'exit code 0 but outputs missing: {miss[:3]}'
            self.record_failure(id, r['gen'], reason, rc=rc, tail=tail, oom=bool(rc != 0 and OOM_RE.search(tail)), seconds=seconds)

    def maybe_start(self, states, snap):
        """Start at most one job per --start_gap seconds, and claim only what can start at once."""
        if time.monotonic() - self.last_start < self.a.start_gap:
            return
        ready = sorted((id for id, s in states.items() if s[0] == 'ready'), key=lambda i: (self.jobs[i]['priority'], self.order[i]))
        if not ready:
            return
        gpus = None
        cpu_running = sum(r['gpu'] is None for r in self.running.values())
        for id in ready:
            need, oom = self.need_mem(id, snap)
            gpu = None
            if need == 0:
                if cpu_running >= self.a.max_cpu:
                    continue
            else:
                gpus = self.gpus() if gpus is None else gpus
                gpu, need = self.pick_gpu(need, gpus, oom)
                if gpu is None:
                    continue
            gen = self.try_claim(id)
            if gen is None:
                continue
            self.start(id, gpu, gen, need)
            self.last_start = time.monotonic()
            return

    def stop_reason(self, states):
        now = time.monotonic()
        if self.running:
            self.last_progress, self.idle_since = now, None
            return None
        left = [s for s in states.values() if s[0] in ('ready', 'waiting', 'held')]
        if not left:
            return 'complete: every job is done, failed, blocked or filtered out'
        self.idle_since = self.idle_since or now
        if any(s[0] == 'held' for s in left):                # others are working: wait for them
            self.last_progress = now
            if self.a.idle_exit_min and not any(s[0] == 'ready' for s in left) and now - self.idle_since > self.a.idle_exit_min * 60:
                return f'idle for {self.a.idle_exit_min} min: only jobs held by other runners can progress'
            return None
        # an attempt that ends at once (refused, could not start) and the pause between two starts are progress too
        if now - max(self.last_progress, self.last_start + self.a.start_gap) > self.a.stuck_min * 60:
            what = Counter(s[1] or s[0] for s in left).most_common(3)
            return f'stuck for {self.a.stuck_min} min with nothing running anywhere: {what}'
        return None

    # ---------------- reports ----------------
    def report(self, states, snap, head):
        lines = [head]
        order = ['done', 'running', 'held', 'ready', 'waiting', 'excluded', 'blocked', 'failed']
        table = Counter((self.jobs[i]['stage'], self.jobs[i]['kind'], s[0]) for i, s in states.items())
        lines.append(f'{"stage.kind":16s}' + ''.join(f'{o:>9s}' for o in order) + f'{"total":>9s}')
        for key in sorted({(a, b) for a, b, _ in table}):
            row = [table[key + (o,)] for o in order]
            lines.append(f'{".".join(key):16s}' + ''.join(f'{v:9d}' for v in row) + f'{sum(row):9d}')
        for id, r in self.running.items():
            lines.append(f'  running {id} gpu {r["gpu"]} {((time.monotonic() - r["t0"]) / 60):.1f} min (limit {self.jobs[id]["timeout_min"] * self.a.timeout_scale:.0f})')
        for id, s in states.items():
            if s[0] == 'failed':
                rec = read_json(self.q.path('failed', s[1])) or {}
                lines.append(f'  failed  {id}: {rec.get("reason", s[1])}  log {rec.get("log", "-")}')
        if self.other_cmd:
            lines.append(f'  WARNING {len(self.other_cmd)} done job(s) were run with a different command than listed, e.g. {sorted(self.other_cmd)[:3]}')
        for state in ('blocked', 'waiting'):
            why = {}
            for id, s in states.items():
                if s[0] == state:
                    why.setdefault(s[1], []).append(id)
            for w, ids in list(why.items())[:15]:
                lines.append(f'  {state} {len(ids)} job(s): {w}  (e.g. {ids[0]})')
            if len(why) > 15:
                lines.append(f'  {state}: {len(why) - 15} more reasons')
        return '\n'.join(lines) + '\n'

    def write_status(self, states, snap):
        head = f'runner {self.rid}  updated {time.strftime("%F %T")}  up {(time.time() - self.t0) / 3600:.2f} h  lists {self.a.lists}'
        try:
            write_atomic(self.q.path('status', f'{self.rid}.txt'), self.report(states, snap, head))
            write_atomic(self.q.path('status', f'{self.rid}.json'), json.dumps(dict(
                runner=self.rid, time=time.time(), counts=Counter(s[0] for s in states.values()), history=self.history[-50:],
                running={id: dict(gpu=r['gpu'], minutes=round((time.monotonic() - r['t0']) / 60, 1)) for id, r in self.running.items()})))
        except OSError as e:
            log(f'WARNING status not written: {e}')

    def summary(self, why, states=None, snap=None):
        ok = sum(h['ok'] for h in self.history)
        head = (f'runner {self.rid}\nstopped {time.strftime("%F %T")} after {(time.time() - self.t0) / 3600:.2f} h: {why}\n'
                f'lists {self.a.lists}\nattempts on this runner: {ok} ok, {len(self.history) - ok} failed')
        text = self.report(states, snap, head) if states is not None else head + '\n'
        write_atomic(self.q.path('summary', f'{self.rid}.txt'), text)
        write_atomic(self.q.path('summary', f'{self.rid}.json'), json.dumps(dict(
            runner=self.rid, why=why, hours=(time.time() - self.t0) / 3600, history=self.history,
            states={i: list(s) for i, s in states.items()} if states is not None else None), indent=1))
        say(text)

    def preflight(self):
        errors = []
        for cwd in sorted({j['cwd'] for j in self.jobs.values()}):
            if not os.path.isdir(cwd):
                errors.append(f'working directory missing: {cwd}')
        mine = [j for i, j in self.jobs.items() if not self.only or self.only.search(i)]
        gpu_jobs = [j for j in mine if j['gpu_mem'] > 0 and not self.a.cpu_only]
        snap = self.q.snapshot()
        gpu_jobs = [j for j in gpu_jobs if j['id'] not in snap.done]
        for exe in sorted({j['cmd'][0] for j in mine if os.path.isabs(j['cmd'][0])}):
            if not os.access(exe, os.X_OK):
                errors.append(f'not executable: {exe} (run revision/pro_bootstrap.sh)')
        free = shutil.disk_usage(self.a.safe_root).free / 1e9
        if free < self.a.min_free_gb:
            errors.append(f'only {free:.0f} GB free at {self.a.safe_root}')
        if gpu_jobs and not self.fake:
            if protected_host():
                errors.append('this is the shared machine: no GPU jobs here (use --cpu_only, or --fake_gpus for scheduler tests)')
            elif not self.gpus():
                errors.append('nvidia-smi reports no usable GPU')
            elif not errors:
                for exe in sorted({j['cmd'][0] for j in gpu_jobs if 'python' in os.path.basename(j['cmd'][0])}):
                    try:
                        r = subprocess.run([exe, '-c', 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)'], capture_output=True, text=True, timeout=900)
                        if r.returncode:
                            errors.append(f'{exe}: torch sees no CUDA device (rc {r.returncode}) {r.stderr[-500:]}')
                    except subprocess.TimeoutExpired:
                        errors.append(f'{exe}: importing torch took more than 15 min')
        return errors

    def power_off(self):
        if not self.a.shutdown:
            log('--shutdown 0: the instance stays on')
            return
        if protected_host() and is_power_cmd(self.a.shutdown_cmd):
            log(f'shutdown REFUSED: this is the shared machine ({self.a.shutdown_cmd} not run)')
            return
        log(f'powering off in {self.a.shutdown_delay} s: {self.a.shutdown_cmd}')
        os.sync()
        time.sleep(self.a.shutdown_delay)
        # through bash: AutoDL's /usr/bin/shutdown is a script without a "#!" line, which cannot be executed directly
        r = subprocess.run(self.a.shutdown_cmd, shell=True, executable='/bin/bash', check=False)
        if r.returncode:
            log(f'WARNING shutdown command returned {r.returncode}: CHECK THAT THE INSTANCE IS OFF')

    def abort(self, why):
        """Kill the running jobs and release their claims so other runners can pick them up at once."""
        running, self.running = list(self.running.items()), OrderedDict()
        self.kill([r['proc'] for _, r in running])
        for id, r in running:
            try:
                r['logf'].close()
                if not self.lost_claim(id, r['gen']):
                    self.q.release(id, r['gen'], why)
            except OSError as e:
                log(f'WARNING could not release {id}: {e}')

    def main_loop(self):
        errors = self.preflight()
        if errors:
            for e in errors:
                log(f'PREFLIGHT {e}')
            self.summary('preflight failed: ' + '; '.join(errors))
            self.heartbeat('exited')
            self.power_off()
            return EXIT_PREFLIGHT
        last_status, broken_since = 0, None
        while True:
            try:
                self.heartbeat()
                self.monitor()
                snap = self.q.snapshot()
                states = self.states(snap)
                self.maybe_start(states, snap)
                changed = any((id in self.running) != (s[0] == 'running') for id, s in states.items())
                if changed:
                    snap = self.q.snapshot()
                    states = self.states(snap)
                if changed or time.time() - last_status > self.a.status_every:
                    self.write_status(states, snap)
                    last_status = time.time()
                why = self.stop_reason(states)
                broken_since = None
            except OSError as e:                             # shared storage hiccup: keep the jobs running and try again
                broken_since = broken_since or time.monotonic()
                if time.monotonic() - broken_since > self.a.io_grace_min * 60:
                    raise
                log(f'WARNING storage error, retrying for up to {self.a.io_grace_min} min: {e}')
                time.sleep(self.a.poll)
                continue
            if why:
                break
            wait = self.a.poll
            if any(s[0] == 'ready' for s in states.values()):
                wait = min(wait, max(0.2, self.a.start_gap - (time.monotonic() - self.last_start)))
            time.sleep(wait)
        self.write_status(states, snap)
        self.summary(why, states, snap)
        self.heartbeat('exited')
        unfinished = [s for s in states.values() if s[0] not in ('done', 'excluded')]
        self.power_off()
        return EXIT_UNFINISHED if unfinished else EXIT_OK


def load_lists(paths):
    jobs = OrderedDict()
    for p in paths:
        for n, line in enumerate(Path(p).read_text().splitlines(), 1):
            if not line.strip() or line.startswith('#'):
                continue
            j = json.loads(line)
            for key in ('id', 'stage', 'cwd', 'cmd', 'out', 'outputs', 'needs', 'deps', 'gpu_mem', 'timeout_min', 'priority'):
                assert key in j, f'{p}:{n} lacks "{key}"'
            j.setdefault('kind', '-')
            if j['id'] in jobs:
                if jobs[j['id']] != j:
                    log(f'WARNING {j["id"]} differs between the lists; the first definition is used')
                continue
            jobs[j['id']] = j
    return jobs


def parser():
    ap = argparse.ArgumentParser(description='Run job lists on this instance (see the module docstring).')
    ap.add_argument('lists', nargs='+', help='job lists (JSON lines)')
    ap.add_argument('--queue_dir', default=str(REV / 'queue'))
    ap.add_argument('--safe_root', default=str(REV), help='jobs may only write below this directory')
    ap.add_argument('--gpus', default='all', help='GPU indices to use, e.g. 0,1')
    ap.add_argument('--max_per_gpu', type=int, default=4, help='concurrent jobs per GPU (memory limits large jobs further)')
    ap.add_argument('--max_cpu', type=int, default=1, help='concurrent CPU-only jobs (gpu_mem 0)')
    ap.add_argument('--mem_margin', type=int, default=3000, help='MiB left free on every GPU')
    ap.add_argument('--poll', type=float, default=15, help='seconds between cycles')
    ap.add_argument('--start_gap', type=float, default=20, help='minimum seconds between two job starts')
    ap.add_argument('--settle', type=float, default=5, help='seconds between creating a claim and trusting it')
    ap.add_argument('--stale_min', type=float, default=10, help='a runner without a new heartbeat for this long is dead')
    ap.add_argument('--max_attempts', type=int, default=2, help='failed attempts per job (2 = retried once)')
    ap.add_argument('--max_gens', type=int, default=6, help='claims per job, including abandoned ones, before giving up')
    ap.add_argument('--timeout_scale', type=float, default=1.0, help='multiplies every timeout_min of the list')
    ap.add_argument('--stuck_min', type=float, default=30)
    ap.add_argument('--idle_exit_min', type=float, default=0, help='0 = wait as long as other runners hold unfinished jobs')
    ap.add_argument('--kill_grace', type=float, default=30)
    ap.add_argument('--status_every', type=float, default=60)
    ap.add_argument('--io_grace_min', type=float, default=15, help='give up (internal error) after this long without working shared storage')
    ap.add_argument('--shutdown', type=int, default=0, choices=[0, 1])
    ap.add_argument('--shutdown_cmd', default='/usr/bin/shutdown')
    ap.add_argument('--shutdown_delay', type=float, default=60)
    ap.add_argument('--only', help='regex: this runner starts only matching job ids')
    ap.add_argument('--cpu_only', action='store_true', help='start only CPU jobs')
    ap.add_argument('--fake_gpus', help='scheduler tests without a GPU: total MiB per pretend GPU, e.g. 96000,48000')
    ap.add_argument('--min_free_gb', type=float, default=50)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--dry_run', action='store_true')
    mode.add_argument('--adopt', action='store_true', help='write done markers for unclaimed jobs whose outputs all exist')
    mode.add_argument('--reset_failed', metavar='REGEX', help='forget failures and claims of matching jobs that nobody holds')
    return ap


def main():
    args = parser().parse_args()
    args.lists = [str(Path(p).resolve()) for p in args.lists]
    jobs = load_lists(args.lists)
    passive = args.status or args.dry_run
    queue = Queue(args.queue_dir, create=not passive)
    runner = Runner(args, jobs, queue)
    if passive:
        snap = queue.snapshot()
        states = runner.states(snap)
        print(runner.report(states, snap, f'{len(jobs)} jobs, queue {args.queue_dir}, {time.strftime("%F %T")}'), end='')
        for n in queue.names('runners'):
            hb = read_json(queue.path('runners', n))
            if hb and hb['state'] == 'running':
                age = time.time() - hb['time']
                dead = '' if age < args.stale_min * 60 else ' (no heartbeat: presumably dead, its jobs will be taken over)'
                print(f'  runner {hb["runner"]}: heartbeat {age:.0f} s ago{dead}, running {len(hb["running"])}: {hb["running"][:6]}')
        if args.dry_run:
            ready = sorted((i for i, s in states.items() if s[0] == 'ready'), key=lambda i: (jobs[i]['priority'], runner.order[i]))
            print(f'{len(ready)} jobs could start now; the first ones:')
            for i in ready[:12]:
                print(f'  {i}  {jobs[i]["gpu_mem"]} MiB\n    {shlex.join(jobs[i]["cmd"])}')
        return EXIT_OK
    if args.adopt or args.reset_failed:
        snap = queue.snapshot()
        n = 0
        for id, job in jobs.items():
            held = runner.claim_status(id, snap, {})[0] == 'held'
            if args.adopt:
                if id not in snap.done and not held and job['outputs'] and not runner.missing_outputs(job):
                    write_atomic(queue.path('done', f'{id}.json'), json.dumps(dict(id=id, adopted=True, runner=runner.rid, time=time.strftime('%F %T'))))
                    print('adopted', id); n += 1
            elif re.search(args.reset_failed, id) and (id in snap.fails or id in snap.claims):
                if held:
                    print('held by a running runner, not reset:', id); continue
                if runner.is_done(id, snap):
                    continue
                for sub in ('failed', 'claims'):
                    for f in queue.names(sub):
                        if re.fullmatch(re.escape(id) + r'\.g\d+\.(json|released)', f):
                            queue.path(sub, f).unlink(missing_ok=True)
                print('reset', id); n += 1
        print(f'{n} jobs {"adopted" if args.adopt else "reset"}')
        return EXIT_OK

    def stop(signum, frame):
        raise Stopped(signal.Signals(signum).name)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    log(f'runner {runner.rid}: {len(jobs)} jobs, queue {args.queue_dir}, shutdown {args.shutdown}, max_per_gpu {args.max_per_gpu}')
    try:
        return runner.main_loop()
    except Stopped as e:
        signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)
        log(f'stopped by {e}: killing {len(runner.running)} jobs, the instance stays on')
        runner.abort(f'runner stopped by {e}')
        runner.summary(f'stopped by {e}')
        runner.heartbeat('exited')
        return EXIT_STOPPED
    except Exception:
        err = traceback.format_exc()
        log('INTERNAL ERROR\n' + err)
        for step in (lambda: runner.abort('internal error'), lambda: runner.summary('internal error: ' + err), lambda: runner.heartbeat('exited')):
            try:
                step()
            except Exception:
                log(traceback.format_exc())
        runner.power_off()
        return EXIT_INTERNAL


if __name__ == '__main__':
    sys.exit(main())
