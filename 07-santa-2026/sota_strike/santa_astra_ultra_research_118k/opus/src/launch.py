"""Run one native command inside a Windows job: 380 MB per-process commit cap, below-normal priority, CPU accounting.
Only this command's own handle is ever touched. Writes exclusively under opus/.
  python -B src/launch.py build            compile src/strike.cpp
  python -B src/launch.py run TAG ARGS...  run a command, stdout -> out/TAG.txt
"""
import os, sys, json, time, subprocess, ctypes as ct
from ctypes import wintypes as W
from pathlib import Path
OPUS = Path(__file__).resolve().parents[1]
LEDGER = OPUS / 'logs' / 'ledger.jsonl'
CAP = 380_000_000

def environment():
    e = dict(os.environ)
    for k in ('TEMP', 'TMP', 'TMPDIR'): e[k] = str(OPUS / 'tmp')
    e['CUDA_VISIBLE_DEVICES'] = ''
    e['PYTHONDONTWRITEBYTECODE'] = '1'
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'): e[k] = '1'
    return e

class Basic(ct.Structure):
    _fields_ = [('p', ct.c_longlong), ('j', ct.c_longlong), ('flags', W.DWORD), ('mn', ct.c_size_t), ('mx', ct.c_size_t), ('active', W.DWORD), ('aff', ct.c_size_t), ('prio', W.DWORD), ('sched', W.DWORD)]
class Ext(ct.Structure):
    _fields_ = [('basic', Basic), ('io', ct.c_ulonglong * 6), ('limit', ct.c_size_t), ('joblim', ct.c_size_t), ('peak', ct.c_size_t), ('jobpeak', ct.c_size_t)]
class Acct(ct.Structure):
    _fields_ = [(k, ct.c_longlong) for k in ('user', 'kernel', 'pu', 'pk')] + [(k, W.DWORD) for k in ('faults', 'total', 'active', 'term')]
class Mem(ct.Structure):
    _fields_ = [('cb', W.DWORD), ('faults', W.DWORD)] + [(k, ct.c_size_t) for k in ('peak', 'ws', 'a', 'b', 'c', 'd', 'e', 'f')]

K = ct.WinDLL('kernel32', use_last_error=True)
def fn(name, res, *sig, dll=K):
    f = getattr(dll, name); f.argtypes = sig; f.restype = res; return f
CreateJob = fn('CreateJobObjectW', W.HANDLE, ct.c_void_p, W.LPCWSTR)
SetJob = fn('SetInformationJobObject', W.BOOL, W.HANDLE, ct.c_int, ct.c_void_p, W.DWORD)
GetJob = fn('QueryInformationJobObject', W.BOOL, W.HANDLE, ct.c_int, ct.c_void_p, W.DWORD, ct.c_void_p)
Assign = fn('AssignProcessToJobObject', W.BOOL, W.HANDLE, W.HANDLE)
Close = fn('CloseHandle', W.BOOL, W.HANDLE)
MemInfo = fn('K32GetProcessMemoryInfo', W.BOOL, W.HANDLE, ct.c_void_p, W.DWORD)
Resume = fn('NtResumeProcess', ct.c_long, W.HANDLE, dll=ct.WinDLL('ntdll'))

def run(tag, cmd, stdout=None, kind='search', quiet=False, cpu_limit=float(os.environ.get('OPUS_CPU_LIMIT', 60))):
    """Returns (record, stdout_text). One process at a time; the caller waits."""
    cmd = [str(c) for c in cmd]
    if not Path(cmd[0]).is_absolute(): cmd[0] = str((OPUS / cmd[0]).resolve())
    job = CreateJob(None, None); x = Ext(); x.basic.flags = 0x2 | 0x100 | 0x2000; x.limit = CAP; x.basic.p = int(cpu_limit * 1e7)  # 0x2: Windows ends the process at this much user CPU time
    if not SetJob(job, 9, ct.byref(x), ct.sizeof(x)): raise ct.WinError(ct.get_last_error())
    t = time.time()
    p = subprocess.Popen([str(c) for c in cmd], cwd=OPUS, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment(),
                         creationflags=4 | subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    h = int(p._handle)
    try:
        if not Assign(job, h): raise ct.WinError(ct.get_last_error())
        if Resume(h) != 0: raise RuntimeError('resume')
        out, err = p.communicate()
    except BaseException:
        p.kill(); p.wait(); Close(job); raise
    m = Mem(); m.cb = ct.sizeof(m); MemInfo(h, ct.byref(m), m.cb)
    a = Acct(); GetJob(job, 1, ct.byref(a), ct.sizeof(a), None); GetJob(job, 9, ct.byref(x), ct.sizeof(x), None); Close(job)
    rec = dict(tag=tag, kind=kind, pid=p.pid, start=t, wall_s=round(time.time() - t, 3), cpu_s=round((a.user + a.kernel) / 1e7, 3), peak_rss=m.peak, peak_commit=x.peak, exit=p.returncode,
               cmd=[str(c) for c in cmd], stderr=(err.decode('utf8', 'replace') if kind=='build' else err.decode('utf8', 'replace')[-1500:]))
    with LEDGER.open('a', encoding='utf8', newline='\n') as f: f.write(json.dumps(rec) + '\n')
    out = out.decode('utf8', 'replace')
    if stdout: Path(stdout).write_text(out, encoding='utf8', newline='\n')
    if not quiet: print(f"{tag}: exit {p.returncode}, cpu {rec['cpu_s']} s, wall {rec['wall_s']} s, rss {m.peak/1e6:.1f} MB", file=sys.stderr, flush=True)
    return rec, out

def spent(kinds=('search',)):
    if not LEDGER.exists(): return 0.0
    return sum(r['cpu_s'] for r in map(json.loads, LEDGER.read_text(encoding='utf8').splitlines()) if r['kind'] in kinds)

def build(name='strike', *extra):
    gxx = Path(r'C:\msys64\ucrt64\bin\g++.exe'); os.environ['PATH'] = str(gxx.parent) + os.pathsep + os.environ['PATH']
    r, out = run('build', [gxx, '-std=c++20', '-O2', '-march=native', '-static', '--param', 'ggc-min-expand=10', '--param', 'ggc-min-heapsize=32768', '-Wall', '-Wno-sign-compare', '-Wno-class-memaccess', '-Wno-misleading-indentation', *extra, '-o', f'bin/{name}.exe', 'src/strike.cpp'], kind='build')
    print(out, r['stderr']); return r['exit']

if __name__ == '__main__':
    if sys.argv[1] == 'build': sys.exit(build() or build('strike800', '-DNODES=800'))
    if sys.argv[1] == 'spent': print('search CPU so far', round(spent(), 1), 's; build', round(spent(('build',)), 1), 's'); sys.exit()
    r, out = run(sys.argv[2], sys.argv[3:], OPUS / 'out' / (sys.argv[2] + '.txt'))
    print(out[:6000]); print(r['stderr'], file=sys.stderr); sys.exit(1 if r['exit'] else 0)
