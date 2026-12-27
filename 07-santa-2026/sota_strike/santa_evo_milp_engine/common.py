# SPDX-License-Identifier: Apache-2.0
"""Shared format, verifier, process limits and atomic persistence."""
import os, csv, io, hashlib, subprocess, json, re, ctypes, sys
from pathlib import Path
import psutil

HERE = Path(__file__).resolve().parent
STRIKE, ROOT = HERE.parents[:2]
PZ = ROOT/'data/official/puzzles.csv'
EXE = ROOT/'target/release/elf-calc.exe'
INPUT_HASH = 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
BASE = 'santa_astra73_shared_dag_sub122k'
NAMES = dict(A='submission_best_frontier.csv', B='submission_from_scratch.csv')
PIN = dict(A='9f8bc3a5e904cd11d9376c00a76a5cc019f5e679a4e47f3763b4d2660558c2f0',
           B='ea09d81eb6da4f7ab72121eccd38beef8f3d1601cff6427d507b0b994d39da54')
W2 = STRIKE/'santa_astra_cleanroom_wave2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','HIGHS_THREADS'):
    os.environ[key]='1'
os.environ.update(TEMP=str(HERE),TMP=str(HERE),TMPDIR=str(HERE),PYTHONDONTWRITEBYTECODE='1')
os.chdir(HERE)
proc = psutil.Process()
def limit():
    # Windows x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION. Aggregate commit
    # ceiling leaves headroom for shared library pages. Inherited by children.
    proc.cpu_affinity(proc.cpu_affinity()[-2::2])
    if os.name != 'nt': return
    global job, kernel
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateJobObjectW.restype=ctypes.c_void_p
    job=ctypes.c_void_p(kernel.CreateJobObjectW(None,None))
    info=ctypes.create_string_buffer(144)
    import struct
    struct.pack_into('I',info,16,0x200 | 0x2000)
    struct.pack_into('Q',info,120,258_000_000)
    if not kernel.SetInformationJobObject(job,9,info,len(info)) or not kernel.AssignProcessToJobObject(job,ctypes.c_void_p(-1)):
        raise ctypes.WinError(ctypes.get_last_error())

def memory():
    m=proc.memory_info()
    stats={'rss':m.rss,'peak_rss':getattr(m,'peak_wset',m.rss)}
    if os.name=='nt' and 'job' in globals():
        import struct
        info=ctypes.create_string_buffer(144)
        if kernel.QueryInformationJobObject(job,9,info,144,None):
            stats['job_peak_commit']=struct.unpack_from('Q',info,136)[0]
    return stats

def sha(b): return hashlib.sha256(b).hexdigest()
def compact(p): return json.dumps(p,separators=(',',':'))
def atomic(file,data):
    f=Path(file).resolve()
    if not f.is_relative_to(HERE): raise ValueError(f)
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(f.suffix+'.tmp')
    with tmp.open('wb') as out:
        out.write(data if isinstance(data,bytes) else data.encode())
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp,f)
def dump(f,obj): atomic(f,json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f)

def puzzles():
    if sha(PZ.read_bytes())!=INPUT_HASH: raise ValueError('input changed')
    return {r['id']:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit'])) for r in rows(PZ)}

def replay(p,program):
    """Return value hyperedges. Coverage includes initial and overwritten registers."""
    st,ts,lim=p
    r=st+[0]*(48-len(st))
    seen=set(st)
    out=[]
    if len(program)>4096: raise ValueError('too long')
    for op,i,j,k in program:
        if not (0<=i<48 and 0<=j<48 and 0<=k<48): raise ValueError('register index')
        a,b=r[i],r[j]
        if a==0 or b==0: raise ValueError('undefined register')
        if op=='+': v=a+b
        elif op=='-': v=a-b
        elif op=='*': v=a*b
        elif op=='/' and a%b==0: v=a//b
        else: raise ValueError('operation')
        if not 0<v<=lim: raise ValueError('range')
        if op in '+*' and b<a: a,b=b,a
        r[k]=v
        out.append((v,op,a,b))
        seen.add(v)
    if not seen.issuperset(ts): raise ValueError('coverage')
    return out
def signature(values): return sha(compact(sorted(values)).encode())

def csvbytes(programs):
    buf=io.StringIO(newline='')
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['id','program'])
    for k,v in programs.items(): w.writerow([k,v if isinstance(v,str) else compact(v)])
    return buf.getvalue().encode()

def verify(path):
    x=subprocess.run([EXE,'verify','--input',PZ,'--submission',path],text=True,capture_output=True,timeout=40)
    raw=x.stdout+x.stderr
    m=re.search(r'VERIFIED puzzles=1000 score=(\d+) coverage=InitialAndWrites input_sha256=(\w+) submission_sha256=(\w+)',raw)
    if x.returncode or not m or m[2]!=INPUT_HASH or m[3]!=sha(Path(path).read_bytes()):
        raise ValueError(raw[:350])
    return dict(score=int(m[1]),puzzles=1000,errors=0,sha256=m[3],log=raw.strip())

def select(candidates,cap=64):
    """Keep the cheapest realization of each value set. Distance on helpers only."""
    unique={}
    for c in sorted(candidates,key=lambda x:x['length']):
        unique.setdefault(c['sig'],c)
    pool=list(unique.values())
    if len(pool)<=cap: return pool
    keep=pool[:min(5,cap)]
    rest=pool[len(keep):]
    dist=[1.0]*len(rest)
    while len(keep)<cap:
        for pivot in (keep if len(keep)==5 else keep[-1:]):
            a=pivot['vals']
            for i,c in enumerate(rest):
                b=c['vals']
                both=len(a & b)
                dist[i]=min(dist[i],1-both/max(1,len(a)+len(b)-both))
        j=max(range(len(rest)),key=lambda i:dist[i]-0.005*(rest[i]['length']-keep[0]['length']))
        keep.append(rest.pop(j))
        dist.pop(j)
    return keep

def member(p,program,src):
    e=replay(p,program)
    vs={v for v,*_ in e}-set(p[0])-set(p[1])
    return dict(program=program,src=src,length=len(e),sig=signature(vs),vals=vs)

def persist(candidates): return [{k:v for k,v in c.items() if k!='vals'} for c in candidates]
def populate(p,entries):
    pop=[]
    for m in entries:
        c=member(p,m['program'],m['src'])
        if c['sig']!=m['sig'] or c['length']!=m['length']: raise ValueError('DAG signature mismatch')
        pop.append(c)
    return pop
