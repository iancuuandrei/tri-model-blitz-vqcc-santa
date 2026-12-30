# SPDX-License-Identifier: Apache-2.0
"""Local CPU-only environment, verified inputs and GF(2) analysis."""
import os,sys,ctypes as ct,hashlib,time,json,math,random,itertools,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
assert sys.platform=='win32' and __debug__
sys.dont_write_bytecode=True
for k in ['TMP','TEMP','TMPDIR']:os.environ[k]=str(ROOT)
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4<<20),ct.c_size_t(435000000),4)
class Counter(ct.Structure):
    _fields_=[('size',ct.c_uint32),('faults',ct.c_uint32),('peak',ct.c_size_t),('other',ct.c_size_t*7)]
def rss():
    c=Counter();c.size=ct.sizeof(c)
    assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(c),c.size)
    assert c.peak<=450000000 and 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
    return c.peak
import numpy as np
from table_prep77 import reconstruct_u_vectors
import compiler38_77 as lead
import compiler47_77 as old47
import kmb77 as km
R77=ROOT.parent/'chem_neon77_hybrid_38_47_allgreen'
R78=ROOT.parent/'chem_astra_v6apex_rtx5050_allgreen'
R80=ROOT.parent/'chem_astra80_cartesian_subtrees_and_compiler'
OV=ROOT.parents[1]/'data/official/verifiers/dfthcsos'
names={'f10':'submission_11_127_37_f10_sweep10','f12':'submission_11_127_42_f12_strict12'}
files={'77':R77/'release/submission.npz',**{k:R78/(v+'.npz') for k,v in names.items()}}
def read(p):return json.loads(Path(p).read_text('utf8'))
def save(p,z):Path(p).write_text(json.dumps(z,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n','utf8')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(x).hexdigest()
def csvwrite(p,rows):
    with open(p,'w',encoding='utf8',newline='') as f:
        o=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        o.writeheader();o.writerows(rows)
def pack(x):return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def unpack(x,n):return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
bits=lead._bits
xor=lambda a,m:lead._mul_basis(m,a)
def gd(y):return (y>>6)^((y>>5)&1)
def gauge(y,M=16):
    x=gd(y)
    assert np.array_equal(x,x[::M][np.arange(len(x))//M])
    return [pack(v) for v in x[::M,:5].T]
def plant(q,e,g):
    # #80 synth.plant, extended to arbitrary blocks per address.
    w=q.astype('i8').copy(); s=np.zeros((len(w),76),'i8')
    for k in range(74,-1,-1):
        p,c=e[k]
        t=w[:,k]*(1-2*(s[:,p]^s[:,c]))%128
        flip=(t>>6)^((t>>5)&1)^g[:,k%5]
        w[:,k]=t^(flip<<6)
        s[:,p]^=flip
    assert np.array_equal(gd(w),g[:,np.arange(75)%5])
    err=float(np.max(abs(reconstruct_u_vectors(w/64,e)-(1-2*s[:,:1])*reconstruct_u_vectors(q/64,e))))
    assert err<1.e-13
    return w.astype('u1'),err
def table(case,M=None):
    f=files[case]
    z=np.load(f,allow_pickle=False);q=z['angle_words'];e=z['tree_edges']
    if case=='77':
        assert sha(f)==read(R77/'release/manifest.json')['submission_npz_sha256']
        return q,dict(gauge=gauge(q),sha256=sha(f),post_sign_sha256=digest(q.tobytes()))
    r=read(f.with_suffix('.widths.json')); assert sha(f)==r['sha256']
    assert read(f.with_suffix('.constraints.json'))['sha256']==r['sha256']
    if M==16:
        gg=gauge(table('77')[0]);g=np.array([unpack(v,93) for v in gg]).T[np.arange(len(q))//16]
    else:
        gg=r['gauge'];g=np.array([unpack(v,185) for v in gg]).T[np.arange(len(q))//8]
    y,err=plant(q,e,g)
    if M!=16:assert digest(y.tobytes())==r['post_sign_sha256']
    return y,dict(r,gauge=gg,err=err,post_sign_sha256=digest(y.tobytes()))
def ends(y,k):
    nxt=y[:,5*k:5*k+5]
    return (np.zeros_like(nxt) if not k else y[:,5*k-5:5*k]),nxt
def dbits(q):return ((q[:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(q),30)
def payload(q):return (dbits(q).astype('u8')@(np.uint64(1)<<np.arange(30,dtype='u8')))
def words(x,g):
    p=((x.astype('u8')[:,None]>>(6*np.arange(5,dtype='u8')))&63).astype('u1')
    return p|(((p>>5)^g)<<6)
def mixes(v,M):
    a=np.arange(len(v));return v^v[a%M]^v[a//M*M]^v[0]
def null(v):
    B={};ks=[]
    for i,c in enumerate(v.T):
        t=lead._add(B,pack(c),1<<i)
        if t is not None:ks.append(t)
    return ks
def colbasis(V):
    b={};ix=[];out=[]
    for j,c in enumerate(V.T):
        v=pack(c);a=lead._solve(b,v)
        if a is None:
            a=1<<len(ix);lead._add(b,v,a);ix.append(j);out.append(0)
        for k in bits(a):out[k]|=1<<j
    return ix,out
def invariants(x,y,M=16):
    a=np.arange(len(y));d=dbits(x^y);p=dbits(x)
    E=null(d);H=null(d^d[a//M*M]);L=null(d^d[a%M]);S=null(mixes(d,M))
    PH=null(np.vstack([d,p^p[a//M*M]]));SEP=null(np.vstack([d,mixes(p,M)]))
    return dict(m=30-len(S),exact=len(E),pure_high_exact=len(PH),separable_exact=len(SEP),high_delta=len(H),low_delta=len(L),additive_delta=len(S),
       exact_masks=E,high_masks=H,low_masks=L,separable_masks=S,high_control_masks=PH,sep_control_masks=SEP)
def census():
    cases={}
    for case,M in [('77',16),('f10',8),('f12',8),('f10',16),('f12',16)]:
        y,r=table(case,M)
        info=[dict(k=k,**invariants(*ends(y,k)),m8=invariants(*ends(y,k),8)['m']) for k in range(15)]
        print(case,M,'hash',digest(y.tobytes()),'err',r.get('err'))
        for d in info:
            if d['m']<30:print([d[v] for v in ['k','m8','m','exact','pure_high_exact','separable_exact','high_delta','low_delta','additive_delta']])
        cases[f'{case}_g{M}']=dict(sha256=r['sha256'],post_hash=digest(y.tobytes()),error=r.get('err',0),rows=info)
    save('census.json',cases)
if __name__=='__main__':census();print(rss())
