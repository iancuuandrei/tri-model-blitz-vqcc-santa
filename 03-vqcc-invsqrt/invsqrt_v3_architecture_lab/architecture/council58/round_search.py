# SPDX-License-Identifier: Apache-2.0
"""Search for zero-product phase improvements using the inactive low wire.
Independent integer phase evaluation. Candidate fits always replay x=1..N.
"""
from pathlib import Path
import os,sys,math,json,hashlib
for e in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[e]='1'
HERE=Path(__file__).resolve().parent
BASE=HERE/'engine'
sys.path.insert(0,str(BASE))
import numpy as np
from oracle import config
from angles import WITNESS
from numeric import reference,main
from exception import offset,adjust_pre_div2
from folded import correction
from idle import folded_bit
from router import observable
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
N=3133452
S=1<<28
def save(path,data):
    (HERE/path).write_text(json.dumps(data,indent=2)+'\n')
def batches(n=N):
    for i in range(0,n,65536):yield slice(i,min(n,i+65536))
def cache():
    f=HERE/'base.npy'
    if f.exists():return np.load(f,mmap_mode='r')
    db=np.empty(N,dtype=[('q','u1'),('k','u1'),('u','i4'),('f','u1'),('ref','u8'),('tol','i8')])
    for sl in batches():
        x=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        k,q,p,_,_=adjust_pre_div2(x);u=2*p+correction()[(p>>7)+2048]
        y=folded_bit(q,u,k)
        r,t=reference(x)
        db[sl]['k']=k;db[sl]['q']=q;db[sl]['u']=u;db[sl]['f']=y
        db[sl]['ref']=r-(offset(x).astype(np.uint64)<<61);db[sl]['tol']=t
    np.save(f,db);return db
def columns(db,which=0):
    w=np.empty(len(db),np.int64);e=np.empty_like(w)
    for sl in batches(len(db)):
        a=db[sl];k=a['k'].astype(np.int64);q=a['q'].astype(np.int64)
        u=a['u'].astype(np.int64)^a['f']
        if isinstance(which,int):u^=which
        else:u^=which[sl]
        y,r=main(q,u)
        w[sl]=observable(y,k)
        e[sl]=((w[sl].astype(np.uint64)<<28)-a['ref']).view(np.int64)
    return w,e
def apply(w,delta):
    mask=(np.arange(256)[:,None]>>np.arange(8))&1
    table=mask@np.pad(np.asarray(delta,dtype=np.int64),(0,7)).reshape(5,8).T
    z=table[(w&255),0]
    for j in range(1,5):z+=table[(w>>(8*j))&255,j]
    return z
def initial(we,db):
    a=config('root')
    return db['tol']-np.abs(we[1]+apply(we[0],a['delta'])+a['bias'])
def objective(m):return 33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+0.25
def screen():
    db=cache()
    s=[]
    for j in range(4):
        we=columns(db,j);s.append(initial(we,db))
        if not j:assert s[0].min()==config('root')['margin']
        print('choice',j,int(s[-1].min()),sum((s[-1]<0).astype(np.int64)),flush=True)
    s=np.array(s)
    for cap in (38669880,45000000,50000000,60000000,75000000,100000000,150000000):
        print(cap, [int((np.max(s[:i],0)<cap).sum())for i in [1,2,4]],'mandatory',[(int((np.min(s[:i],0)<cap).sum())) for i in [2,4]],flush=True)
    for i in (1,2,4):
        a=np.max(s[:i],0);inds=np.argsort(a)[:10]
        print('min',i,a[inds],inds+1,flush=True)
    np.save(HERE/'slack.npy',s)
if __name__=='__main__':screen()
