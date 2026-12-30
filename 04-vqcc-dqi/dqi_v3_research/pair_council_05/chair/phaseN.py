# SPDX-License-Identifier: Apache-2.0
"""R5. Based on R2 chair/phase16.py and clean_sheet_290/chair/scale.py.
Only the classical scaling bank and reference boundary change. Mask restoration is required.
"""
import numpy as np
from collections import Counter
import gc,time,hashlib,json,sys,psutil
from functools import lru_cache
from anchors import BASE, factors, vmul, sha
from phase16 import exp, weights, prior, neon, phase, scale
Z=factors()
A=Z^2
B=Z^4
AB=vmul(A,B)
assert np.all(AB)
def boundary(j,e):
    return vmul(scale['boundary'](j,e,keep_s0=False), AB[exp[j]])
@lru_cache(maxsize=1)
def schedules():
    mul=scale["multiply"]
    plans=[b""]
    for x in exp[1:]:
        factor=mul(int(x),int(AB[x]))
        inv=int(exp[1+(-int(scale["lg"][factor]))%4095])
        assert mul(inv,factor)==1
        rows=[mul(inv,1<<i) for i in range(12)]
        goal=rows.copy()
        prog=[]
        def add(src,dst):
            rows[dst]^=rows[src]
            prog.append(12*src+dst)
        for i in range(12):
            if not (rows[i]>>i)&1:
                add(next(k for k in range(i+1,12) if (rows[k]>>i)&1),i)
            for k in range(12):
                if k!=i and (rows[k]>>i)&1:add(i,k)
        assert rows==[1<<i for i in range(12)]
        for op in reversed(prog):
            s,d=divmod(op,12)
            rows[d]^=rows[s]
        for j in range(12):
            assert rows[j]==goal[j] and mul(factor,rows[j])==1<<j
        plans.append(bytes(reversed(prog)))
    return plans
def masks(table,ops,reverse=False):
    for j,prog in enumerate(schedules()):
        for code in (reversed(prog) if reverse else prog):
            src,dst=divmod(code,12)
            table[dst][j]^=table[src][j]
        ops["BIT_INVERT_IF"]+=len(prog)

def run(quick=False):
    start=time.monotonic()
    rng=np.random.default_rng(prior['seed'])
    p=weights();virtual=np.argsort(exp)
    logs=[];neg=0; full_boundary=hashlib.sha256()
    rows=prior["cohorts"] if not quick else [{"n":48,"directed":False}]
    for batch,record in enumerate(rows):
        assert psutil.Process().memory_info().rss<194000000
        n=record['n']
        k=np.array(list(range(36))+[35]*4) if record['directed'] else rng.choice(36,size=n,p=p)
        a=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(n)]).astype(np.uint16)
        a[np.arange(35)>=np.asarray(k)[:,None]]=0
        a.sort(axis=1)
        e=rng.integers(1,4096,a.shape,dtype=np.uint16)
        e[a==0]=0
        if record['directed']:
            a[-4:]=np.array([np.arange(1,36),np.arange(4061,4096),np.arange(35)*117+1,np.arange(110,145)])
            e[-4:]=np.array([np.full(35,1),np.full(35,4095),1<<(np.arange(35)%12),np.arange(1,36)])
        data_hash=hashlib.sha256(a.tobytes()+e.tobytes()).hexdigest()
        M,target=neon["make_mask_bank_and_ref_phase"](rng,a,e)
        if not record['directed']:neg+=target.bit_count()
        digest=neon["table_digest"](M,n)
        if not quick:
            assert digest==record['mask_bank_sha256']
            assert data_hash==record['support_and_values_sha256']
        x=exp[a];g=boundary(a,e)
        ix=np.argsort(x,axis=1)
        x=np.take_along_axis(x,ix,axis=1);g=np.take_along_axis(g,ix,axis=1)
        full_boundary.update(np.hstack([x,g]).tobytes())
        aux=Counter()
        masks(M,aux)
        for col in M:col[:]=[col[j] for j in virtual]
        neon['anf_transform_bank'](M)
        r=phase(x,g,M,target)
        if record["directed"] or quick:
            # An additional run shuffles positions inside each bin while leaving masks unchanged.
            shuffle=np.argsort(100*(x>>8).astype(np.int32)+np.arange(34,-1,-1),axis=1)
            assert phase(np.take_along_axis(x,shuffle,axis=1),np.take_along_axis(g,shuffle,axis=1),M,target)==r
        neon['anf_transform_bank'](M,True)
        for col in M:col[:]=[col[j] for j in exp]
        masks(M,aux,True)
        assert neon["table_digest"](M,n)==digest
        aux['BIT_INVERT_IF']+=2*12*12*2048
        aux['BIT_STORE0']=14
        r["ops"].update(aux)
        if batch==0:ledger=r
        assert ledger==r
        logs.append(dict(n=n,directed=record['directed'],mask_bank_sha256=digest,support_and_values_sha256=data_hash))
        M.clear();del M;gc.collect()
        print("VERIFIED phaseN",batch,n,"peak",psutil.Process().memory_info().peak_wset,flush=True)
    print("VERIFIED",ledger)
    if quick:return
    assert logs==prior["cohorts"] and neg==prior['negative_target_signs_random']
    info=dict(scope="16 bins, power basis positions and values g*(x^35+4)*(x^35+2), all 4095 independent classical masks per weighted input.",
        weighted=102400,directed=40,directed_same_masks_permuted_again=40,cohorts=logs,negative_signs=neg,
        weighted_pair_sha256_including_directed=full_boundary.hexdigest(),invertible_mask_rows=4095*12,
        HMR_coefficients_weighted=102400*ledger['ops']['HMR'],phase_errors=0,restoration_errors=0,
        unpaid_HMR=0,ledger=ledger,seconds=round(time.monotonic()-start,3),peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    (BASE/'receipts'/'phaseN.json').write_text(json.dumps({"VERIFIED":info},indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":run('--quick' in sys.argv)
