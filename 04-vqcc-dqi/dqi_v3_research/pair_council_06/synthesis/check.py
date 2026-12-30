# SPDX-License-Identifier: Apache-2.0
r"""Run using python -I -B ..\guard.py check.py from the assigned folder.
The transfer receipt is a saved independent trial. Reuse it only when its code and inputs match.
"""
import json, hashlib, time, psutil
from pathlib import Path
import numpy as np
from transfer import decode, root_pair, prod, mul, power, coef, reverse6, dual_sum, plus
from graded import derivative
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
def sha(x):return hashlib.sha256(x).hexdigest()
def get(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def read(k):return get(BASE/'receipts'/(k+'.json'))['VERIFIED']
def previous():
    snap=HERE/'transfer_receipt.json'
    cached=get(snap) if snap.exists() else None
    if cached:
        h=cached['VERIFIED']['source_hashes']
        h['synthesis/transfer_check.py']=h.pop('synthesis/check.py')
        if all((BASE/p).exists() and sha((BASE/p).read_bytes())==old for p,old in h.items()):
            return cached,sha(snap.read_bytes())
    # If the saved evidence is absent or stale, regenerate it with the same guard.
    import transfer_check
    transfer_check.main()
    fresh=get(HERE/'receipt.json')
    fresh['VERIFIED']['source_hashes']['synthesis/transfer_check.py']=sha((HERE/'transfer_check.py').read_bytes())
    return fresh,None

def gates():
    """Disjoint physical ids X[0:420], N[420:840], h[1:35], clean ancillas up to 875."""
    ops=[]
    def emit(*op):
        assert len(op)==len(set(op)) and min(op)>=0 and max(op)<876
        ops.append(op)
    def ccx_path(c,target,i):
        # A six-control X. 4 clean work bits for the first 32 sites.
        clean=i<=31
        tmp=list(range(841+i,845+i)) if clean else [420,421,422,423]
        assert len(set(c+[target]+tmp))==11
        path=[(c[0],c[1],tmp[0])]+[(tmp[j-1],c[j+1],tmp[j]) for j in (1,2,3)]
        for block in ([path] if clean else [path,path[1:]]):
            for op in block:emit(*op)
            emit(tmp[-1],c[-1],target)
            for op in reversed(block):emit(*op)
    h=[11]+list(range(840,874))
    for i in range(34):
        left=12*i;right=left+12
        emit(right+11,h[i+1])
        eq=list(range(right+6,right+11))
        for t in eq:emit(t-12,t);emit(t)
        ccx_path([h[i]]+eq,h[i+1],i)
        for t in eq:emit(t);emit(t-12,t)
    prefix=ops.copy()
    for i in range(35):
        target=420+12*i
        emit(h[i],target)
        if i<34:
            x=12*(i+1)
            emit(x+11,h[i+1]);emit(x)
            for j in range(6):emit(h[i+1],x+j,target+j)
            emit(x);emit(x+11,h[i+1])
    ops+=prefix[::-1]
    assert max(max(g) for g in ops)==875
    assert sum(len(g)==3 for g in ops)==844
    return ops

def run(W,n,ops):
    w=W.copy()+[0]*36
    one=(1<<n)-1
    for op in ops:
        if len(op)==1:w[op[0]]^=one
        elif len(op)==2:w[op[1]]^=w[op[0]]
        else:w[op[2]]^=w[op[0]]&w[op[1]]
    assert not any(w[840:]) and w[:420]==W[:420]
    return w[:840]
def pack(x):
    return [int.from_bytes(np.packbits((v>>j)&1,bitorder='little'),'little') for v in x.T for j in range(12)]
def trial(batch,ops):
    data=batch.copy()
    before=pack(data)
    p=data[:,:35]>>6
    assert np.all(p[:,:-1]<=p[:,1:])
    # Independent reference, segmented by explicit starts. Derivative coefficient
    # j of D' is D[j+1] for j even, with 1 at the implicit monic boundary.
    new=np.ones_like(p,dtype=bool);new[:,1:]=p[:,1:]!=p[:,:-1]
    pos=np.arange(35,dtype=np.uint16)
    local=pos-np.maximum.accumulate(pos*new,axis=1)
    nxt=np.ones_like(p)
    nxt[:,:-1]=np.where(new[:,1:],1,data[:,1:35]&63)
    data[:,35:]^=np.where((p>=32)&((local&1)==0),nxt,np.uint16(0))
    after=run(before,len(data),ops)
    assert after==pack(data)
    assert run(after,len(data),ops[::-1])==before
    return data

def local_mask():
    info=read('tower')
    x=np.load(BASE/'tmp'/'tower6.npy',mmap_mode='r',allow_pickle=False)
    assert sha(memoryview(x))==info['sha_h6']
    n=len(x);assert n==info['weighted']+info['directed']
    ops=gates()
    digest=hashlib.sha256()
    for i in range(0,n,8192):digest.update(trial(x[i:i+8192],ops).tobytes())
    # Directed non-polynomial payloads for all cut locations. Deliberately allow
    # an arbitrary stored N and change D between equal and distinct tags.
    rows=[]
    for i in range(36):
        for v in [0,1,2,31]:
            tags=[v]*i+[32+v]*(35-i)
            rows.append([64*p+((13*j+i)&63) for j,p in enumerate(tags)]+
                        [((907*j+101*i+v)&4095) for j in range(35)])
    trial(np.array(rows,dtype=np.uint16),ops)
    # Independent polynomial check of the intertwining identity for the first 24 cache rows.
    extra=trial(x[:24],ops);differences=0
    for src,dst in zip(x[:24],extra):
        d,n0=reverse6(src)
        left,right=root_pair(decode(src,6))
        Q=prod(left[0],derivative(right[0]))
        assert dual_sum(*left,*right)==(d,n0)
        assert reverse6(dst)==(d,plus(n0,Q))
        # Recover odd moments from Q/D and then chart S from the triangular identity.
        p=[]
        for j in range(35):
            t=coef(Q,34-j)
            for k in range(1,j+1):t^=mul(d[35-k],p[j-k])
            p.append(t)
        assert p[0]==(d[34]>>11)
        assert all(p[2*i]==mul(p[i],p[i]) for i in range(18))
        s=[]
        for j in range(17):
            t=0
            for a in range(j+1):
                t^=mul(d[35-2*a],p[2*(j-a)+1])^mul(d[34-2*a],mul(p[j-a],p[j-a]))
            assert t==coef(Q,33-2*j)
            s.append(power(t,2048))
        differences+=int(s!=p[1::2])
    assert differences>0
    sizes={k:sum(len(g)==i for g in ops) for i,k in enumerate(['X','CX','CCX'],1)}
    return dict(scope='Local h6 occupied-numerator XOR conjugate to N <- N+L*Rprime. No split cost included.',
        source_hash=info['sha_h6'],output_sha256=digest.hexdigest(),weighted=info['weighted'],
        directed=info['directed'],additional_cut_probes=len(rows),T_forward=sizes['CCX'],T_inverse=sizes['CCX'],
        peak_Q=876,HMR=0,ops_each=sizes,ops_sha256=sha(json.dumps(ops,separators=(',',':')).encode('ascii')),
        restored=True,errors=0,polynomial_intertwining_rows=24,chart_odd_moment_rows_different=differences)

def main():
    start=time.monotonic()
    report,oldhash=previous()
    m=read('mask');c=read('chart')
    assert c['sha_parent']==m['sha_parent'] and c['chart']['T']==c['restore']['T']==3864
    assert m['moments']['T']==m['moments_inverse']['T']==22528
    assert m['counted_moments']['T']==m['counted_moments_inverse']['T']==32768
    assert m['counted_numerator_T_each']==45116 and m['numerator_T_each']==34876
    assert not any(m[k] for k in ('unpaid_HMR','restoration_errors','errors'))
    v=report['VERIFIED']
    v['transfer_receipt_sha256']=oldhash
    v['local_h6_mask']=local_mask()
    v['chair_mask_chart']=dict(sha_parent=m['sha_parent'],moments=22528,numerator=34876,
         degree_and_moments=32768,degree_and_numerator=45116,chart_each=3864)
    for f in ['synthesis/check.py','chair/mask.py','chair/chart.py','receipts/mask.json','receipts/chart.json']:
        v['source_hashes'][f]=sha((BASE/f).read_bytes())
    v['mask_test_RSS']=psutil.Process().memory_info().peak_wset
    v['mask_test_s']=round(time.monotonic()-start,3)
    print('VERIFIED',v['local_h6_mask'],flush=True)
    (HERE/'receipt.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
