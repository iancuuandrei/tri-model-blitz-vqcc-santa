# SPDX-License-Identifier: Apache-2.0
"""Reversible squarefree padding for D and N of the monic front.
Public non-split factors encode the binary digits of the deficit. Clean flags
from the divisibility of the output. No weight, pivot or padding advice."""
from core import *
from chart import equal,lincols
from pivot import TestSim,zero,g,bitpack
from lifting import rational
from direct import special
from functools import cache
def trace(x):
    y=0
    for _ in range(12):y^=x;x=M.mul(x,x)
    assert y in (0,1)
    return y
@cache
def plan_blocks():
    roots=set(int(d) for d in places())
    candidates=iter(d for d in range(1,4096) if d not in roots and trace(d))
    blocks=[]
    for r in (32,16,8,4,2):
        marks=[next(candidates) for _ in range(r//2)]
        f=[1]
        for d in marks:f=M.pmul(f,[d,1,1])
        assert len(f)==r+1 and f[-1]==1 and f[0]
        blocks.append((r,tuple(marks),tuple(f)))
    return tuple(blocks)
@cache
def padding(a):
    assert 0<=a<=35
    h=[0,1] if a&1 else [1]
    for r,_,f in plan_blocks():
        if a&r:h=M.pmul(h,list(f))
    assert len(h)==a+1 and h[-1]==1
    return tuple(h)
def mark(sim,D,d,c):
    # D0,D1 hold the two residues during a single public affine readout.
    def conjugate():
        lo,hi=0,1
        for j in range(2,36):
            lo,hi=M.mul(d,hi),lo^hi
            if j<35:
                for target,coeff in zip(D[:2],(lo,hi)):
                    if coeff:sim.xor_linear_cols(D[j],target,lincols(coeff))
            else:
                for target,coeff in zip(D[:2],(lo,hi)):
                    for t in g.bits(coeff):sim.x(target[t])
    conjugate()
    zero(sim,D[0]+D[1],c)
    conjugate()
def prefix(sim,D,r,c):
    bits=sum(D[:r],[])
    if r<=4:
        zero(sim,bits,c)
        return
    # 24 independent zero tests share one scratch bank then combine.
    size=len(bits)//24
    flags=sim.alloc(24)
    assert size*24==len(bits)
    def pieces():
        for j,z in enumerate(flags):zero(sim,bits[j*size:(j+1)*size],z)
    pieces()
    for z in flags:sim.x(z)
    zero(sim,flags,c)
    for z in flags:sim.x(z)
    pieces();sim.release(flags)
@cache
def fan(f):
    return tuple(tuple((i,j) for i,a in enumerate(f[:-1]) if a for j in g.bits(lincols(a)[b])) for b in range(12))
def convert(sim,D,N,r,f,c,back):
    # One CCX per input bit fans out to a fixed public binary column.
    # Outputs are all strictly lower than the source. Increasing source order
    # avoids reading any modified source. D35 is an implicit constant.
    def top():
        for col,j in fan(f)[0]:sim.cx(c,D[35-r+col][j])
    if back:top()
    for i in (reversed(range(r,35)) if back else range(r,35)):
        for row in (D,N):
            for bit,vec in enumerate(fan(f)):
                targets=[row[i-r+col][j] for col,j in vec]
                v=targets[0]
                for t in targets[1:]:sim.cx(v,t)
                sim.ccx(c,row[i][bit],v)
                for t in reversed(targets[1:]):sim.cx(v,t)
    if not back:top()
def circuit(sim,back=False):
    q=[list(range(12*i,12*(i+1))) for i in range(70)]
    D,N=q[:35],q[35:]
    count=collections.Counter();path={}
    for r,marks,f in (reversed(plan_blocks()) if back else plan_blocks()):
        c=sim.alloc(1)
        def detect(use_remainder):
            t=sim.t_count()
            if use_remainder:mark(sim,D,marks[0],c)
            else:prefix(sim,D,r,c)
            count['tag' if use_remainder else 'prefix']+=sim.t_count()-t
        detect(back)
        path[r]=sim.v[c]
        t=sim.t_count()
        convert(sim,D,N,r,f,c,back)
        assert sim.t_count()-t==24*(35-r)
        count['multiply']+=sim.t_count()-t
        detect(not back)
        sim.release(c);sim.check_clean()
    return dict(count),path
def rebase(d,n):
    # CPU-only expectation in increasing degree. Neither val nor out is an
    # input to circuit(). Rebase the common factor while preserving N/D.
    val=np.argmax(d!=0,axis=0)
    out=np.empty_like(d);num=np.empty_like(n)
    for a0 in np.unique(val):
        a=int(a0);ix=val==a
        assert not n[:a,ix].any()
        f=poly(list(padding(a)))
        out[:,ix]=prod(d[a:,ix],f)
        if a==35:num[:,ix]=0
        else:num[:,ix]=prod(n[a:,ix],f)
    return out,num,val
def cases(src):
    z=np.empty((70,len(src)),np.uint16)
    changed=np.empty_like(z)
    val=np.empty(len(src),np.int32)
    source=hashlib.sha256()
    for j in range(0,len(src),4096):
        sl=slice(j,j+4096)
        n,d=rational(src[sl].T.astype(np.int32),35)
        source.update(np.vstack((n,d[1:])).T.astype('<u2').tobytes())
        D,N,v=rebase(d[::-1],n[::-1])
        val[sl]=v
        z[:,sl]=np.vstack([d[1:][::-1],n[::-1]])
        changed[:,sl]=np.vstack([D[:35],N])
    return z,changed,val,source.hexdigest()
def trial(src):
    z,target,val,hh=cases(src)
    q=[list(range(12*i,12*(i+1))) for i in range(70)]
    sim=TestSim(z,47,840)
    init=sim.v.copy()
    counts,path=circuit(sim)
    equal(sim,q,target)
    for r,flag in path.items():assert flag==bitpack(((val&r)!=0).astype(np.int32))[0]
    ops=sim.ops.copy()
    masks=sim.next_mid
    phase=0
    for i in range(7,840,13):
        phase^=sim.v[i]
        sim.z_ext(i,sim.one)
    after=sim.ops.copy()
    rev,walk=circuit(sim,True)
    assert path==walk and counts==rev and sim.ops-after==ops
    assert init==sim.v and sim.phase==phase
    sim.check_clean()
    assert 2*masks==sim.next_mid and sim.hmr_checked_lanes==len(src)*sim.next_mid
    assert sim.t_count()==2*sum(counts.values())==8332 and sim.peak==887
    return dict(merged_sha256=hh,raw_DN_sha=sha(z.T),converted_DN_sha=sha(target.T),rows=len(src),
        deficits=np.bincount(val,minlength=36).tolist(),singular_without_conversion=pop(val>=2),
        ledger=dict(peak_Q=sim.peak,costs_one_way=counts,ops_each=dict(ops),T_both=sim.t_count(),
                    HMR_masks=sim.next_mid,max_pending=sim.hmr_peak),
        HMR_checks=sim.hmr_checked_lanes,value_errors=0,phase_errors=0,dirty_scratch=0)
def main():
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    oracle=read(ROOT/'receipts'/'direct.json')['VERIFIED']
    assert sha(src)==oracle['raw_70_moments_sha256']
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::137][:700],src[-14:]])
    directed=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)]).T.astype(np.uint16)
    batch=trial(directed)
    assert batch['rows']==631 and min(batch['deficits'])==1
    print('VERIFIED all deficits',batch['ledger'],flush=True)
    full=trial(src)
    assert full['ledger']==batch['ledger']
    print('VERIFIED padding',full['rows'],full['HMR_checks'],full['singular_without_conversion'],flush=True)
    if fast:return
    assert full['merged_sha256']==read(ROOT/'astra_lift'/'receipt.json')['VERIFIED']['words']['merged_sha256']
    assert full['rows']==102414
    store('bridge',dict(VERIFIED=dict(
        scope='In-place common padding only. D monic, N unweighted. Degree-free circuit with 840 live data bits. No scan or key equation.',
        weighted=102400,historical=14,source_hash=sha(src),blocks=plan_blocks(),local=full,directed=batch,
        public_places=list(map(int,places())),HMR_checks=full['HMR_checks']+batch['HMR_checks']),
        PROJECTED=dict(both_T_if_combined=full['ledger']['T_both'],new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
