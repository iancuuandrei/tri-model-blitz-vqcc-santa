# SPDX-License-Identifier: Apache-2.0
"""Physically connect the Horner chart, the packed solve and both conversions.
No injected values between the 840 input and output wires. Probe phase only."""
from core import *
from chart import sqrt_words,triangular,equal
from pivot import xorprod
from splice import slides,tr
from cross import member
from direct import locator
ng=member('neon_gram')
def circuit(sim,inv,r,y):
    q=[list(range(12*i,12*(i+1))) for i in range(70)]
    A=q[1:35:2];B=q[:34:2];gamma=q[34]
    rhs=q[35:];Y=rhs[2::2][::-1];V=rhs[1::2][::-1]
    L=q[2:35][::-1];br=q[2:35:2][::-1]
    parts=collections.Counter()
    def entry():
        if not inv:triangular(sim,L,rhs[1:],1)
        for word,dst in zip(br,rhs[1::2]):xorprod(sim,word,rhs[0],dst)
        if inv:triangular(sim,L,rhs[1:],1,True)
    def finish():
        if inv:triangular(sim,L,rhs[1:][::-1],1,True)
        for word,src in zip(br,rhs[1::2]):xorprod(sim,word,src,rhs[0])
        if not inv:triangular(sim,L,rhs[1:][::-1],1)
    def proper():
        for u,w in zip(A,B):xorprod(sim,u,gamma,w)
    def convert():
        def exchange():
            for a,b in zip(Y,V):sim.swap(a,b)
        if inv:exchange()
        for row in (Y,V):triangular(sim,A[::-1],row,1,not inv)
        if not inv:exchange()
    def section(tag,op):
        t=sim.t_count()
        val=op()
        parts[tag]+=sim.t_count()-t
        return val
    sqrt_words(sim,q)
    if inv:
        section('finish',finish);equal(sim,rhs,y)
        section('convert',convert)
    else:
        section('entry',entry);equal(sim,rhs,r)
    section('proper',proper)
    flags=section('core',lambda:slides(sim,A,B,[Y,V],inv))
    section('proper',proper)
    if inv:
        equal(sim,rhs,r)
        section('entry',entry)
    else:
        section('convert',convert)
        equal(sim,rhs,y);section('finish',finish)
    sqrt_words(sim,q,True)
    sim.check_clean()
    return dict(parts),flags
def prepare(src):
    z=np.empty((70,len(src)),np.uint16)
    r=np.empty((35,len(src)),np.uint16);y=np.empty_like(r);k=np.empty_like(r)
    for i in range(0,len(src),4096):
        sl=slice(i,i+4096);s=src[sl].T.astype(np.int32)
        d=locator(s)[0]
        a,b,w,_,_=ng.bez_word_reference(d,s[:35])
        z[:,sl]=np.vstack([d[:-1],s[:35]])
        r[:,sl]=a;y[:,sl]=b;k[:,sl]=sq(w)
    return z,r,y,k
def main():
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    oracle=read(ROOT/'neon_gram'/'receipt.json')['VERIFIED']
    old=read(ROOT/'receipts'/'splice.json')['VERIFIED']
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::137][:700],src[-14:]])
    z,r,y,k=prepare(src)
    if not fast:
        assert sha(r.T)==oracle['r_bez_sha256'] and sha(y.T)==oracle['y_bez_sha256']
        assert sha(np.vstack((z[:35],k)).T)==oracle['monic_D_K_sha256']==old['sha_DK']
    sim=tr.GateReplay(z);start=sim.v.copy()
    cost,flags=circuit(sim,False,r,y)
    equal(sim,[list(range(12*i,12*i+12)) for i in range(35,70)],k)
    assert sim.v[:420]==start[:420]
    print('VERIFIED Horner forward',cost,flush=True)
    ops=sim.ops.copy();phase=0
    for bit in range(420,840,13):
        phase^=sim.v[bit]
        sim.z_ext(bit,sim.one)
    after=sim.ops.copy()
    rev,walk=circuit(sim,True,r,y)
    assert cost==rev and walk==flags and sim.v==start and sim.phase==phase and sim.ops-after==ops
    assert sim.peak==936 and sim.next_mid==243408 and sim.hmr_checked_lanes==len(src)*243408
    assert 2*(cost['entry']+cost['finish'])==oracle['jtilde_chart']['chart_T']==26544
    assert cost['core']==old['parts_each']['packed'] and cost['convert']==4536 and cost['proper']==1428
    assert sim.t_count()==2*sum(cost.values())==4079124
    print('VERIFIED Horner complete local',len(src),sim.t_count(),flush=True)
    if fast:return
    store('horner',dict(VERIFIED=dict(
        scope='D monic + low moments to D,K and back, actual gates. Linear phase witness, no front or full scan.',
        weighted=102400,historical=14,source_hash=sha(src),
        sha_DK=oracle['monic_D_K_sha256'],sha_r=sha(r.T),sha_y=sha(y.T),peak_Q=sim.peak,
        parts_each=cost,T_both=sim.t_count(),ops_each=dict(ops),HMR_both=sim.next_mid,HMR_checks=sim.hmr_checked_lanes,
        delta_vs_splice=sim.t_count()-old['both_T_if_input_is_D_and_low_moments'],
        value_errors=0,phase_errors=0,dirty_scratch=0),PROJECTED=dict(new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
