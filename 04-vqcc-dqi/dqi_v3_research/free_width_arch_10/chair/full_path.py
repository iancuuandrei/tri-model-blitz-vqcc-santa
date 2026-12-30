# SPDX-License-Identifier: Apache-2.0
"""One physical simulator from the paired tape through the full nonzero-point
phase kernel and back. The coefficient source is explicitly outside this test.
"""
from dual_solver17 import *
import idle35 as tape35
from rot35 import reverse_blocks
from projective import E as powers, L as logs
from double35 import paired,normal
from chart import lincols

def cases(quick):
    src,p=dw.data()
    start=0;buffers=[[],[],[]];stats={};roots=0
    for name in ('historical','directed','weighted'):
        actual=data6()[COHORTS[name]]
        l=len(actual)
        take=np.arange(l)
        if quick and name=='weighted':take=np.arange(0,l,79)
        ct=Counter();hh=Hs('tape','normalized_padded','P_D','S')
        for ix in range(0,len(take),2048):
            sample=take[ix:ix+2048]
            mask=sample+start
            raw=actual[sample,:70].T.astype(np.int32)
            t,m=paired(raw,Counter())
            A,B,k,first,jumps=normal(t);eq(m,k)
            d=src[mask,:36].T.astype(np.int32);eq(A[::-1],d)
            sep=ref.sqrt_table[d];a=sep[::2];b=sep[1::2]
            second,j,n=eligible(b,rem(a,b))
            keep=first&second
            ct['rows']+=len(m);ct['supported']+=pop(keep)
            ct['first_only']+=pop(first&~second);ct['second_only']+=pop(~first&second)
            ct['neither']+=pop(~first&~second)
            ct['paired_doubles']+=int(jumps[keep].sum());ct['terminal_doubles']+=int(j[keep].sum())
            pp=p[mask].T;out=np.vstack((d,src[mask,71:].T))
            roots+=int(m[keep].sum())
            for hb,v in zip(hh.values(),(t,out,np.vstack((pp,d)),raw)):hb.update(canonical_bytes(v[:,keep]))
            for dst,y in zip(buffers,(t,out,raw[[0,11,45,69]])):dst.append(y[:,keep].T.astype(np.uint16))
        start+=l
        stats[name]=dict(counts=dict(ct),hashes=hexes(hh))
    x,y,v=(np.vstack(z) for z in buffers)
    if not quick:
        assert stats['weighted']['counts']['supported']==102400 and stats['historical']['counts']['supported']==14
        assert stats['weighted']['counts']['paired_doubles']==731 and stats['weighted']['counts']['terminal_doubles']==356
    return x,y,v,stats,roots

def no_scratch(s):
    assert s.live==852 and all(not s.v[i] for i in s.spare)

def inlet(s,w,back):
    d=w[:36];payload=w[36:];B=d[1::2]
    if not back:sqrt_words(s,w)
    u=make(s,B[17],False)
    t=payload[34]
    if not back:scale(s,B[17],u,t,True)
    for x,y in zip(payload[:34:2],B):xorprod(s,t,y,x)
    if back:scale(s,B[17],u,t,False)
    clear(s,B[17],u,False)
    if back:sqrt_words(s,w,True)
    no_scratch(s)

def outlet(s,w,back):
    d=w[:36];payload=w[36:]
    if back:sqrt_words(s,w)
    diag=d[35]
    u=make(s,diag,False)
    def last():
        for x,y in zip(d[2::2],payload[1:34:2]):xorprod(s,x,y,payload[-1])
    if not back:last()
    triangle(s,d[::-1][1:],payload[:34],1,back,(diag,u))
    if back:last()
    clear(s,diag,u,False)
    if not back:sqrt_words(s,w,True)
    no_scratch(s)

@cache
def trace_masks():
    a=np.arange(4096,dtype=np.int32);v=a.copy()
    for _ in range(11):v=sq(v)^a
    assert (v<2).all() and pop(v)==2048
    mask=np.zeros(4096,np.int32)
    for i in range(12):mask^=v[mul(a,1<<i)]<<i
    return mask,v

def scan(s,d,k,probe,roots):
    # The four fixed mask families x^i are chosen as an independent phase
    # test: sum_{D(x)=0} x^i K(x) is exactly S_i. They are never used as
    # a shortcut by the circuit. Every nonzero point is always visited.
    n=s.n;mask,tr=trace_masks()
    lane=np.arange(n)%4
    planes=[int.from_bytes(np.packbits(lane==r,bitorder='little').tobytes(),'little') for r in range(4)]
    goal=int.from_bytes(np.packbits(tr[probe[np.arange(n),lane]],bitorder='little').tobytes(),'little')
    start=s.t_count();mid=s.next_mid;hits=0
    assert s.phase==0 and 0<goal.bit_count()<n
    for e in range(4095):
        scalars=[int(powers[e*j%4095]) for j in range(36)]
        def evaluate():
            for i in range(1,36):axpy(s,d[i],d[0],scalars[i])
        evaluate()
        for bit in d[0]:s.x(bit)
        q=d[0][0];stack=[]
        for bit in d[0][1:]:
            a=s.alloc(1);s.ccx(q,bit,a);stack.append((q,bit,a));q=a
        hits+=s.v[q].bit_count()
        for i,row in enumerate(k):
            # Controls depend only on public field constants and fixed masks.
            columns=[int(mask[powers[e*(i+power)%4095]]) for power in (0,11,45,69)]
            for j,u in enumerate(row):
                active=0
                for c,p in zip(columns,planes):
                    if c>>j&1:active|=p
                if active:s.cz(q,u,active)
        for u,v,w in reversed(stack):
            m=s.hmr(w);s.pay_cz(m[0],u,v);s.settle(m)
        for bit in d[0]:s.x(bit)
        evaluate()
    assert s.t_count()-start==s.next_mid-mid==45045
    assert hits==roots,(hits,roots)
    assert s.phase==goal,(s.phase^goal).bit_count()
    no_scratch(s)
    return goal,dict(nonzero_points=4095,mask_exponents=[0,11,45,69],root_incidents=hits,
                     phase_negative=goal.bit_count(),phase_sha=hashlib.sha256(goal.to_bytes((n+7)//8,'little')).hexdigest(),
                     scan_T=s.t_count()-start,scan_masks=s.next_mid-mid)

def program(t,want,raw,roots,with_scan,solver=solve_gates,scanner=scan):
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,49,840)
    before=s.v.copy();parts={}
    def charge(key,op,*args):
        t=s.t_count();result=op(s,*args)
        parts[key]=s.t_count()-t
        return result
    begin=s.t_count()
    tape35.reverse_only(s,regs);e=s.alloc(12);s.x(e[0]);w=[e]+regs
    debts={}
    for i in range(35):
        tape35.suppress(s,i,w)
        if i:tape35.front(s,i,w,debts)
        else:tape35.first_tick(s,w,False)
        tape35.inject(s,i,w)
    x,y=pg.layout(35)
    x=[w[j] for j in x];y=[w[j] for j in y]
    tape35.unfold(s,x,y);no_scratch(s)
    parts['synthesis']=s.t_count()-begin
    total_pending=s.hmr_targets.copy(),s.hmr_paid.copy()
    d=x[::-1]+y[::-1];p=order(d)
    charge('inlet',inlet,d,False)
    charge('common',solver,d,False)
    charge('outlet',outlet,p,False)
    midwire=p[:36]+p[36:][::-1]
    equal(s,midwire,want.T)
    scan_pending=(s.hmr_targets.copy(),s.hmr_paid.copy())
    for i,part in enumerate(total_pending):
        assert all(scan_pending[i][k]==v for k,v in part.items())
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if with_scan:phase,extra=scanner(s,midwire[:36],midwire[36:],raw,roots)
    else:phase,extra=ag.phase_probe(s,852),dict(scan_T=0,scan_masks=0,nonzero_points=0)
    parts['scan']=s.t_count()-a
    equal(s,midwire,want.T)
    assert (s.hmr_targets,s.hmr_paid)==scan_pending
    after=s.ops.copy();mid2=s.next_mid
    charge('undo_outlet',outlet,p,True)
    charge('undo_common',solver,d,True)
    charge('undo_inlet',inlet,d,True)
    assert (s.hmr_targets,s.hmr_paid)==total_pending
    begin=s.t_count()
    tape35.unfold(s,x,y)
    for i in range(34,-1,-1):
        tape35.inject(s,i,w);tape35.awake_back(s,i,w,debts);tape35.suppress(s,i,w)
    s.x(e[0]);s.release(e)
    tape35.reverse_only(s,regs)
    parts['undo_synthesis']=s.t_count()-begin
    assert not debts and s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n and sum(parts.values())==s.t_count()
    rec=dict(rows=n,peak_Q=s.peak,forward_T=a,return_T=s.t_count()-a-parts['scan'],total_T=s.t_count(),parts=parts,
             HMR_forward=mid,HMR_return=s.next_mid-mid2,pending_at_entry=len(scan_pending[0]),sign_lane_pairs=s.hmr_checked_lanes,
             forward_ops=dict(ops),scan_ops=dict(after-ops),return_ops=dict(s.ops-after),input_sha=sha(t),output_sha=sha(want),
             failed_values=0,failed_phases=0,unclean_scratch=0,**extra)
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra,flush=True)
    return rec
def main():
    check7();quick='--fast' in sys.argv
    x,y,v,stats,roots=cases(quick)
    print('COVERAGE',{k:o['counts'] for k,o in stats.items()},flush=True)
    scan_all='--probe' not in sys.argv
    ans=program(x,y,v,roots,scan_all)
    if quick:return
    assert scan_all and ans['total_T']==345376 and ans['peak_Q']==889
    finish10('full_path',dict(cohorts=stats,physical=ans,
       scope='Continuous circuit from paired tape to 4095-point phase and back. Four test masks from four moments. Does not include tape extraction or competition controllers.'),
       dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','longer internal gaps','official masks and global qualification']))
if __name__=='__main__':main()
