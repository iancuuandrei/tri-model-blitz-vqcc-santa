"""Reproduce the product bounds, including an alternate direct odd-root adder."""
from online import *

def direct(q,D,k,g,record=True):
    R=((2*q+1)<<18)-2*D-1
    c=[(np.minimum(k,7),3)]
    v=((1<<28)-3*R)<<g
    states=[c+[(v,28+g)]]
    src=[];digits=np.zeros_like(R);bad=np.zeros_like(R,dtype=bool)
    for j in range(1,25):
        z=(v>=0).astype(np.int64)
        digits=2*digits+z
        # Use the leading bits of the original odd root one at a time.
        # Include the rounding bit as a carry input. No full adder word required.
        a=((R<<g)+(1<<(j-1)))>>j
        if j==3:
            beta=np.where(digits>>1==0,8,-3)
            v=v+((beta*(R<<g)+(1<<27))>>28)
        if record:src.append([((R<<g)>>(j-1),28+g-j)])
        v=v+(1-2*z)*a
        n=28+g-j
        bad|=(v<-(1<<(n-1)))|(v>=(1<<(n-1)))
        v=((v+(1<<(n-1)))&((1<<n)-1))-(1<<(n-1))
        if record:states.append(c+[(v,n),(digits,j)])
    y=(1<<25)+2*digits+(v>=0)
    return y,bad,states,src

def ledger():
    x=np.unique(np.r_[np.arange(1,133),np.random.default_rng(103).integers(1,N+1,8192)])
    k,q,D=front(x)
    fee=json.loads((HERE/'domain.json').read_text())['fee']
    T,tol=reference(x)
    tr={}
    y,bad=online(q,D,k,'biased',tr)
    rank=lambda cut:Basis(len(x)).update(cut)
    states=tr['input']+tr['state']
    all_state=rank(sum(states,[]))
    all_src=rank(sum(states+tr['sources'],[]))
    signed_src=[[(u*(1-2*(tr['state'][j+1][-1][0]&1)),n)] for j,((u,n),) in enumerate(tr['sources'])]
    signed_rank=rank(sum(states+signed_src,[]))
    # Restore a full four-bit k by *never* discarding its top bit. Remove
    # FOLD_K and replace END for the strongest conditional exclusion test.
    prefix=fixed('DIV2','FIVE','LIFT','RECOVER','BM','BM_HEAD','BM_TAIL','FOLD_K','END')
    assert prefix==504.25
    ranks=[rank(sum(states+tr['sources'][:j],[])) for j in range(25)]
    live=[rank(t) for t in tr['alive']]
    def price(a,overhead,rot=fee):return 36*(a+overhead+rot)
    table={}
    for a,b in [('state',all_state),('stream',all_src),('signed',signed_rank)]:
        # Even arbitrary 36-wire starting states on both sides.
        lower=2*(b-36)
        table[a]=dict(rank=b,loose_bidirectional_min=lower,
                score_free_endpoint_and_fold=price(lower,prefix),score_with_control_overhead=price(lower,REST1),
                projected_room_at_36=58000/36-REST1-fee-lower)
    # No assumption of equal algorithms or equal workspaces between legs.
    # Forward source bits plus states on reverse only.
    one=all_state+all_src-72
    table['one_direction']=dict(products_min=one,score_free_endpoint_and_fold=price(one,prefix),
        score_with_control_overhead=price(one,REST1))
    result=dict(sample=len(x),fee=fee,control_overhead=REST1,prefix=prefix,
        control_budget=58000/36-REST1-fee,optimistic_budget=58000/36-prefix-fee,thresholds=table,
        ranks_at_source_prefix=ranks,max_simultaneous=max(live),by_step=live,direct={})
    domain=json.loads((HERE/'direct_domain.json').read_text())
    for g in range(4):
        y,bad,states,src=direct(q,D,k,g)
        slack=tol-np.abs((fullphase(y,k,x)-T).view(np.int64))
        cuts=[rank(u+v+w) for u,v,w in zip(states,states[1:],src)]
        peak=max(rank(u) for u in states)
        aggregate=rank(sum(states,[]))
        fwd=sum(max(0,a-36) for a in cuts)
        reverse=max(0,aggregate-36)
        actual=domain[str(g)]['fee']
        result['direct'][g]=dict(sample_overflows=int(bad.sum()),failures=int((slack<=0).sum()),
            peak=peak,unions=cuts,aggregate_state=aggregate,row_bound=fwd,
            free_phase_no_endpoint=price(2*fwd,prefix,0),
            actual_fee=actual,
            same_trace_two_legs=price(2*fwd,prefix,actual) if actual else None,
            reverse_states_only=price(fwd+reverse,prefix,actual) if actual else None,
            control_endpoint_reverse_states_only=price(fwd+reverse,REST1,actual) if actual else None)
    (HERE/'bounds.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

def direct_domain():
    out={g:dict(overflows=0,failures=0,slack=2**63,worst=0,first_miss=None) for g in range(4)}
    for lo in range(1,N+1,65536):
        x=np.arange(lo,min(lo+65536,N+1))
        k,q,D=front(x)
        T,tol=reference(x)
        for g,stats in out.items():
            y,bad,_,_=direct(q,D,k,g,False)
            slack=tol-np.abs((fullphase(y,k,x)-T).view(np.int64))
            stats['overflows']+=int(bad.sum())
            stats['failures']+=int((slack<=0).sum())
            if stats['first_miss'] is None and np.any(slack<=0):stats['first_miss']=int(x[slack<=0][0])
            if stats['slack']>slack.min():stats.update(slack=int(slack.min()),worst=int(x[slack.argmin()]))
    for stats in out.values():
        m=stats['slack']
        stats.update(rows=N,fee=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+0.25 if m>0 else None)
    (HERE/'direct_domain.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)

if __name__=='__main__':
    direct_domain()
    ledger()
