"""Price the first threshold stage, making representation assumptions explicit."""
from integer import *
from budget import zero_step
def big():
    m=5
    cfg=json.loads((here/'int5.json').read_bytes())
    independent=json.loads((here/'check5.json').read_bytes())
    d2=json.loads((here/'divider5_q35_3133452.json').read_bytes())
    assert independent['count']==d2['rows']==N and not independent['failures']
    k5=json.loads((here.parent/'new_m6/screen_arch.json').read_bytes())
    ref=next(x for x in k5['rows']if x['m']==m and x['Q']==35 and x['F1']==4)
    st=ref['stages']
    norm=json.loads((here.parent/'new_m6/norm_q34_35_proof.json').read_bytes())['results'][0]
    assert norm['width']==35
    totals={'NORM_sample':norm['total_T'],'ROOT_CENTRE_est':st['ROOT_CENTRE'],'scale_est':10.,
            'DIV2_block':d2['forward']+d2['reverse'],'MAIN_est':st['MAIN'],'END_est':st['END'],
            'phase_from_margin':cfg['full']['rotation_charge']+.25}
    other=sum(totals.values())
    cost=lambda p:dict(products=p,conditional_score=35*(other+p),headroom=58000/35-other-p)
    x=np.unique(np.r_[np.arange(1,257),np.arange(1<<20,(1<<20)+256),np.random.default_rng(11611).integers(1,N+1,32768)])
    n,q,k=inputs(x,m);c=(2*q+1)<<(9-m);a=np.zeros_like(n);r=n-c*c
    d=encode(n,q,m)
    fixed=[(1<<len(x))-1]+word(q,5)+word(k,4)+[pack(k==9)]
    start=fixed+word(r,17)
    finish=fixed+word(d,21)
    path=start+finish
    prefix=[];operands=[];rows=[];old=start
    for j in range(20):
        w=1<<(19-j)
        minus=(r<0).astype(np.int64)
        nex=a+(1-2*minus)*w
        oldr=r;r=n-threshold(c,nex)
        T=np.abs(oldr-r)
        a=nex
        lo,hi=independent['residual_ranges'][j]
        width=int(max(hi,-lo-1)).bit_length()+1
        tw=int(T.max()).bit_length()
        prefix.append(pack(minus))
        new=fixed+prefix+word(r,width)
        op=word(T,tw)
        path+=new
        operands+=op
        fwd=zero_step(old,new);rev=zero_step(new,old)
        rows.append(dict(j=j,r_width=width,operand_bits=tw,peak_without_operands=m+4+j+1+width,
                standalone_fwd=fwd[0]+fwd[1],standalone_rev=rev[0]+rev[1],
                with_T_both=2*rank(old+new+op)-rank(old)-rank(new),
                with_T_I_only=rank(old+new+op)+rank(old+new)-rank(old)-rank(new),
                all_live_with_T=rank(new+op)-1))
        old=new
    assert rank(old+finish)==rank(finish)==rank(old)
    assert np.array_equal(-a-(r>=0),d)
    model={
      'all_residues':cost(2*rank(path)-rank(start)-rank(finish)),
      'all_residues_and_T':cost(2*rank(path+operands)-rank(start)-rank(finish)),
      'fresh_steps_T_both':cost(sum(v['with_T_both']for v in rows)),
      'fresh_steps_T_only_forward':cost(sum(v['with_T_I_only']for v in rows)),
      'fresh_steps_no_T':cost(sum(v['standalone_fwd']+v['standalone_rev']for v in rows))}
    out=dict(disclaimer='Necessary conditions under named cut assumptions and fixed prices, NOT emitted scores. The estimates cover the missing stages at the m5 reference prices. The q35 NORM result is sampled. No full Q35 program was built.',
        Q=35,prices=totals,remaining_before_threshold=other,budget_lt=58000/35-other,rows_for_rank=len(x),
        models=model,rows=rows,max_label_width=max(v['peak_without_operands'] for v in rows))
    print(totals,out['budget_lt'],out['max_label_width'],model,flush=True)
    (here/'price5.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':big()

