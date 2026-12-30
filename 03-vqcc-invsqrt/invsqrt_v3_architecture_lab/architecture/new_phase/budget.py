"""Verify numerical cut on a sample of the live gate tape and price both relaxations."""
from rank_screen import *
from dual import intervals
from oracle import config
import csv

def high_rank():
    from build import make,K
    c,_=make(config('root'))
    cut=next(i for i,s,_ in c.tags if s=='BM_TAIL')
    rem=[r[1] for r in c.rows if r[0]=='BM'][-1]
    ids=np.unique(np.r_[np.arange(4096),np.linspace(4096,N-1,20000,dtype=np.int64)])
    m=np.load(ROOT/'cut.npy',mmap_mode='r')[ids]
    q=m['q'].astype(np.int64); k=m['k'].astype(np.int64)
    v=m['v'].astype(np.int64); y=m['y'].astype(np.int64)>>7
    s=K.Sim(len(ids),36)
    s.set_word(range(22),ids+1)
    s.run(c.ops,stop=cut)
    wrong=int(np.count_nonzero(s.get_word(rem,signed=True)!=v))
    assert wrong==0,wrong
    physical=s.get_word(range(36))
    # Give every Boolean function of (q,k) away, and both actual
    # and nominal interfaces. Eliminate free biases by differencing
    # each input against the first representative of its (q,k) class.
    seen={};D=[];pairs=[];nominal=[]
    for i,x in enumerate(ids+1):
        a=int(physical[i]) | (int(y[i])<<36) | ((int(v[i])&1023)<<55)
        b=(int(y[i])<<int(k[i])) & ((1<<26)-1)
        z=(a<<26)|b
        anchor=seen.setdefault((int(q[i]),int(k[i])),(z,int(x)))
        drow=z^anchor[0]
        D.append(drow);pairs.append([int(x),anchor[1]])
        nominal.append(((drow>>62)<<26)|(drow&((1<<26)-1)))
    base=rank(d>>26 for d in D)
    piv=rank(D,idx=True)
    rr=len(piv)-base
    assert rr>=24
    assert rank(d>>26 for d in nominal)==base
    assert rank(nominal)==len(piv)
    return dict(sample_rows=len(ids),cut_op=cut,remainder_wires=rem,remainder_mismatches=wrong,
                rank_before=base,rank_after=len(piv),rank_gain=rr,pairs=[pairs[i] for i in piv])

def audit(mode,r):
    lo,hi,meta=intervals(mode)
    rows=list(csv.DictReader((ROOT/(mode+'.csv')).open()))
    assert [int(t['support']) for t in rows]==list(range(32))
    # Independent reconstruction of every recorded extremal witness.
    with (ROOT/(mode+'.bin')).open('rb') as f:
        holes=np.fromfile(f,'<i8',44).reshape(22,2)
        wt=np.fromfile(f,'<i8',9*128).reshape(9,128)
        bits=np.fromfile(f,'<i8',9*128*128).reshape(9,128,128)
    table=[]
    for row in rows:
        s=int(row['support'])
        p=[int(row['p'+str(j)]) for j in range(9)]
        assert sum(p)<=s
        a=np.sum(bits[np.arange(9),p],axis=0)^int(row['polarity'])
        assert not any(a[i] in (j,j^511) for i,j in holes)
        idx=np.arange(128)
        val=int(np.sum(lo[idx,a]-hi[idx,511^a]))
        assert val==int(row['min_witness_sum'])
        # Maximize over all 512 polarities again on the selected mask tuple.
        all_a=a[:,None]^np.arange(512)
        vals=lo[idx[:,None],all_a]-hi[idx[:,None],511^all_a]
        valid=np.all(np.abs(vals)<1<<41,axis=0)
        assert val==int(vals[:,valid].sum(axis=0).max())
        margin=min(meta['max_margin'],-val//256)
        if margin>0:table.append((s,margin))
    # For larger supports take the margin ceiling from an occupied cell.
    table.append((32,meta['max_margin']))
    budget=[]
    for s,margin in table:
        n=26+s
        phi=charge(n,margin)-.25 # direct T and all HMR repairs free
        floor=(1422-131.5-75.75-9)+r
        budget.append(dict(support=s,fine_angles=n,max_margin=margin,phase_lower=phi,
                           optimistic_A=floor,optimistic_score=36*(floor+phi),
                           retain_class_digits_fold=36*(floor+9+30+phi+.25)))
    return dict(**meta,smallest_not_excluded=table[0][0],budget=budget,
                score_floor=min(t['optimistic_score'] for t in budget))
if __name__=='__main__':
    data=high_rank()
    result=dict(high=data)
    for k in ('dyadic','fitted'):
        value=audit(k,data['rank_gain'])
        print(k,value)
        assert value['score_floor']>58000
        result[k]=value
    (ROOT/'budget.json').write_text(json.dumps(result,indent=2)+'\n')
