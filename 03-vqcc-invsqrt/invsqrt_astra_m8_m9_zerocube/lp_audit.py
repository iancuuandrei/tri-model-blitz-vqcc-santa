# SPDX-License-Identifier: Apache-2.0
"""All-input integer separation plus exact rational upper bounds in each tested LP."""
from sweep import *
from dual import witness
from oracle import config,words,observable
from fractions import Fraction
def audit(tag):
    sp=config(tag)
    m,cr=sp['s'][:2];L=sp['L']
    ch=Chart(*sp['s'])
    ch.code([0,0,0,0] if sp.get('postfold') else sp['code'])
    v,H=poly(m,cr,L,sp['g'],sp['off'])
    assert {str(i):a for i,a in v['terms'].items()}==sp['terms'] and v['bias']==sp['bias']
    ch.prepare(H,L,mode=sp['mode'])
    if sp.get('postfold'):
        k,q,p,u,y,r=words(np.arange(1,64,dtype=np.int64),tag)
        ch.u[:63]=u;ch.y[:63]=y;ch.r[:63]=r
        ch.mask[:63]=observable(y,k)
        ch.err[:63]=((ch.mask[:63].astype(np.uint64)<<28)-ch.target[:63]).view(i64)
    assert ch.u.max()<1<<(26-m) and ch.u.min()>=-(1<<(26-m))
    assert ch.y.min()>=1<<25 and ch.y.max()<1<<26
    result=dict(tag=tag,N=N,spec=sp['s'],fields=census(ch),LP=[],range={})
    for nm,x in [('P',ch.p),('U',ch.u),('y',ch.y),('U_minus_2P',ch.u-2*ch.p),('carry',(ch.u>>L)-(ch.p>>(L-1)))]:
        result['range'][nm]=[int(x.min()),int(x.max())]
    for a in sp['lp']:
        drop=33-a['nrot']
        err=ch.err.copy()
        err+=a['bias']
        q=np.arange(2048,dtype=i64)
        tbl=np.array(a['delta'],dtype=i64).reshape(3,11)@((q[:,None]>>np.arange(11))&1).T
        for j in range(3):err+=tbl[j,(ch.mask>>(11*j))&2047]
        slack=ch.tol-np.abs(err)
        margin=int(slack.min())
        assert margin==a['margin'] or sp.get('postfold'),(margin,a['margin'])
        if drop==0:assert margin>0 and margin==a['margin']
        ids=np.argpartition(slack,900)[:900]
        # Fit deviations from the retained integral solution. For 32 signals, also
        # give the LP a free constant so that a negative upper bound excludes flips.
        X=((ch.mask[ids,None]>>np.arange(drop,33))&1).astype(np.int8)
        if drop:X=np.column_stack([X,np.ones(len(X),np.int8)])
        else:X-=np.array(a['mask'],np.int8)
        proof=witness(X.T,err[ids],ch.tol[ids],None,np.arange(len(ids)))
        for row in proof['terms']:row[0]=int(ids[row[0]-1]+1)
        assert proof['upper_floor']>=margin
        if drop:assert proof['upper_floor']<0
        row=dict(rotations=a['nrot'],integral_margin=margin,worst_x=int(slack.argmin())+1,charge=charge(a['nrot'],margin),
                 upper_gap_units=proof['upper_floor']-margin,free_constant=bool(drop),dual=proof,
                 upper_rational=str(Fraction(proof['numerator'],proof['denominator'])))
        print(tag,a['nrot'],margin,proof['upper_floor'],row['charge'],flush=True)
        result['LP'].append(row)
        del err,slack
    Path('analysis/'+tag+'_audit.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    for tag in sys.argv[1:]:
        try:audit(tag)
        except Exception:
            import traceback; traceback.print_exc()
