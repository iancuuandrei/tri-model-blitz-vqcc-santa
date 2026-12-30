"""Representation-sensitive prices for the trial1 integer model.
No projected score in this program is a KMB score.
"""
from audit import *
root=here.parent
def read(p):return json.loads(Path(p).read_bytes())
def pack(x):return int.from_bytes(np.packbits(x&1,bitorder='little').tobytes(),'little')
def word(x,bits):return [pack(x>>i) for i in range(bits)]
def rank(cols):
    b={}
    for v in cols:
        while v and v.bit_length()in b:v^=b[v.bit_length()]
        if v:b[v.bit_length()]=v
    return len(b)
def zero_step(X,Y):
    # If exactly dim(Y mod X) product gates suffice, every new product
    # must belong to span(X,Y). Grant all quadratic combinations, repeat.
    X=list(dict.fromkeys(X))
    init=rank(X);total=rank(X+Y)
    old=init
    while True:
        basis={}
        for i,v in enumerate(X+[a&b for a,b in combinations(X,2)]):
            while v and v.bit_length()in basis:v^=basis[v.bit_length()][0]
            if v:basis[v.bit_length()]=v,0
        more=[]
        for y in Y:
            v=y;sign=y
            while v and v.bit_length()in basis:
                a,k=basis[v.bit_length()];v^=a;sign^=k
            if v:basis[v.bit_length()]=v,sign
            else:more.append(sign)
        X=list(dict.fromkeys(X+more))
        new=rank(X)
        if new==old or new==total:break
        old=new
    return total-init,int(new!=total)
from itertools import combinations
def run():
    a=read(here/'trial1_audit.json'); cfg=read(here/'trial1.json')
    m=read(here/'trial1_main_3133452.json')
    assert m['mismatched_words']==m['sign_errors']==m['unclean_data']==0
    assert a['failed']==0
    # Arithmetic and external phase costs taken from frozen models. Expose all
    # assumptions: this decoder has *not* been fitted to the changed P and Y.
    ctrl=read(root/'chair/fusion_replay/output/stages.json')
    stages={r['stage']:r['expected']for r in ctrl['stages']}
    assert stages['FOLD_K']==9
    costs=dict(front=stages['NORM']+stages['ROOT']+stages['CENTRE'],scale=9,
       div2=257.5,main=m['after']['raw_forward']+m['after']['raw_reverse'],endpoint=stages['END'],phase=a['charge'])
    screen=sum(costs.values())
    lim=58000/36-screen
    trace=[]
    x=np.unique(np.r_[np.arange(1,257),np.arange(1<<20,(1<<20)+256),np.random.default_rng(11611).integers(1,N+1,32768)])
    n,k,q,D,r,C,P,U,Y,L=calc(x,cfg,trace)
    one=(1<<len(x))-1
    fixed=[one]+word(q,7)+word(k,4)+[pack(k==9)]
    start=fixed+word(n-(q*8+4)**2,15)
    finish=fixed+word(D,19)
    path=start+finish
    prefix=[]
    old=start
    rows=[]
    for i,(r,T)in enumerate(trace):
        width=a['observed_widths'][i]
        prefix.append(pack((prev if i else n-(q*8+4)**2)<0))
        state=fixed+prefix+word(r,width)
        path+=state
        forward=zero_step(old,state)
        inverse=zero_step(state,old)
        rows.append(dict(j=i,from_rank=rank(old),to_rank=rank(state),gain=forward[0]+inverse[0],stall=forward[1]+inverse[1],width=width))
        old=state;prev=r
    rows.append(dict(j='drop',gain=rank(old+finish)*2-rank(old)-rank(finish),stall=0))
    def price(bound):
        return dict(products_at_least=bound,headroom=lim-bound,conditional_score_floor=(screen+bound)*36)
    def bilateral(ch):
        return 2*rank(path+ch)-rank(start)-rank(finish)
    extras={}
    for startbit in [0,1,2,3,4,5,6,7,8,9,10,11,12,13]:
        terms=[]
        for i,(_,T) in enumerate(trace):
            # Include only the indicated upper bits. As they get smaller the
            # addends expose no variable bits at and above the threshold.
            terms+=word(T>>startbit,max(0,21-i-startbit))
        extras[str(startbit)]=price(bilateral(terms))
    y=price(sum(z['gain']+z['stall']for z in rows))
    out=dict(assumption='Q36. The trial uses the isolated MAIN measurement with the front, scale and endpoint prices frozen and the 19-bit second divider charged at 257.5. Carry and width integration may change these.',prices=costs,before_first=screen,trial_budget_strictly_less=lim,rank_rows=len(x),
      full_width_residue_bound=price(bilateral([])),independent_steps=y,full_addend_above_bit=extras,rows=rows)
    (here/'budget.json').write_text(json.dumps(out,indent=2)+'\n')
    print(costs,lim,out['full_width_residue_bound'],y,[(k,v['products_at_least'])for k,v in extras.items()])
if __name__=='__main__':run()

