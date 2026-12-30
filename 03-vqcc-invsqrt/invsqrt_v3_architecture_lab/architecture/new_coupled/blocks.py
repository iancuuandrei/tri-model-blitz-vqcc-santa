"""Cost of exposing only inter-block carries of the threshold translations."""
from online import *

def blocks():
    x=np.unique(np.r_[np.arange(1,133),np.random.default_rng(103).integers(1,N+1,8192)])
    k,q,D=front(x)
    tr={}
    online(q,D,k,'biased',tr)
    fee=json.loads((HERE/'domain.json').read_text())['fee']
    all_state=sum(tr['input']+tr['state'],[])
    out={}
    for kind in ('signed','magnitude'):
        carries=[]
        for j,((a,n),) in enumerate(tr['sources']):
            old=tr['state'][j][1][0]
            new=tr['state'][j+1][1][0]
            if kind=='signed':
                a=a*(1-2*(tr['state'][j+1][-1][0]&1))
            c=old^new^a
            assert not (c&1).any()
            carries.append((c,n))
        take={}
        for width in range(1,9):
            bits=[(c>>i,1) for c,n in carries for i in range(width,n,width)]
            r=Basis(len(x)).update(all_state+bits)
            take[width]=dict(boundaries=len(bits),rank=r,products_min=2*(r-36),
                projected_floor=36*(REST1+fee+2*(r-36)),
                no_endpoint_floor=36*(504.25+fee+2*(r-36)))
        out[kind]=take
    print(json.dumps(out,indent=2))
    (HERE/'blocks.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':blocks()
