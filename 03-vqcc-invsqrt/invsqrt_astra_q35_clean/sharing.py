# SPDX-License-Identifier: Apache-2.0
"""Search for products shared across endpoint retire/rebuild boundaries."""
from two_product import *
def one(X,y):
    mask,cols,target,forms=masks(X,y)
    base=[mask]+cols
    reduce=reducer(base)
    target0=reduce(target)
    if not target0:return ['affine',affine_space(base,target)[0]]
    for i,x in enumerate(forms[1:],1):
        for j in range(1,i):
            v=x&forms[j]
            if reduce(v)==target0:
                return ['single',i,j,affine_space(base,v^target)[0]]
def extract():
    ops,hdr,xq=B.parse_kmx(ROOT/'analysis/narrow.kmx')
    s=B.BitSim(ops,num_qubits=39,x_qubits=xq)
    s.run(stop=9843)
    ws=[17,29,31,32,38,37,36]
    key=np.zeros(s.n,np.uint32)
    for w in ws:key=key*2+B.unpack_bits(s.q[w],s.n)
    checks=[]
    for i,w in [(9851,19),(9864,20),(9883,21),(9939,18),(9974,20),(9983,21),(10020,19),(10025,21),(10046,20),(10050,21)]:
        s.run(stop=i)
        v=B.unpack_bits(s.q[w],s.n).astype(np.uint8)
        checks.append(v)
        key=key*2+v
    ks=np.flatnonzero(np.bincount(key))
    rows=np.array([(ks>>(len(ws)+len(checks)-k-1))&1 for k in range(len(ws)+len(checks))],np.uint8)
    print('signatures',len(ks),flush=True)
    names=ws+['a','b','c',18,'d','e',19,'f',20,21]
    np.save(ROOT/'analysis/joint.npy',rows)
    return dict(zip(names,rows))
def main():
    m=extract()
    for target in [18,19,20,21]:
        for extras in [[],['a','b','c'],['d','e'],['f']]:
            if extras==['d','e'] and target==18 or extras==['f'] and target<20:continue
            src=[17,29,31,32,38,37,36]+list(range(18,target))+extras
            X=[m[i] for i in src]
            r=one(X,m[target])
            print('target',target,src,r,flush=True)
    # Search all single shared products of the six q19 input variables that
    # permit a second AND to complete q20 and a third to complete q21.
    src=[18,31,32,38,37,36]
    X=[m[i] for i in src]
    all1,cols,_,forms=masks(X,m[19])
    basis=[all1]+cols
    q19=masks(X,m[19])[2]
    q20=masks(X,m[20])[2]
    q21=masks(X,m[21])[2]
    red=reducer(basis)
    prods={}
    for i,x in enumerate(forms):
        for j in range(1,i):
            v=red(x&forms[j])
            if v: prods.setdefault(v,(i,j))
    # For q20=(A+g)*B + lin + lambda*g, test g in a quotient by
    # span(input,input*B).  The affine g term is included by complementing B.
    def useful(tg,basis,forms,prods):
        res={}
        for i,v in enumerate(forms):
            cc=basis+[x&v for x in basis[1:]]
            mod=reducer(cc);tt=mod(tg)
            for p,pair in prods.items():
                if p in res:continue
                if mod(p&v)==tt or mod(p&(v^all1))==tt:
                    z=affine_space(cc+[p],tg^(v&p))[0]
                    if z!=None:res[p]=(pair,i,z)
        return res
    good=useful(q20,basis+[q19],forms+[z^q19 for z in forms],prods)
    print('q20 useful',len(good),list(good.values())[:24],flush=True)
    # The first AND of q20 may itself depend on q19. Can its result be left as
    # q21 after q20 has been formed without paying the last AND?
    basis2=basis+[q19];forms2=forms+[z^q19 for z in forms]
    red2=reducer(basis2)
    terminal={}
    for i,x in enumerate(forms2):
        for j in range(1,i):
            v=red2(x&forms2[j])
            if v in (red2(q21),red2(q21^q20)):terminal.setdefault(v,(i,j))
    print('terminal',terminal,'reuse',useful(q20,basis2,forms2,terminal),flush=True)
    (ROOT/'analysis/sharing.json').write_text(json.dumps({str(k):v for k,v in good.items()},indent=2))
if __name__=='__main__':main()
