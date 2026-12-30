"""Degree/rank bound for in-place signed updates without a separate T word.
Restrict to actual inputs with k=0 and q from 32 to 47. For each stage,
construct Boolean cubes on which all the *input* lines are affine. Then
compute the ranks of higher-degree output coefficients by GF(2) elimination.
"""
from integer import *
def cubes(j,details=False):
    m=max(j,1)
    for skip in range(min(m,2),min(m,3)+1):
        for high in range(1<<skip):
            free=m-skip
            if free>14:continue
            base=np.arange(1<<(free+4),dtype=np.int64)
            q=32+(base&15); c=(q*2+1)<<4
            lab=(high<<free)|(base>>4)
            low=(q<<5)**2
            top=((q+1)<<5)**2
            a=np.zeros_like(c)
            for i in range(j+1):
                neg=(1-(lab>>(m-1)))if not i else (lab>>(j-i))&1
                b=threshold(c,a)
                low=np.where(neg,low,np.maximum(low,b))
                top=np.where(neg,np.minimum(top,b),top)
                if i<j:a+=(1-2*neg)*(1<<(19-i))
            bp=threshold(c,a+(1-2*neg)*(1<<(19-j)))
            if np.any(low>=top):continue
            assert np.all(low>=(1<<20)) and np.all(top<=N+1)
            for side in ('forward','reverse'):
                choices=[neg]if side=='forward' else [neg*0,neg*0+1]
                for sign in choices:
                    h=b if side=='forward'else bp
                    # The target window is h or h-1 on the chosen side.
                    sizes=np.where(sign,h-low,top-h)
                    if np.any(np.where(sign,h>top,h<low)):continue
                    size=int(sizes.min())
                    if size<1:continue
                    p=min(size.bit_length()-1,18-free-4)
                    assert p>=0
                    start=h-(sign<<p)
                    assert np.all(start>=low)and np.all(start+(1<<p)<=top)
                    # x=start+z visits every assignment to p independent new
                    # bits. R_in = z - sign*2^p has only affine coordinates.
                    offs=start-(bp if side=='forward'else b)
                    rec=side,dict(skip=skip,high=high,free=free,p=p,orientation='decision'if side=='forward'else int(sign[0])),offs
                    if details:yield (*rec,c,a,neg,lab,b,bp)
                    else:yield rec

def add_terms(dst,z,width):
    dim=z.size.bit_length()-1
    assert 1<<dim==z.size
    z=z&((1<<width)-1)
    for i in range(dim):
        f=z.reshape(-1,2,1<<i);f[:,1]^=f[:,0]
    active=np.flatnonzero(z)
    w=np.bitwise_count(active)
    for d in range(2,dim+1):
        vs=np.unique(z[active[w==d]])
        basis=dst.setdefault(d,{})
        for v in vs:
            v=int(v)
            while v and v.bit_length()in basis:v^=basis[v.bit_length()]
            if v:basis[v.bit_length()]=v
def degree_bound(parts):
    basis={};out=[];best=0
    for d in sorted(parts,reverse=True):
        for v in parts[d].values():
            while v and v.bit_length()in basis:v^=basis[v.bit_length()]
            if v:basis[v.bit_length()]=v
        if basis:
            bound=d-2+len(basis)
            out.append((d,len(basis),bound))
            best=max(best,bound)
    return best,out
def run():
    info=json.loads((here/'price5.json').read_bytes())
    narrow=json.loads((here/'degree_price5.json').read_bytes())
    rows=[]
    for j in range(20):
        data={'forward':{},'reverse':{}}
        examples={'forward':[],'reverse':[]}
        for side,what,offs in cubes(j):
            w=info['rows'][j]['r_width']if side=='forward'else (info['rows'][j-1]['r_width'] if j else 17)
            z=(offs[None,:]+np.arange(1<<what['p'])[:,None]).ravel()
            add_terms(data[side],z,w)
            examples[side].append(what)
        row=dict(j=j)
        for side,key in [('forward','standalone_fwd'),('reverse','standalone_rev')]:
            b,proof=degree_bound(data[side])
            row[side]=dict(degree_bound=b,rank_bound=info['rows'][j][key],at_least=max(b,info['rows'][j][key]),degrees=proof,cubes=examples[side])
        rows.append(row)
    fw=sum(r['forward']['at_least']for r in rows);rev=sum(r['reverse']['at_least']for r in rows)
    costs={'direct_both':fw+rev,'threshold_forward_only':narrow['independent_forward']+rev,'threshold_reverse_only':narrow['independent_reverse']+fw,'separate_both':narrow['independent_forward']+narrow['independent_reverse']}
    out=dict(assumption='Original binary residue and prefix after each step. No nonlinear memory between steps. No separately materialized threshold required in direct steps.',
             forward_at_least=fw,reverse_at_least=rev,costs=costs,budget=info['budget_lt'],rows=rows)
    (here/'direct_bound.json').write_text(json.dumps(out,indent=2)+'\n')
    print(fw,rev,costs,info['budget_lt'])
if __name__=='__main__':run()

