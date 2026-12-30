# SPDX-License-Identifier: Apache-2.0
"""GF(2) rank witnesses for fixed materialized registers in emitted pole dividers.
They are an exact lower bound for these simultaneous affine-readable operands,
even with arbitrary linear recoding. They are not width bounds for the function."""
from time_span import *
from taper import tables,address,div_core
sys.path.insert(0,str(BASE/'r69'))
from vendor import imodel as M
def bits(a,w):return [pack(((a>>j)&1).astype(np.uint8)) for j in range(w)]
def rank(W):
    L=Lin(len(x))
    for v in [one]+W:L.add(v)
    return len(L.b)-1
def widths(fixed,light,full,initial,iterates):
    rows=[];prev=fixed+initial
    def add(j,q,r):
        nonlocal prev
        active=fixed+q+r
        both=rank(prev+active);a=rank(prev);b=rank(active)
        rows.append(dict(step=j,D_and_residue=rank(fixed+r),add_digits=b,
            add_seed_scale=rank(light+active),all_held=rank(full+active),
            adjacent_forward=both-a,adjacent_inverse=both-b))
        prev=active
    add(0,[],initial)
    for j,(q,r) in enumerate(iterates,1):add(j,q,r)
    union=fixed+initial+sum((r for q,r in iterates),[])
    trace={label:rank(union+add) for label,add in (
           ('D_and_residue',[]),('add_digits',[]),('add_seed_scale',light),('all_held',full))}
    # Every past sign remains present in some residual. Each separately
    # required traversal contributes rank(trace) - Q data products.
    peaks={k:max(z[k] for z in rows) for k in ('D_and_residue','add_digits','add_seed_scale','all_held')}
    base=price(int(refs()[-1,1]),24)
    bound={}
    for key,t in trace.items():
        w=peaks[key]
        add={'D_and_residue':[],'add_digits':[],'add_seed_scale':light,'all_held':full}[key]
        # At time zero only the 22 input wires contribute. Count all
        # products up to the forward trace, plus the later inverse trace.
        t1=rank(union+add+bits(x,22))
        strengthened=w*(t1-22+max(0,t-w)+base)
        assert t1>=t and t>=w and t1-22+base>t
        # Q*(2*max(0,t-Q)+base) is concave up to Q=t then increases.
        options=[(q,q*(2*max(0,t-q)+base)) for q in set([w,t])]
        bound[key]=dict(width=w,trace_rank=t,score_floor=min(v for _,v in options),
            minimum_over_Q_at=min(options,key=lambda o:o[1])[0],traversals=2,rank_including_x=t1,
            from_raw_lower=round(strengthened,8),from_raw_min_at=w)
    return dict(trace_rank=trace,rank_cost=bound,peak={k:max(z[k] for z in rows) for k in ('D_and_residue','add_digits','add_seed_scale','all_held')},
          division_only_sum=dict(forward=sum(z['adjacent_forward'] for z in rows),inverse=sum(z['adjacent_inverse'] for z in rows)),rows=rows)
def rootpole():
    k,n,q,r=M.norm_root(x)
    D=(n>>3)-(r>>5)-((r>>4)&1);v=-64*r-1
    original=bits(v,22);aux=bits(q,7)+bits(k,4)
    it=[];Q=[]
    for j in range(1,20):
        w=22-j;s=v<0;Q+=[pack(s)]
        sh=j-2;amt=D<<(-sh) if sh<=0 else (D+(1<<(sh-1)))>>sh
        v=v+np.where(s,amt,-amt)
        assert np.all(M._wrap(v,w)==v)
        it.append((Q[:],bits(v,w)))
    d=widths(bits(D,19),aux,aux,original,it)
    d.update(pole='centred root, D19',light='q(7), k(4)',full='same')
    return d
def onepole(p,F,g,u,mode):
    tab=tables(p,F,g,u,mode);j,r,k=address(x,p)
    A,B,D=tab[j].T
    D=D+r;v=B.copy();Y=np.zeros_like(v)
    fixed=bits(D,23)
    aux=bits(j,p)+bits(k,4)+bits(r>>(22-p-u),u)
    full=aux+bits(A,F-1)
    original=bits(B,F+23-g)
    it=[];Q=[]
    for i in reversed(range(F)):
        a=max(0,g-i);amt=(D+(1<<(a-1)))>>a if a else D<<(i-g)
        v=v+np.where(v<0,amt,-amt);w=24+i-g
        assert np.all(M._wrap(v,w)==v)
        Y=2*Y+(v>=0)
        it.append((Q[:],bits(v,w)))
        Q.append(pack(v<0))
    assert np.array_equal(Y,div_core(B,D,F,g,True))
    d=widths(fixed,aux,full,original,it)
    d.update(pole='one-division '+mode,params=[p,F,g,u],light='index, k and high u bits of local residual',full='light plus A')
    return d
if __name__=='__main__':
    stride=1618033
    assert math.gcd(stride,N)==1
    x=np.unique(np.r_[np.arange(1,1024),(np.arange(16384,dtype=I)*stride+97)%N+1])
    one=(1<<len(x))-1
    tags=dict(rootpole=rootpole())
    for z in [(6,26,16,4,'minimax'),(7,25,18,1,'minimax'),(7,25,18,2,'pade'),(8,25,18,0,'pade')]:
        tags[z[4]+str(1<<z[0])]=onepole(*z)
    for n,z in tags.items():print(n,z['peak'],z['division_only_sum'])
    sweep={}
    for key,row in json.loads((BASE/'receipts/taper_grid.json').read_text())['grid'].items():
        if row['failures']:continue
        mode,S,F,g,u=key.split('-')
        profile=onepole(int(S).bit_length()-1,int(F[1:]),int(g[1:]),int(u[1:]),mode)
        sweep[key]=profile['rank_cost']
    for cols in next(iter(sweep.values())):
        print(cols,'weakest bound',min((v[cols]['from_raw_lower'],k) for k,v in sweep.items()))
    write('material_rank',dict(witness_size=len(x),stride=stride,witness_sha256=digest(x.tobytes()),witness=x.tolist(),profiles=tags,passing_profiles=sweep))
