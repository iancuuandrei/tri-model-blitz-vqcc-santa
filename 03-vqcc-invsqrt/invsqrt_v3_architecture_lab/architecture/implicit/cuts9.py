"""Conditional cost floors for implementations exposing selected intermediate bits."""
from compact_inverse import *
from rank import rank
import hashlib

def data():
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,n,q,d,g=inputx(x)
    D,z,a,K,R,T,r,pre,post=first9(g,d,True)
    m=z>>1
    s,mid,decoder=decode3(D,d,True)
    u,rho,chi,packed,W,v,a2,z2,k2=decoder
    assert np.array_equal(a2,a) and np.array_equal(z2,z)
    common=[(k,4),(q&127,7),(np.ones_like(k),1)]
    before=common+[(m,9),(a,10)]
    after=common+[(m,9),(R,14)]
    out=common+[(D,19)]
    aux=[(s,1),(mid,2)]
    def shift_cost(names,terms):
        union=rank(before+after+terms)
        fw=union-rank(before)
        bw=union-rank(after)
        return dict(required=names,rank=union,forward=fw,reverse=bw,both=fw+bw)
    def recovery_cost(names,terms):
        union=rank(out+aux+terms)
        return dict(required=names,rank=union,products=union-rank(out))
    S=(3*z*z+64)>>7
    t=(K>>1)-S
    sq=[(S,11)]
    adjusted=[(t,6)]
    whole=[(K>>1,11)]
    upper=[(chi,14)]
    center=[(W,8)]
    shifts=[shift_cost(*case) for case in [('direct',[]),('S',sq),('signed_t',adjusted),
                 ('K/2',whole),('S, signed_t',sq+adjusted),('S, signed_t, K/2',sq+adjusted+whole)]]
    reads=[recovery_cost(*case) for case in [('direct',[]),('W',center),('chi',upper),
                 ('chi,W',upper+center),('chi,W,v,a,z,K_low',upper+center+[(v,10),(a,10),(z,10),(k2,2)]),
                 ('literal',[(rho,2),(packed,21)]+upper+center+[(v,10),(a,10),(z,10),(k2,2)])]]
    # Even if the decoder has no intermediate words, the output requires
    # three directions absent from (k,q,D).
    assert [row['both'] for row in shifts]==[20,42,32,38,52,70]
    assert [row['products'] for row in reads[:4]]==[3,11,16,24]
    c=json.loads((ROOT/'domain9.json').read_text())
    fee=c['phase_charge']
    stage=json.loads((ROOT/'trim9.json').read_text())['products']
    other=json.loads((ROOT/'hybrid_trim.json').read_text())['outside']
    lines=[]
    for j,l in [(5,0),(4,2),(4,3),(4,1),(0,5),(0,0)]:
        cost=shifts[j]['both']+reads[l]['products']
        lines.append(dict(shift=shifts[j]['required'],decoder=reads[l]['required'],
                          lower=cost,score_floor=36*(stage+other+fee+cost)))
    return dict(sample=len(x),unique_x=int(len(np.unique(x))),seed=42,first=512,
        inputs_sha256=hashlib.sha256(x.astype('<i8').tobytes()).hexdigest(),
        rank_start=rank(before),rank_end=rank(after),rank_output=rank(out),
        shift=shifts,decoder=reads,combinations=lines,unpriced_budget=58000/36-stage-other-fee,
        assumptions='Fixed measured stages. Clean boundary around SHIFT, same required shift signals in both directions. Separate decoder from D,q,k with clean initial scratch. Boolean gates and fixed measurement transcript.')
if __name__=='__main__':
    d=data()
    print(d['combinations'],d['unpriced_budget'])
    (ROOT/'cuts9.json').write_text(json.dumps(d,indent=2)+'\n')
