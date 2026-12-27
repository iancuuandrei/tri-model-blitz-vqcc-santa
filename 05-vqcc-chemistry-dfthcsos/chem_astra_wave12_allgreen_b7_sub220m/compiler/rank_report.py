# SPDX-License-Identifier: Apache-2.0
"""A decomposition-specific bound on the actual bank and position partition.

All high functions used by a two-plane product must be in the span of
the initially available and subsequently created high directions. One
such product contributes at most two independent mixed bank directions.
"""
from final12 import read
from nine import mapping,labels
from rank import cols,deltas
from linear import span,bits,Path,np,json,sys
def analyze(dst):
    z=read(Path(dst)/'submission.npz')
    q=z['angle_words'];A=len(q)
    v,G=labels(A,5)
    assert np.array_equal((q>>6)^((q>>5)&1),v[:,np.arange(75)%5])
    pos=mapping(A);H=int(pos.max()//9)+1
    free=[(1<<H)-1]+[sum(((i>>j)&1)<<i for i in range(H))for j in range(8)]+G[1:]
    init=len(span(free));assert init==13
    rows=[]
    for k,d in enumerate(deltas(q,5)):
        d=d^((d&32)<<1)
        raw=len(span(cols(d,7)))
        if k==0:
            rows.append(dict(k=k,delta_rank=raw,nullity=35-raw))
            continue
        x=np.zeros((H,9,5),np.int64);x.reshape(-1,5)[pos]=d
        present=np.zeros((H,9),bool);present.ravel()[pos]=True
        missing=~present[:,8]
        assert np.all(present[:,:8]) and present[0,8]
        x[missing,8]=x[missing,0]^x[0,0]^x[0,8]
        mix=x^x[:,:1]^x[:1,:]^x[0,0]
        r=len(span(cols(mix.reshape(-1,5),7)))
        derivatives=[t for j in range(1,9) for t in cols(mix[:,j],7)]
        hdim=len(span(derivatives));extra=len(span(free+derivatives))-init
        rows.append(dict(k=k,delta_rank=raw,nullity=35-raw,mixed_output_rank=r,
                        rank_over_banks=hdim,minimum_pairs=(hdim+1)//2,minimum_new_high=extra,
                        bound=(hdim+1)//2+extra))
    rec=dict(contract='fixed nine-symbol grid, selected padding, two mixed directions per output CCX, separate high setup',
             free_high=init,rows=rows,follower_bound=sum(r['bound']for r in rows[1:]),
             mixed_follower_rank=sum(r['mixed_output_rank']for r in rows[1:]),
             sum_delta_ranks=sum(r['delta_rank']for r in rows))
    Path(dst+'.rank.json').write_text(json.dumps(rec,indent=2))
    print(dst,rec['follower_bound'],rec['mixed_follower_rank'],rec['sum_delta_ranks'])
if __name__=='__main__':
    for name in sys.argv[1:]:analyze(name)
