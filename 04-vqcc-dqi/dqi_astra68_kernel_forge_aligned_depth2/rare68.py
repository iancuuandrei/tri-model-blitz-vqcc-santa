"""Verify the remaining four 24-to-16 exclusions by contraction ranks.
The two-control restriction and second quotient argument is in PROOFS.md.
"""
import safety
from block68 import *
from lift7 import basis,red
def scan():
    data=json.load(open('blocks.json'));rows=[]
    for item in data['rare']:
        a,j=item['key']
        T=real(Path('aligned_terms',f'{a}-{j}-B.txt' if j!=-1 else f'{a}-3-A.txt'))
        p,q,l=item['indices']
        G=[data['groups'][p],[62+t for t in data['groups'][q]],*list(combinations(data['cross'],2))[l]]
        maps=[[T[x] for x in group] for group in G]
        T=sum(maps,[]);B=combinations_orthogonal(T)
        assert len(B)==13 and len(T)==24
        assert rank([t[0]for t in T])==12
        W=space(B)
        # Each of the four blocks has three independent left controls
        # and the four control spaces are in direct sum. The rows of the
        # combined matrix span the union of the four sets of component rows.
        assert all(rank(t[0] for t in g)==3 for g in maps)
        rt=[[tuple(x for x in polar(g,x)if x)for x in range(64)]for g in maps]
        score={w:rank(sum((rt[i][(w>>(6*i))&63]for i in range(4)),()))for w in W}
        hist=Counter(score.values())
        assert len(score)==8192 and hist[0]==1 and min(v for v in hist if v)==3
        low=[w for w in W if score[w]==3]
        assert len(low)==6 and not any(w>>12 for w in low)
        lowdim=rank(w for w in W if score[w]<=4)
        assert lowdim==7
        # Set the controls of both diagonal bundles to zero and reconstruct
        # the remaining matrix subspace without using the direct-sum property.
        x0,y0=(basis(t[d] for t in T[:12]) for d in (0,1))
        reduced=[(red(x0,u),red(y0,v),w) for u,v,w in T]
        matrices=[sum(z<<(24*i) for i,z in enumerate(polar(reduced,b)))for b in B]
        BX=basis(matrices)
        H=Counter(rank((m>>(24*i))&0xffffff for i in range(24)) for m in space(list(BX.values())))
        assert len(BX)>0 and min(x for x in H if x)==3
        doc=dict(**item,rank_hist=hist,low_span=lowdim,second_dimension=len(BX),second_rank_hist=H)
        print(a,j,lowdim,len(BX),H,flush=True)
        rows.append(doc)
    assert sum(r['count']for r in rows)==16
    Path('rare.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':scan()
