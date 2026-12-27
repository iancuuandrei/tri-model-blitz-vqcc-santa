"""Independent address-oracle rank test on every passing threshold variant."""
from bound import *
from ast import literal_eval
def cost(p,n,J,L,r):
    total=0
    two=0
    rows=[]
    for j,(a,s,ds) in enumerate(tables(p,n,J,L,r)):
        row=mobius(ds&((1<<(p-j))-1),a)
        pivots={}
        ranks=[]
        bins=[[] for i in range(a+1)]
        for idx,w in enumerate(row):bins[idx.bit_count()].append(int(w))
        for k in reversed(range(2,a+1)):
            for v in bins[k]:
                while v:
                    q=v.bit_length()
                    if q not in pivots:
                        pivots[q]=v
                        break
                    v^=pivots[q]
            ranks.append(len(pivots))
        z=sum(ranks)
        rows.append(z)
        total+=z
        two+=(z+1)//2
    return dict(column_rank_sum=total,paired_ceil=two,minimum_state=p+5,
            forward_score_floor=(p+5)*total,two_bit_mirror_score_floor=(p+5)*2*two,
            row_sums=rows)
def main():
    variants=json.loads(pathlib.Path('scan.json').read_text())['variants']
    results={}
    for k,d in variants.items():
        if d['fails']==0:
            t=literal_eval(k)
            results[k]=cost(*t)
    best=min(results,key=lambda k:results[k]['forward_score_floor'])
    print(len(results),best,results[best])
    assert results[str(WIN)]['column_rank_sum']==1840
    save('rank_family',dict(best_floor_case=best,passing=results),['common.py','digits.py','bound.py','rank_family.py','scan.json'])
if __name__=='__main__':main()
