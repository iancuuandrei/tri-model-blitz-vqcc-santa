# SPDX-License-Identifier: Apache-2.0
"""Sensitivity of the original exceptional minors to reordering the same labels."""
from pathlib import Path
import sys,json,random
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home/'src'))
import diagnose63 as d
from diagnose63 import M,v
read=lambda p: json.loads((home/p).read_text())
def kind(r,s):
    _,Y,_,_=v.data8([None]+r["shifted"])
    try:P,fl,_=v.extractor_old(Y)
    except M.DomainFailure as ex:return str(ex)
    if fl.get(s):return 'first_swapped'
    if P[s+1]==(0,0):return 'second_zero'
    return 'regular'
def main():
    from collections import Counter
    rng=random.Random(631289)
    cs=read('src/tmp/controls.json')
    a=read('src/receipts/extra63.json')
    b=read('sparse/receipts/extra63.json')
    ctrl=read('src/receipts/isolation63.json')
    hd=read('hoist/receipts/isolation63.json')
    data=[(cs[1],27,d.order),(cs[2],5,d.order),(cs[4],17,d.order),(a[1]['case'],19,ctrl['proposed_order']),
           (b[2]['case'],5,read('sparse/receipts/isolation63.json')['proposed_order'])]
    rows=[]
    for r,s,seq in data:
        i=(s+1)//2;seq=list(seq)
        row=dict(batch=r['batch'],lane=r['lane'],w=r['weight'],s=s,order=seq)
        for tag in ('same_prefix_fixed_last','same_prefix_any_last','swap_boundary'):
            hist=Counter()
            for j in range(32):
                temp=seq[:]
                n=i+(tag!='same_prefix_fixed_last')
                temp[1:n]=rng.sample(seq[1:n],n-1)
                if tag=='swap_boundary':
                    k=rng.randrange(i+1,17)
                    temp[i],temp[k]=temp[k],temp[i]
                d.order=temp;hist[kind(r,s)]+=1
            row[tag]=hist
        d.order=hd['proposed_order'];row['hoist']=kind(r,s)
        rows.append(row);print(row)
    (home/'prefix63.json').write_text(json.dumps(rows,indent=2))
if __name__=="__main__":main()
