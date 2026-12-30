# SPDX-License-Identifier: Apache-2.0
"""Search residue offsets for a compact leading-digit recurrence."""
from high import *
from collections import Counter
def survey():
    v,u=mid_points(14);d=257+2*v
    doc=[]
    for t in (17,16,15,14,13,12):
        v,u=mid_points(min(14,t));d=257+2*v
        h=1<<(27-t);cap=1<<(23-t)
        a=(h+(u>>t))//d
        data={}
        for q in range(128):
            use=v==q
            vals=(h+(u[use]>>t))
            k=257+2*q
            opts=[]
            for b in range(int(h//k)-1,int(h//k)+3):
                delta=vals-b*k
                if delta.min()>=-k and delta.max()<k:
                    opts.append((int(b),int(delta.min()),int(delta.max()),bool(delta.min()>=-cap and delta.max()<cap)))
            data[q]=opts
        free=[q for q,ops in data.items() if not any(o[-1] for o in ops)]
        print(t,'choices',Counter(len(k) for k in data.values()),'wrapped',len(free),'first',free[:18],flush=True)
        if t==15:
            opts=[min(lst,key=lambda z:max(-z[1],z[2])) for lst in data.values()]
            print([o for o in opts if not o[-1]])
            b=np.array([o[0] for o in opts])
            print('changes',[x for x in range(1,128) if b[x]!=b[x-1]])
        doc.append(dict(t=t,data=data,unavoidable_wrap=free))
    write('heads',dict(rows=doc))
if __name__=='__main__':survey()
