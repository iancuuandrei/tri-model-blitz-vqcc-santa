# SPDX-License-Identifier: Apache-2.0
"""Reschedule a directed high-register basis using exact GF(2) chronology."""
from generate38 import *

def footprint(path):
    terms,ev,meta=json.loads(Path(path).read_text());g=meta['goal'];k=meta['k']
    y=[x for _,_,u,v,f in terms for x in (u,v)]
    q=qbase.copy();events=['s 46 = 0 * 1','s 47 = 0 * 2','s 48 = 1 * 2','s 49 = 46 * 2']
    for i,(a,b) in enumerate(ev):
        if len(q)==86:
            other=[x for p in ev[i:] for x in p]
            future=[u&v for u,v in ev[i:]]
            phi=choose_phi(list(q.values()),other+future+y,[])
            hits=[j for j,x in q.items() if (x&phi).bit_count()%2]
            assert min(hits)>=50
            t=hits[0]
            if len(hits)>1:
                for j in hits[1:]:q[j]^=q[t]
                events.append('c '+str(t)+' > '+' '.join(map(str,hits[1:])))
            events.append(measure(q,t))
        t=next(j for j in range(50,127) if j not in q)
        events.append(fmt(linear_lookup(q,a),linear_lookup(q,b),t));q[t]=a&b
    assert all(linear_lookup(q,x) is not None for x in y[:g*2])
    pp=Path(str(path)+'.prefix');pp.write_text('\n'.join(events)+'\n')
    assert read_prefix(pp)[0]==q
    return pp,terms,q,meta,len(ev)
