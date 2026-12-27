# SPDX-License-Identifier: Apache-2.0
"""All-x bit packed check of delayed measurement signs. Only snapshots at requested events."""
from time_span import *
def prove(lines,cases):
    events=defaultdict(list)
    for t,terms in cases.items():
        assert lines[t].startswith('HMR ')
        events[t].append((t,[int(lines[t].split()[1][1:])]))
        for i,*qs in terms:
            events[0 if i=='one' else i].append((t,qs))
    X=np.arange(1,N+1,dtype=np.uint32);M=(1<<N)-1
    ll=[pack(((X>>i)&1).astype(np.uint8)) for i in range(22)]+[0]*14
    orig=ll[:];p={j:0 for j in cases};stack=0;bad=set()
    for i,line in enumerate(lines):
        for j,ws in events.get(i,[]):
            assert not stack and not set(ws)&bad
            z=M
            for w in ws:z&=ll[w]
            p[j]^=z
        tok=line.split();op=tok[0];a=[int(w[1:]) for w in tok[1:] if w.startswith('q')]
        if op=='PUSH_CONDITION':stack+=1
        if op=='POP_CONDITION':stack-=1
        if 'if' in tok or stack:
            if op in ('CX','X','CCX'):bad.add(a[-1])
            continue
        if op=='X':ll[a[0]]^=M
        elif op=='CX':ll[a[1]]^=ll[a[0]]
        elif op=='SWAP':ll[a[0]],ll[a[1]]=ll[a[1]],ll[a[0]]
        elif op=='HMR':ll[a[0]]=0;bad.discard(a[0])
        elif op=='CCX':ll[a[2]]^=ll[a[0]]&ll[a[1]]
        elif op=='CSWAP':
            t=ll[a[0]]&(ll[a[1]]^ll[a[2]]);ll[a[1]]^=t;ll[a[2]]^=t
    assert ll==orig and not stack
    return {i:dict(errors=v.bit_count(),first=(v&-v).bit_length() if v else None) for i,v in p.items()}
if __name__=='__main__':
    cases={int(i):d['terms'] for i,d in json.loads((BASE/'receipts/phase_short.json').read_text())['candidates'].items() if 'terms' in d}
    out=prove(source(),cases)
    print(out)
    write('phase_short_exact',dict(check=out,rows=N,identities=cases))
