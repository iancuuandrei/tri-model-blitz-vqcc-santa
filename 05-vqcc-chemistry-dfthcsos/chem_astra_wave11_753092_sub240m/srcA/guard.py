# SPDX-License-Identifier: Apache-2.0
"""Lower newly synthesized factorizations to sequential circuits."""
from linear import *
import kmb,hashlib
def build(k):
    source=Path('plans',f'angle_k_{k}.plan')
    live={};lines=[];m=0
    used=5 if k in CODED else 3 if k else 0
    def cx(src,dst):
        assert src!=dst
        lines.append(f'CX q{src} q{dst}' if src!='~' else f'X q{dst}')
    def gauges():
        for j in range(used):
            for i in [5,6]:cx(11+7*j+i,46+j)
    def retire(t,fix):
        nonlocal m
        lines.append(f'HMR q{t} b{m}')
        for term in fix:
            op='NEG' if term=='~' else 'CZ q'+term.replace('.',' q') if '.' in term else 'Z q'+term
            lines.append(f'{op} if b{m}')
        m+=1
    def toggle(ops):
        for a,b in ops:cx(a,b)
    gauges()
    for line in source.read_text().splitlines()[4:]:
        op,t,*rest=line.split();t=int(t)
        if 46<=t<46+used:
            if op=='s':
                j=t-46
                assert rest==['=',str([0,0,1,0,1][j]),'*',str([1,2,2,3,3][j])]
            else:assert op=='e'
            continue
        if op=='s':
            mid=rest.index('*');stop=rest.index('>')if '>' in rest else len(rest)
            u,v=rest[1:mid],rest[mid+1:stop]; x=int(u[0]);y=int(v[0])
            ops=[(a,b)for b,r in [(x,u),(y,v)]for a in r[1:]]
            fan=[(t,int(j))for j in rest[stop+1:]]
            if t>=46:
                assert not fan and t not in live
                live[t]=(ops,x,y)
            toggle(ops);toggle(fan)
            lines.append(f'CCX q{x} q{y} q{t}')
            toggle(fan[::-1]);toggle(ops[::-1])
        elif op=='m':
            live.pop(t);retire(t,rest[1:])
        elif op=='e':
            ops,x,y=live.pop(t)
            toggle(ops);retire(t,[f'{x}.{y}']);toggle(ops[::-1])
        elif op=='c':
            for j in rest[1:]:cx(t,int(j))
        else:
            assert op=='l'
            if '~' in rest:cx('~',t)
            for i in rest[rest.index('=')+1:]:cx(int(i),t)
    assert not live
    gauges()
    b=kmb.encode(lines)
    return b,dict(k=k,preloaded=used,ccx=sum(op.startswith('CCX') for op in lines),sha256=hashlib.sha256(b).hexdigest())
def main():
    z=dict(np.load('plans/angles.npz'));w=z['angle_words']
    z.update(dict(np.load('guarded.weights.npz')))
    raw=np.load('guarded.npz')['angle_words']
    support=deadmask(raw,z['tree_edges'])
    assert np.array_equal(w[~support],raw[~support])
    assert np.array_equal(deadmask(w,z['tree_edges']),support)
    assert np.array_equal(w>>6^((w>>5)&1),np.tile(np.stack([(np.arange(A)&m)==m for m in (3,5,6,9,10)],axis=1),15))
    out=Path('best');out.mkdir(exist_ok=True)
    np.savez(out/'submission.npz',**z)
    rows=[]
    for k in range(15):
        b,r=build(k);rows.append(r)
        (out/f'angle_k_{k}.kmb').write_bytes(b)
    print([x['ccx']for x in rows],sum(x['ccx'] for x in rows),flush=True)
    Path('generation.json').write_text(json.dumps(dict(loaders=rows,dead=int(support.sum()),edits=int((w!=raw).sum())),indent=2))
if __name__=='__main__':main()
