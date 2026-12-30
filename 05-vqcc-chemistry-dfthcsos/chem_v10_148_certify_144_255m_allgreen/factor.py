# SPDX-License-Identifier: Apache-2.0
"""Factor the fixed loader circuits into affine products, linear maps and erasure polynomials."""
import guard143,sys,hashlib,zipfile,io,json
from pathlib import Path
sys.path.insert(0,'src')
import kmb77
def h(b):return hashlib.sha256(b).hexdigest()
def factor(ops):
    # Recover the largest symmetric product conjugation in canonical order.
    at=0
    for i,(name,*qs) in enumerate(ops):
        if name!='CCX':continue
        a,b,t=qs
        u,v,w=1<<a,1<<b,1<<t
        last=[129,129,129]
        mode=2
        j=0
        while i-j>at and i+j+1<len(ops) and ops[i-j-1]==ops[i+j+1]:
            op=ops[i-j-1]
            if op[0] not in ('CX','X'):break
            x=128 if op[0]=='X' else op[1]
            y=op[-1]
            if y==b and mode==2 and x!=a and x!=t:new,k=2,x
            elif y==a and mode>=1 and x!=t:new,k=1,x
            elif x==t and y!=a and y!=b:new,k=0,y
            else:break
            if k>=last[new]:break
            mode=new
            last[mode]=k
            if mode==2:v|=1<<x
            elif mode==1:u|=1<<x
            else:w|=1<<y
            j+=1
        yield from linear(ops[at:i-j])
        yield ['product',a,b,t,hex(u),hex(v),hex(w)]
        at=i+j+1
    yield from linear(ops[at:])
def linear(ops):
    i=0
    while i<len(ops):
        op=ops[i];i+=1
        if op[0]=='HMR':
            terms=[]
            while i<len(ops) and ops[i][0] in ('NEG','Z','CZ') and ops[i][-1]==op[2]:
                terms.append(ops[i][1:-1]);i+=1
            yield ['erase',op[1],op[2],terms]
        else:
            assert op[0] in ('CX','X'),op
            x=128 if op[0]=='X' else op[1]
            last=op[-1]
            w=1<<last
            while i<len(ops) and ops[i][:-1]==op[:-1] and ops[i][-1]>last:
                last=ops[i][-1];w|=1<<last;i+=1
            yield ['add',x,hex(w)]
p=Path(sys.argv[1])
assert h(p.read_bytes())=='f5c98b0cb62e4e810e6972c8a3e8162f3d5f2fc86f17cb2951f51377938d19a5'
z=zipfile.ZipFile(p)
src=Path('src')
assert z.read('submission.npz')==(src/'inputs/lower.npz').read_bytes()
dig=hashlib.sha256()
pins=[]
for k in range(15):
    name=f'angle_k_{k}.kmb'
    old=z.read(name)
    raw=old if k else Path('B0_4.kmb').read_bytes()
    if not k:assert h(raw)==json.loads(Path('B0_4.json').read_text())['verify']['sha256']
    dig.update(raw)
    ops=kmb77.decode_kmb(raw)[2]
    assert kmb77.encode_kmb(ops)==raw
    path=src/f'inputs/b{k}.jsonl'
    with path.open('w',newline='\n') as f:
        for line in factor(ops): print(json.dumps(line,separators=(',',':')),file=f)
    pins.append(dict(k=k,sha256=h(raw),upstream=h(old),schedule=h(path.read_bytes())))
    print(k,len(ops),path.stat().st_size)
npz=zipfile.ZipFile(io.BytesIO(z.read('submission.npz')))
for key in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):dig.update(npz.read(key+'.npy'))
assert z.read('tree_edges.npy')==npz.read('tree_edges.npy')
print(dig.hexdigest())
(src/'pins.json').write_text(json.dumps(dict(submission_sha256=dig.hexdigest(),original_zip=h(p.read_bytes()),loaders=pins),indent=2)+'\n')
(src/'NOTICE').write_bytes(b"""Astra 148, 2026. Apache License, Version 2.0.
The numerical input is #144 H1 11/127/35 without modification. B0 adapts
Neon #143 via #144 with prefix replay and #131 rolling quadratic protection.
The other 14 schedules derive from #144 without changing the circuits.
The schedule factorization and build are new. Rebuild, independent audit,
resource controls and certification adapt #134. Prior notices follow and
describe their respective upstream releases only.

"""+z.read('NOTICE')+b'\n'+Path('legacy134/NOTICE').read_bytes())
