# SPDX-License-Identifier: Apache-2.0
"""Run the exact archived additive builder on packed basis pairs and dirty targets.
CNOT and CCX only. Equality of every output plane is equality of the outer
HMR sign for all masks. Validates only the additive window."""
from transport import *
import ast, random
def load():
    arc=src/'vendor/dqi_source.zip'
    assert sha(arc)=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
    with zipfile.ZipFile(arc) as z:
        paths=[p for p in z.namelist()if p.endswith('/field_tensor.py')]
        assert len(paths)==1
        raw=z.read(paths[0])
    tree=ast.parse(raw)
    tree.body=[s for s in tree.body if isinstance(s,ast.FunctionDef)and s.name in ('parity_pivot','accumulate_product')]
    assert len(tree.body)==2
    env={'__builtins__':dict(int=int,enumerate=enumerate,set=set,len=len,reversed=reversed,ValueError=ValueError)}
    exec(compile(tree,paths[0],'exec'),env)
    return env['accumulate_product'],hashlib.sha256(raw).hexdigest()
emit,digest=load()
rng=random.Random(137003)
class B:
    def __init__(self,line):self.line=line;self.t=self.cx_count=0
    def cx(self,x,y):
        assert x!=y
        self.line[y]^=self.line[x];self.cx_count+=1
    def ccx(self,x,y,z):
        assert x!=y and x!=z and y!=z
        self.line[z]^=self.line[x]&self.line[y];self.t+=1
@lru_cache(None)
def controls(nx):
    return [sum(1<<(nx*i+j)for j in range(nx))for i in range(nx)]+[sum(1<<(nx*i+j)for i in range(nx))for j in range(nx)]
def packed(terms,d,z,target):
    r=list(range(2*d+z))
    x,y,v=r[:d],r[d:2*d],r[2*d:]
    dirty=[rng.getrandbits(d*d) for _ in v]
    bits=controls(d)+dirty
    b=B(bits.copy())
    body=[e for e in terms if e[2]]
    emit(b,x,y,v,body)
    assert b.line[:2*d]==bits[:2*d] and b.t==len(body)
    # A packed plane for each one-bit measurement mask contains the sign exponent
    # on every pair. Every other mask is their XOR. Include a dirty-target sign.
    for l,i in enumerate(v):
        correct=sum(((t>>l)&1)<<j for j,t in enumerate(target))
        assert b.line[i]^dirty[l]==correct
    emit(b,x,y,v,list(reversed(body)))
    assert b.line==bits and b.t==2*len(body)
    return [len(r),b.t//2,b.cx_count//2]
def main():
    report=json.loads((root/'results/transport_check.json').read_text())
    assert report['maps_sha256']==sha(root/'results/transport.json')
    maps=json.loads((root/'results/transport.json').read_bytes())
    seeds=[]
    for f in [*sorted((root/'seeds').glob('*.txt')),*sorted((root/'results').glob('best_*.txt'))]:
        t=f.name.split('_')[1 if f.name.startswith('best_')else 0]
        n,h=ref.check(f,t)
        lines=[list(map(int,l.split()))for l in f.read_text().splitlines() if l.strip()]
        d,_,z,r=lines[0]
        target=[ref.oracle(t,1<<i,1<<j)for i in range(d)for j in range(d)]
        w,b,c=packed(lines[1:],d,z,target)
        seeds.append(dict(filename=f.name,sha256=h,width=w,masks=z,basis_pairs=d*d,ccx=b,cx=c))
    terms=json.loads((root/'results/universal_terms.json').read_text())
    physical={}
    for tag in ('68','76'):
        cx=[]
        for item in maps[tag]:
            x,n,w=item['X'],item['N'],item['W']
            body=[(pull(x,l),pull(n,j),act(w,v))for l,j,v in terms]
            t=item['t'];c=item['scale']
            target=[mul(1<<i,1<<j)^(sc(residual(t,sqrt(1<<i),1<<j),c)<<24) for i in range(24)for j in range(24)]
            if tag=='68':assert raw(*item['id'])[0]==target
            width,r,g=packed(body,24,48,target)
            assert width==96 and r==166
            cx.append(g)
        assert len(cx)==180
        physical[tag]=dict(charts=len(cx),basis_pairs=576*len(cx),hmr_exponents=576*48*len(cx),
                ccx_per_window=166,cx_range=[min(cx),max(cx)],local_width=96,extra_qubits=0,internal_hmr=0)
    doc={'VERIFIED':{'primitive_sha256':digest,'seeds':seeds,'transport':physical,'errors':0},
         'limits':'Only additive kernel and outer HMR sign linearity. Not full decoder, real-distribution replays or circuit score.'}
    (root/'results'/'bit_proof.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('VERIFIED',len(seeds),'standard',physical)
if __name__=='__main__':main()
