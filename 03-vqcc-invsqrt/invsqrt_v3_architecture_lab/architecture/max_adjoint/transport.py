"""Reproduce the reverse BM sign-space test. Only reads the frozen source tree."""
from pathlib import Path
import os
for env in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'
import hashlib, itertools, json, random, sys
from collections import Counter

HERE = Path(__file__).resolve().parent
KEY = Path(os.environ.get('KEY13', r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13'))
sys.path.insert(0, str(KEY))
from binary import encode
from core import NW
SHA = '27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737'
START, STOP = 8880, 11632  # zero-indexed without the 23 register lines
N = 11264
GHOST = [508 - 10*t for t in range(13)]
def source():
    kmx = (KEY/'output/invsqrt.kmx').read_text('ascii')
    binary = (KEY/'output/invsqrt.kmb').read_bytes()
    assert hashlib.sha256(binary).hexdigest() == SHA and encode(kmx) == binary
    result = []
    for line in kmx.splitlines()[23:]:
        name, *args = line.split()
        guard = None
        if 'if' in args:
            guard = int(args[-1][1:])
            args = args[:-2]
        result.append((name, tuple(int(x[1:]) for x in args if x[0] in 'qb'), guard))
    return result

def costs(ops):
    a = NW.plan(7,3)
    b = NW.plan(7,4)
    table = []
    for u,v,w in itertools.product((0,1), repeat=3):
        data = Counter()
        branch = {g+j:h for g in GHOST for j,h in enumerate([u,v,w])}
        stack = [True]
        for op,args,guard in ops[START:STOP]:
            on = stack[-1] and (guard is None or branch.get(guard,0))
            if op == 'PUSH_CONDITION': stack.append(on)
            if op == 'POP_CONDITION': stack.pop()
            if op == 'BIT_STORE0' and on: branch[args[0]] = 0
            if on and op in ['CCX','CCZ','CSWAP']: data[op] += 1
        assert len(stack) == 1
        assert data['CCX'] == 13*(8+2*w)
        assert data['CCZ'] == 13*(v+w+u*(1-w))
        table.append([u,v,w,data['CCX']//13,data['CCZ']//13,sum(data.values())//13])
    return dict(plan3=a,plan4=b,uvw_ccx_ccz_total=table,mean=sum(x[-1] for x in table)/8)

def pattern():
    xs = list(range(1,257)) + random.Random(190139).sample(range(257,3133453),N-256)
    planes = [int.from_bytes(bytes(sum(((x>>i)&1)<<j for j,x in enumerate(xs[k:k+8]))
                                    for k in range(0,N,8)), 'little') for i in range(22)]
    return xs,planes + [0]*14

def replay(ops, q0, outcome, carries=None):
    """Fixed transcript. Keep each nonlinear preimage needed in backwards traversal."""
    q,cb,stack = q0.copy(),{},[True]
    ones = (1<<N)-1
    shots,records = {},{}
    placed = 0
    for i,(name,a,g) in enumerate(ops):
        if i==STOP: break
        active = stack[-1] and (g is None or cb[g])
        if name == 'PUSH_CONDITION': stack.append(active)
        elif name == 'POP_CONDITION': stack.pop()
        elif name == 'HMR':
            t,b = a
            cb[b] = int(active and outcome)
            if active:
                if i>=START: records[i] = (name,b,q[t])
                q[t] = 0
        elif active:
            if name == 'X': q[a[0]] ^= ones
            elif name == 'CX': q[a[1]] ^= q[a[0]]
            elif name == 'CCX':
                if i>=START:
                    records[i]=(name,None,q[a[2]])
                    if g is None:
                        placed+=1
                        if placed%8==0:
                            assert a[0]==33 and ops[i+1:i+4]==[
                                ('X',(33,),None),('X',(a[1],),None),('CX',(33,a[2]),None)]
                            if carries is not None:
                                carries[(placed//8-1,8)]=(q[a[0]]&q[a[1]])^q[33]^ones
                q[a[2]] ^= q[a[0]] & q[a[1]]
            elif name == 'CSWAP':
                ctl,t,r = a
                d = q[ctl] & (q[t]^q[r])
                q[t] ^= d
                q[r] ^= d
            elif name == 'SWAP':
                t,r=a
                q[t],q[r]=q[r],q[t]
            elif name == 'BIT_INVERT': cb[a[0]] ^= 1
            elif name == 'BIT_STORE0': cb[a[0]] = 0
            else: assert name in ['CZ','Z','CCZ','Z_POW','NEG'], name
        if i>=START and name == 'BIT_STORE0':
            shots[a[0]]=tuple(q)
        if i>=START and name=='Z' and placed%8 and carries is not None:
            t,k=divmod(placed,8)
            assert g==GHOST[t]-8+k
            carries[t,k]=q[a[0]]
    assert stack==[True] and placed==104
    return q,records,shots

class Space:
    """Online GF(2) column elimination, highest pivot first."""
    def __init__(self):
        self.basis = {}
    def reduce(self,x):
        while x:
            y = self.basis.get(x.bit_length())
            if y is None: break
            x ^= y
        return x
    def put(self,x):
        x=self.reduce(x)
        if not x: return False
        self.basis[x.bit_length()]=x
        return True
    def separator(self,x):
        r=self.reduce(x)
        if not r: return 0
        mask=1<<(r.bit_length()-1)
        for k in sorted(self.basis):
            mask |= ((self.basis[k]&mask).bit_count()%2)<<(k-1)
        assert (mask&x).bit_count()%2
        return mask

class Quadratics:
    def __init__(self):
        self.s = Space()
        self.p = Space()
        self.put((1<<N)-1)
    def put(self,value):
        if self.s.put(value):
            value = list(self.s.basis.values())[-1]
            for other in self.s.basis.values(): self.p.put(value & other)
    def copy(self):
        new=Quadratics()
        new.s.basis=self.s.basis.copy()
        new.p.basis=self.p.basis.copy()
        return new
    def test(self,value):
        mask=self.p.separator(value)
        if mask:
            assert all((mask&a&b).bit_count()%2==0 for a,b in
                       itertools.combinations_with_replacement(self.s.basis.values(),2))
        return dict(signal_rank=len(self.s.basis),quadratic_rank=len(self.p.basis),
                    outside=bool(mask),witness_size=mask.bit_count(),mask=hex(mask))

def run():
    ops=source()
    xs,q0=pattern()
    result=dict(key13=SHA,range=[START,STOP],samples=N,cost=costs(ops),tests=[])
    q,records,shots=replay(ops,q0,0)
    q1,records1,shots1=replay(ops,q0,1)
    assert q==q1 and set(shots)==set(shots1)==set(GHOST)
    ghosts={b for u in GHOST for b in (u,u+1,u+2)}
    assert set(b for _,b,_ in records.values() if b in ghosts)==ghosts
    assert all(records1[i]==val for i,val in records.items() if val[1] in ghosts)
    quad=Quadratics()
    for x in q: quad.put(x)
    masks={}
    for i,(op,b,x) in reversed(records.items()):
        if b in ghosts:
            t=next(t for t,u in enumerate(GHOST) if 0<=b-u<=2)
            j=b-GHOST[t]
            # Grant both low rebuilt carries to the tests for 4 and 6.
            # The u-only branch has neither of these extra products.
            offered=quad.copy()
            if j:
                for w in shots1[GHOST[t]]: offered.put(w)
            check=offered.test(x)
            masks[b]=check.pop('mask')
            entry=dict(row=t,gate=i,bit=b,carry=[2,6,4][j],**check)
            print(entry,flush=True)
            result['tests'].append(entry)
        quad.put(x)
        # All scratch values resurrected transiently when w=1 in any later row
        # are spanned by the input, output and first sweep of that row.
        if op=='CCX' and i in records1: assert records1[i]==records[i]
    assert len(result['tests'])==39
    (HERE/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'witness.json').write_text(json.dumps(dict(xs=xs,masks=masks),separators=(',',':'))+'\n')

if __name__=='__main__': run()
