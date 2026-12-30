"""Reproduce the 36- and 37-wire controls and probe q26 on all legal inputs.
No changes to the generator. The extra wire is a diagnostic only, never a submission.
"""
import os,sys,types,itertools
from inspect_inv import *
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[env]='1'
sys.path.insert(0,str(key.parent))
import numpy as np
import core,bm,binary
from build import make,simplify
from oracle import config
from prefix import solve

def build_control(extra):
    """Grant an unused q36 during the inverse tail and rows 0..11 only."""
    original=core.plus
    def price(c,src,tgt,*args,**kwargs):
        stage=c.tags[-1][1]
        old=c.extra
        if extra and (stage=='BM_TAIL' or stage=='BM' and tgt[-1]!=34):
            c.extra=old+[36]
        try:
            return original(c,src,tgt,*args,**kwargs)
        finally:
            c.extra=old
    core.plus=bm.plus=price
    try:
        circuit,d=make(config('root'))
    finally:
        core.plus=bm.plus=original
    lines=core.K.kmx_text(circuit,list(range(22))).splitlines()
    while True:
        new=simplify(lines)
        if new==lines:break
        lines=new
    # These two local optimization passes use Q as their affine constant index.
    # Parameterize it for the diagnostic in memory. Assert no other byte changes
    # in the unmodified control.
    mods={}
    for stem in ('affine_erase','clifford'):
        path=key.parent/(stem+'.py')
        m=types.ModuleType(stem+'_probe');m.__file__=str(path)
        src=path.read_text(encoding='utf-8')
        if extra:
            if stem=='affine_erase':src=src.replace('range(37)','range(38)')
            src=src.replace('36','37')
        exec(compile(src,str(path),'exec'),m.__dict__)
        mods[stem]=m
    opt=mods['affine_erase']
    hits=opt.find(lines)
    lines,reductions=mods['clifford'].reduce_circuit(opt.rewrite(lines,hits))
    data=binary.encode('\n'.join(lines)+'\n')
    width=struct.unpack_from('<I',data,20)[0]
    assert width==36+extra
    if extra:(comp/'control_Q37.kmb').write_bytes(data)
    else:assert data==files['key13'].read_bytes()
    plan_price=core.NW.plan(7,3+extra)[1]
    actual=[r[-1] for r in d['rows'] if r[0]=='BM'][1:]
    assert len(actual)==12 and len(set(actual))==1
    return {'width':width,'sha256':hashlib.sha256(data).hexdigest(),
            'static_plan_per_central_row':plan_price,'emitted_per_central_row':actual[0],
            'rows':[r[-1] for r in d['rows'] if r[0] in ('BM','BM_TAIL')],
            'raw':d['estimate'],'affine_rewrites':len(hits)}

N=3133452
def classical(ops,checkpoints,outcome):
    """Bit-parallel data only. Fixed measurement histories, no phase claim."""
    x=np.arange(1,N+1,dtype=np.uint32)
    q=[int.from_bytes(np.packbits((x>>j)&1,bitorder='little'),'little')for j in range(22)]+[0]*14
    mask=(1<<N)-1
    bits=collections.defaultdict(int);stack=[1]
    snaps={}
    for o in ops:
        if o.i in checkpoints:snaps[o.i]=q[:]
        if o.i>=max(checkpoints):break
        g,r=o.gate,o.q
        enabled=stack[-1] and (o.cond==None or bits[o.cond])
        if g=='PUSH':stack.append(enabled)
        elif g=='POP':stack.pop()
        elif enabled:
            if g=='HMR':q[r[0]]=0;bits[o.dest]=outcome
            elif g=='INV':bits[o.dest]^=1
            elif g=='STORE0':bits[o.dest]=0
            elif g=='STORE1':bits[o.dest]=1
            elif g=='X':q[r[0]]^=mask
            elif g=='CX':q[r[1]]^=q[r[0]]
            elif g=='CCX':q[r[2]]^=q[r[0]]&q[r[1]]
            elif g=='SWAP':q[r[0]],q[r[1]]=q[r[1]],q[r[0]]
            elif g=='CSWAP':
                d=q[r[0]]&(q[r[1]]^q[r[2]])
                q[r[1]]^=d;q[r[2]]^=d
            else:assert g in ('ROT','Cliff','T','CZ','Z','CCZ','NEG')
    return snaps

def project(q,positions,target):
    keys=np.zeros(N,np.uint16)
    for j,w in enumerate([target]+positions):
        a=np.unpackbits(np.frombuffer(q[w].to_bytes((N+7)//8,'little'),np.uint8),bitorder='little')[:N]
        keys|=a.astype(np.uint16)<<j
    loc,ix=np.unique(keys,return_index=True)
    bad=np.flatnonzero((loc[1:]>>1)==(loc[:-1]>>1))
    if len(bad):
        p=bad[0]
        return dict(addresses=len(loc)-len(bad),conflicting=len(bad),example_x=[int(ix[p])+1,int(ix[p+1])+1])
    pts=[int(z)>>1 for z in loc]
    y=sum((int(z)&1)<<i for i,z in enumerate(loc))
    cols=[]
    for deg in range(len(positions)+1):
        for item in itertools.combinations(range(len(positions)),deg):
            mask=sum(1<<j for j in item)
            cols.append(sum(int((z&mask)==mask)<<i for i,z in enumerate(pts)))
        if solve(cols,y)!=None:break
    return dict(addresses=len(pts),conflicting=0,min_GF2_degree=deg)

def probe():
    ops=load('key13')
    assert all(26 not in r.q for r in ops[8184:11423])
    out={}
    snapshots=classical(ops,[8184,11423],0)
    q=snapshots[11423]
    assert q[26]==snapshots[8184][26]
    out['q26_ones']=q[26].bit_count()
    out['idle_ops']=11423-8184
    out['q26_changed_between_zero_and_one_measurements']=(q[26]^classical(ops,[11423],1)[11423][26]).bit_count()
    for n in range(4):
        out['divisor_plus_'+str(n)]=project(q,list(range(15,22))+[34,27,29][:n],26)
    out['input_count']=N
    return out

if __name__=='__main__':
    result={'base':build_control(0),'extra':build_control(1),'release':probe()}
    print(json.dumps(result,indent=2))
    (comp/'window.json').write_text(json.dumps(result,indent=2)+'\n')
