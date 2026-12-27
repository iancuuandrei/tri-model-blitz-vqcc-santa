# SPDX-License-Identifier: Apache-2.0
"""Exact equality tests for the measured bits driving product replays.
Run with the verified output folder as an argument. Never changes the circuit.
"""
import sys,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
def groups(table):
    out=defaultdict(list)
    for k,v in table.items():out[v].append(k)
    return [g for g in out.values() if len(g)>1]
def main(path):
    data=path.read_bytes()
    lines=[line.split() for line in data.decode().splitlines()]
    paid=Counter(row[-1] for row in lines if row[0]=='CCX' and row[-2]=='if')
    inhibited=[row[1:] for row in lines if row[0]=='BIT_STORE0']
    N=3133452;mask=(1<<N)-1
    x=np.arange(1,N+1,dtype=np.int32)
    def pack(v):
        return int.from_bytes(np.packbits(v,bitorder='little'),'little')
    init=[pack(x>>i&1) for i in range(22)]+[0]*14
    q=init[:];bits={};position={};prepaid=defaultdict(int)
    # Zero outcome projection. Each measured function is captured
    # before its setting-dependent temporary replay. The structural
    # proof independently verifies branch closure.
    for j,row in enumerate(lines):
        op=row[0]
        u=[int(t[1:]) for t in row[1:] if t[0]=='q']
        if op=='HMR':
            b=row[2]
            if b in paid:bits[b]=q[u[0]];position[b]=j
            q[u[0]]=0
        elif len(row)>1 and row[-2]=='if':continue
        elif op=='X':q[u[0]]^=mask
        elif op=='CX':q[u[1]]^=q[u[0]]
        elif op=='CCX':q[u[2]]^=q[u[0]]&q[u[1]]
        elif op=='CSWAP':
            c,a,b=u;h=q[c]&(q[a]^q[b]);q[a]^=h;q[b]^=h
        elif op=='SWAP':a,b=u;q[a],q[b]=q[b],q[a]
        else:assert op in ('APPEND_TO_REGISTER','REGISTER','CZ','Z','Z_POW','PUSH_CONDITION','POP_CONDITION','NEG')
    assert set(bits)==set(paid) and q==init
    def normal(v):return v if not v&1 else v^mask
    duplicates=groups({i:normal(v) for i,v in bits.items()})
    basis={}
    dependencies=[]
    for i,b in enumerate(bits):
        z=normal(bits[b]);comb=1<<i
        while z:
            p=z.bit_length()-1
            if p not in basis:basis[p]=z,comb;break
            vec,bm=basis[p]
            z^=vec;comb^=bm
        if not z:dependencies.append([name for j,name in enumerate(bits) if comb>>j&1])
    print(json.dumps(dict(kmx_sha256=hashlib.sha256(data).hexdigest(),
                     legal_inputs=N,product_repairs=sum(paid.values()),distinct_guards=len(paid),
                     zero_plan_inputs_restored=q==init,disabled_shorter_replays=len(inhibited),
                     equal_up_to_constant=duplicates,rank_mod_constants=len(basis),
                     linear_dependencies_mod_constants=dependencies,
                     scope='Raw measured functions of the product guards only. Carries at other times and changes of frame are outside this test.'),indent=2))
if __name__=='__main__':main(Path(sys.argv[1])/'invsqrt.kmx')

