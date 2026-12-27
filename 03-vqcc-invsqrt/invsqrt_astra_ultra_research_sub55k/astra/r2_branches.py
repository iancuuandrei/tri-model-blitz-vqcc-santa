"""Exact HMR coefficient proof on every 22-bit word, not a random-seed test.
An outcome is used once, by a conditional CZ or a properly nested repair.
A successful conditional block restores every wire and pays the named sign.
"""
from r2_prefix import *
def prove():
    n=1<<22;allmask=(1<<n)-1
    # Bit i of a Python integer represents a separate input row.
    def packed(xs):return int.from_bytes(np.packbits(xs,bitorder='little').tobytes(),'little')
    def column(j):
        if j<3:return int.from_bytes(bytes([(0xaa,0xcc,0xf0)[j]])*(n//8),'little')
        return int.from_bytes((bytes(1<<(j-3))+b'\xff'*(1<<(j-3)))*(n>>(j+1)),'little')
    state=[column(j) for j in range(22)]+[0]*13
    saved=state[:]
    B,fwd,rev,data=emit()
    measures=set();paid=set()
    counts=Counter()
    def replay(ops):
        lines=iter(ops)
        def block(depth):
            debts={}
            phase=0
            counts['max_nest']=max(counts['max_nest'],depth)
            for ln in lines:
                op,*args=ln.split()
                guard=None
                if 'if' in args:
                    guard=int(args[-1][1:])
                    args=args[:-2]
                    assert op in ('CZ','PUSH_CONDITION') and guard in debts and guard not in paid
                    paid.add(guard)
                if op=='POP_CONDITION':
                    assert depth>0 and not debts
                    return phase
                if op=='PUSH_CONDITION':
                    before=state[:]
                    owed=debts.pop(guard)
                    actual=block(depth+1)
                    assert actual==owed and before==state
                    counts['conditional_blocks']+=1
                elif op=='HMR':
                    q,m=(int(v[1:]) for v in args)
                    assert q<31 and m not in measures
                    measures.add(m)
                    debts[m]=state[q];state[q]=0
                elif op=='NEG':phase^=allmask
                else:
                    ids=[int(a[1:]) for a in args]
                    assert max(ids)<31 and len(ids)==len(set(ids))
                    if op=='X':state[ids[0]]^=allmask
                    elif op=='CX':state[ids[1]]^=state[ids[0]]
                    elif op=='CCX':state[ids[2]]^=state[ids[0]]&state[ids[1]]
                    elif op=='CZ':
                        sign=state[ids[0]]&state[ids[1]]
                        if guard is None:phase^=sign
                        else:
                            assert debts.pop(guard)==sign
                            counts['single_cz']+=1
                    else:raise ValueError(op)
            assert depth==0 and not debts
            return phase
        assert block(0)==0
    replay(fwd)
    assert state[FLAG]==(1<<(THRESH+1))-1
    assert all(state[q]==0 for q in (26,28,29))
    # Independent T1 reference from round-to-nearest integer arithmetic.
    for lo in range(0,n,65536):
        v=np.arange(lo,lo+65536,dtype=I)
        tt=(v*np.where(v<=2030661,225,81)+2)//4
        for j,q in enumerate(data):
            assert (state[q]>>lo)&((1<<65536)-1)==packed(((tt>>j)&1).astype(np.uint8))
    replay(rev)
    assert saved==state and measures==paid==set(range(B.n))
    d=dict(method='all 22-bit words in parallel. inductively checked HMR coefficients and branch rejoin',
        rows=n,restoration=True,measurement_ids=len(measures),paid=len(paid),residual_signs=0,all_outcomes=True,counts=counts)
    print(d)
    save('r2_branches',d,['r2_branches.py','r2_prefix.py','r2_prefix.json','cells.json','prefix.py','common.py'])
if __name__=='__main__':prove()
