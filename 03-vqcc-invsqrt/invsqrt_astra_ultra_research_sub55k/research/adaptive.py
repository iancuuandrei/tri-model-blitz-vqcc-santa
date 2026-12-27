# SPDX-License-Identifier: Apache-2.0
"""Install measurement-conditioned selection of the entire inverse adder."""
from burst import *
def switch(z):
    f=z/'vendor/invsqrt_fc_narrow.py'
    replace(f,'def game_add(c, src, tgt, cin, debts, C, top_phase=None, release=None, settle=None):','''def game_add(c, src, tgt, cin, debts, C, top_phase=None, release=None, settle=None,
             last_debt=None, branch=True):''')
    replace(f,'    carry = {0: _lit(cin)}\n    if n == 1:','''    if (branch and top_phase is not None and c.tags[-1][1]=="FIVE"
            and (n,C) in ((9,5),(8,5),(8,3))):
        # The overflow was measured before this inverse. For outcome zero
        # we only need the low n-1 data bits. Its last incoming carry may
        # still owe a forward sign. Pay it as a quadratic before the toggle.
        m=top_phase
        bank=list(c.free)
        start=len(c.ops)
        c.push_cond(m)
        game_add(c,src,tgt,cin,debts,C,top_phase=m,branch=False)
        c.pop_cond()
        assert set(c.free)==set(bank)
        c.free=bank[:]
        c.ops.append(("INV",m))
        c.push_cond(m)
        game_add(c,src[:-1],tgt[:-1],cin,debts,C,
                 last_debt=debts.get(n-2),branch=False)
        c.pop_cond()
        c.ops.append(("INV",m))
        assert set(c.free)==set(bank)
        c.free=bank
        return c.toffolis_exp(c.ops[start:])
    carry = {0: _lit(cin)}
    if n == 1:''')
    replace(f,'        tw = tgt[n - 1]\n        f = _form_s','''        if last_debt is not None:
            repay(n-1,last_debt)
        tw = tgt[n - 1]
        f = _form_s''')
    f=z/'stream.py'
    replace(f,'        if g in ("CBEG", "CEND", "BBEG", "BEND", "NEG"):','''        if g in ("INV","PUSH","POP"):
            end()
            recent=None
            c.ops.append(op)
            continue
        if g in ("CBEG", "CEND", "BBEG", "BEND", "NEG"):''')
    f=z/'vendor/invsqrt_fc_kit.py'
    replace(f,'            if g == "PUSH":\n                self.stack.append','''            if g == "INV":
                self.bits[o[1]]=~self.bits[o[1]]
                continue
            if g == "PUSH":
                self.stack.append''')
    replace(f,'''                self.bits[b] = m
                self.sign ^= q[a] & m
                q[a] = False''','''                act=self._active()
                self.bits[b] = m if act is None else m & act
                self.sign ^= q[a] & self.bits[b]
                if act is None:q[a]=False
                else:q[a]&=~act''')
    i=f.read_text().index('            elif g == "ANDC":\n                _, a, b, t = o')
    j=f.read_text().index('            elif g in ("BBEG", "BEND"',i)
    replace(f,f.read_text()[i:j],'''            elif g in ("ANDC","CANDC","ANDE","CANDE"):
                a,b,t=o[1:4]
                act=self._active()
                val=q[a]&q[b]
                if g in ("CANDC","CANDE"):val &= self.bits[o[4]]
                check=q[t] if g in ("ANDC","CANDC") else q[t]^val
                if self.check and (check if act is None else check&act).any():
                    raise AssertionError(("temporary product",o))
                q[t]^=val if act is None else val&act
            elif g == "CREDIT":
                _, wire,small,large = o
                act=self._active()
                enabled=self.bits[large] if act is None else self.bits[large]&act
                self.sign^=q[wire]&self.bits[small] if act is None else q[wire]&self.bits[small]&act
                self.bits[small]&=~enabled
            elif g == "BST0":
                _, small, large = o
                act=self._active()
                self.bits[small]&=~(self.bits[large] if act is None else self.bits[large]&act)
''')
    replace(f,'        if g == "CBEG":\n            if KMX_CBLOCKS:', '''        if g == "INV":
            lines.append(f"BIT_INVERT b{o[1]}")
            continue
        if g == "CBEG":
            if KMX_CBLOCKS:''')
    replace(z/'binary.py','BIT_STORE0=64)','BIT_STORE0=64,BIT_INVERT=66)')
    f=z/'core.py'
    replace(f,'                return env[x[1]] if x[0] == "v"','                if x[0]=="inv":return not ev(x[1],env)\n                return env[x[1]] if x[0] == "v"')
    replace(f,'            elif g == "PUSH":\n                stack.append','''            elif g == "INV":
                b=op[1]
                cond[b]=("inv",get(b),get(b))
            elif g == "PUSH":
                stack.append''')
    f=z/'ledger.py'
    replace(f,'            return env[x[1]] if x[0] == "v"','            if x[0]=="inv":return not ev(x[1],env)\n            return env[x[1]] if x[0] == "v"')
    replace(f,'        elif toks[0] == "PUSH_CONDITION":','''        elif toks[0] == "BIT_INVERT":
            b=toks[-1]
            cond[b]=("inv",cond[b],cond[b])
        elif toks[0] == "PUSH_CONDITION":''')
    f=z/'audit_cost.py'
    replace(f,"        return env[x[1]] if x[0]=='v'","        if x[0]=='inv':return not ev(x[1],env)\n        return env[x[1]] if x[0]=='v'")
    replace(f,'            assert not stack and not active and toks[-1] not in prev','            assert not active and toks[-1] not in prev')
    replace(f,"        elif op=='PUSH_CONDITION':",'''        elif op=='BIT_INVERT':
            q=toks[-1]
            assert not stack and not active
            prev[q]=('inv',prev[q],prev[q])
        elif op=='PUSH_CONDITION':''')
    replace(f,'The only reachable\nclassical mutation in this generator clears a bit under another bit.','A classical bit may be inverted or cleared under a guard.')
    f=z/'affine_erase.py'
    replace(f,'    enabled=[];commands={}','    enabled=[];commands={};inverted=set()')
    replace(f,"        if op=='PUSH_CONDITION':enabled.append(False);continue","        if op=='BIT_INVERT':inverted.symmetric_difference_update([t[-1]]);continue\n        if op=='PUSH_CONDITION':enabled.append(t[-1] in inverted);continue")
    replace(f,"        if enabled or 'if' in t:continue","        if not all(enabled) or 'if' in t:continue")
    branch_proof(z)
def branch_proof(z):
    f=z/'branches.py'
    replace(f,'def proof_batch(path, rows):','def proof_batch(path, rows, forced):')
    replace(f,'    nq = 1 + max(max(o.q, default=0) for o in ops)','''    # Specialize the two measured overflow flags, leaving all other
    # outcomes symbolic. Each guarded arithmetic path is checked separately.
    inv=set()
    keep=[]
    chosen=[]
    for o in ops:
        if o.code==B.C_BINV:
            assert o.bit in forced and not keep
            inv.symmetric_difference_update([o.bit])
        elif o.code==B.C_PUSH:
            if o.cond in forced:
                keep.append(bool(forced[o.cond])^(o.cond in inv))
            else:
                if all(t is not False for t in keep):chosen.append(o)
                keep.append(None)
        elif o.code==B.C_POP:
            a=keep.pop()
            if a is None and all(t is not False for t in keep):chosen.append(o)
        elif all(t is not False for t in keep):
            if o.cond in forced:
                assert o.code in (B.C_Z,B.C_CZ,B.C_NEG,B.C_CCZ)
                assert o.cond not in inv
                if not forced[o.cond]:continue
            if o.code==B.C_BST0:assert o.bit not in forced
            chosen.append(o)
    assert not keep and not inv
    ops=chosen
    nq = 1 + max(max(o.q, default=0) for o in ops)''')
    replace(f,'            pending[o.bit] = s.q[o.q[0]].copy()','''            pending[o.bit] = s.q[o.q[0]].copy()
            if forced.get(o.bit,1)==0: pending[o.bit].fill(0)''')
    t=f.read_text()
    i,j=t.index('    report=None'),t.index('    print(report, flush=True)')
    replace(f,t[i:j],'''    N=3133452
    coverage=[]
    ops,_,_=B.parse_kmx(path)
    keys=sorted({o.bit for o in ops if o.code==B.C_BINV})
    assert len(keys)==2
    measurements=[o.bit for o in ops if o.code==B.C_HMR]
    assert len(measurements)==len(set(measurements)) and set(keys)<=set(measurements)
    scenarios=[]
    for a in range(1<<len(keys)):
        rep=None
        forced={b:(a>>i)&1 for i,b in enumerate(keys)}
        regions=[]
        for lo in range(1,N+1,393216):
            hi=min(lo+393216,N+1)
            part=proof_batch(path,np.arange(lo,hi,dtype=np.int64),forced)
            assert part['domain']==hi-lo and lo==(1 if not regions else regions[-1][1]+1)
            regions.append([lo,hi-1])
            if rep is None:rep=part
            else:
                assert all(part[k]==v for k,v in rep.items() if k not in ('domain','seconds'))
                rep['domain']+=part['domain']
        assert rep['domain']==N and regions[-1][1]==N
        if not coverage:coverage=regions
        assert coverage==regions
        rep.pop('seconds',None)
        scenarios.append(dict(forced=forced,proof=rep))
    report=dict(kmx_sha256=sha(path),domain=N,measurements=len(measurements),
                residual_signs=0,input_restored=True,scratch_clean=True,
                batches=coverage,scenarios=scenarios,seconds=time.monotonic()-start)
''')
if __name__=='__main__':
    dest=combined(sys.argv[1])
    switch(dest)
