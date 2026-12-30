# SPDX-License-Identifier: Apache-2.0
"""Conditional DQI sequence. Only E4..E35 and inverses use a supplied table.
The restored EF phase boundary is verified against the separate field phase receipt.
"""
import json,sys,time,runpy,hashlib,psutil
from collections import Counter
from check import root,old,terms,prior
from linked import Radix,fixture,markers,block,last,check_physical
from cubic import E3,verify
Packer=runpy.run_path(str(old.parent/'chair'/'pack.py'))["Packer"]

dynamic='--space' in sys.argv
def blocks(capacity):
    # Number each unfinished block by its one live endpoint. Spend the slack
    # on the very last block, whose intermediate products never need rebuilding.
    capacity=min(30,capacity)
    assert 8<=capacity<=30
    k=next(n for n in range(1,capacity+1) if n*capacity-n*(n-1)//2>=30)
    sizes=[1]*(k-1)+[capacity-k+1]
    for j in range(k-1):
        sizes[j]+=min(capacity-j-1,30-sum(sizes))
    assert sum(sizes)==30 and all(size+j<=capacity for j,size in enumerate(sizes))
    assert sum(z-1 for z in sizes[:-1])==30-capacity
    return sizes

class Online(Packer):
    # Adapted from the previous round's Apache-2.0 chair/pack.py.
    # New variable grouping follows the exact number of free wires at this slot.
    def toggle_high(self,i):
        if not dynamic:return super().toggle_high(i)
        # XOR the index of the last occupied lane of the 32-bit window.
        r=self.raw[i]
        def update(t,v):
            for b in range(5):
                if (t>>b)&1:
                    r[b]^=v
                    self.ops["CX"]+=1
        if not i:
            for j in range(32):update(j,self.marker[j])
            return
        # E_j = AND_{p>=j}(1+H[i+p]) for j=31..1, E_32=1.
        # h = XOR_{j=1..31} j * (E_j XOR E_{j+1}).
        # Here negative marker controls are explicitly conjugated by X.
        for j in range(1,32):self.marker[i+j]^=self.one
        self.ops["X"]+=31
        for b in range(5):r[b]^=self.one
        self.ops["X"]+=5
        v=self.marker[i+31]
        update(31^30,v)
        def block(start,stop,prev,do_update):
            z=[prev]
            for j in range(start,stop-1,-1):
                z.append(self.product(z[-1],self.marker[i+j]))
                if do_update:update(j^(j-1),z[-1])
            return z
        def free_stack(start,z):
            for a in range(len(z)-1,0,-1):
                self.release(z[a],z[a-1],self.marker[i+start-a+1])
        stack=[]
        start=30
        for length in blocks(876-self.live):
            stop=start-length+1
            z=block(start,stop,v,True)
            if stop>1:
                stack.append((start,stop,v,z[-1]))
                v=z[-1]
                free_stack(start,z[:-1])
            else:free_stack(start,z)
            start=stop-1
        assert start==0
        for start,stop,v,end in reversed(stack):
            z=block(start,stop+1,v,False)
            self.release(end,z[-1],self.marker[i+stop])
            free_stack(start,z)
        for j in range(1,32):self.marker[i+j]^=self.one
        self.ops["X"]+=31

    def __init__(self,n):
        super().__init__(n,[])
    def push(self,word):
        assert len(word)==12
        i=len(self.raw)
        self.raw.append(word[7:]);del word[7:]
        n=1 if i else 32
        self.marker.extend([0]*n)
        self.space(n)
        self.insert(i)
        self.toggle_high(i)
        assert not any(self.raw[i])
        self.raw[i]=None
        self.space(-5)
        assert self.live==840+31-4*(i+1)
    def pop(self,word):
        i=len(self.raw)-1
        assert len(word)==7
        self.raw[i]=[0]*5
        self.space(5)
        self.toggle_high(i)
        self.insert(i)
        release=1 if i else 32
        assert not any(self.marker[-release:])
        del self.marker[-release:]
        self.space(-release)
        word.extend(self.raw.pop())

def norm(ops):
    res=Counter()
    for k,v in ops.items():
        name="CZ_IF" if k.startswith("CZ_IF") else "Z_IF" if k.startswith("Z_IF") else k
        res[name]+=v
    return res
def count(ops):
    return sum(ops.get(k,0) for k in ("CCX","CSWAP","CCZ"))

def run(quick=False):
    policy=next((x.split("=",1)[1] for x in sys.argv if x.startswith("--fused=")),None)
    if policy:assert dynamic and policy in ("neon","early","tuned","group16")
    grouped=policy=="group16"
    first=5 if grouped else (8 if policy in ("early","tuned") else 32)
    if grouped:
        from pack16 import Online16,markers16
        from narrow_cubic import SmallE3
    saved=81 if grouped else 97
    width3=840-saved
    phase_entry=750 if grouped else 731
    def packed_width(i):
        return 855-3*i if grouped else 871-4*i
    begin=time.monotonic()
    verify()
    check_physical()
    n,X,G,S,truth,sha=fixture(quick)
    ref=json.loads((root/"receipts"/"linked.json").read_text(encoding="utf-8"))["VERIFIED"]
    if not quick:assert sha==ref['pair_sha256']
    print("VERIFIED cohort",n,sha,flush=True)
    R=[w[:] for w in S]
    c=Online16(n) if grouped else Online(n)
    if policy:
        from fused import Fused
        f=Fused(n,policy);b=Fused(n,policy)
    else:
        f=Radix(n);b=Radix(n)
    stages={};proof={}
    def endpoint(i,reverse):
        j=2*(34-i)
        if i==32:
            assert c.live==width3 and len(c.marker)==(47 if grouped else 63) and len(c.raw)==32
            assert sum(map(len,R))+len(c.marker)==width3
            values,receipt=(SmallE3 if grouped else E3)(R[:6],n,terms).solve(reverse)
            R[:6]=values
            assert receipt['Q']==(873 if grouped else 875)
        elif i==33:receipt=block(R,n,reverse)
        elif i==34:receipt=last(R,n,reverse)
        else:
            assert c.live==(840 if i<first else packed_width(i))
            R[j:j+2]=[v[:] for v in truth[j:j+2]] if reverse else [X[i][:],G[i][:]]
            return
        if not quick:
            local=json.loads((root/'receipts'/'linked.json').read_text(encoding='utf-8'))
            reference=(json.loads((root/'receipts'/('e3_group16.json' if grouped else 'e3.json')).read_text(encoding='utf-8'))["VERIFIED"]["inverse" if reverse else "forward"]
                       if i==32 else local["E"+str(35-i)][int(reverse)])
            assert reference==receipt
        label="E"+str(35-i)+("_return" if reverse else "")
        stages[label]=receipt["ops"]
        # E3 already includes its spectator count, E2/E1 standalone reports assumed 840 live.
        proof[label]=dict(Q=receipt['Q']-(saved if i!=32 else 0),T=receipt['T'],ledger_sha256=receipt['ledger_sha256'])
    for i in range(35):
        j=2*(34-i)
        if first<=i<=32:
            # Pack the initial group, then one new pair before the next level.
            for h in range(0 if i==first else i-1,i):c.push(R[2*(34-h)])
            assert c.live==packed_width(i)
        assert R[j:j+2]==truth[j:j+2]
        endpoint(i,False)
        assert R[j:j+2]==[X[i],G[i]]
        f.run(R,R[j],R[j+1],35-i)
    stages['prefix_updates']=dict(f.ops)
    for i in range(32,35):c.push(R[2*(34-i)])
    assert c.live==phase_entry and sum(map(len,R))+len(c.marker)==phase_entry
    assert c.marker==(markers16 if grouped else markers)(X,n)
    for i in range(35):
        j=2*(34-i)
        assert R[j]==X[i][:(8 if grouped else 7)] and R[j+1]==G[i]
    stages['pack']=dict(c.ops)
    c.ops.clear()
    # The only stage imported in the interval below. The entire input (markers, low
    # bits, payload, masks by matching seed) agrees with scan_field.json and its output
    # equals the input on every wire, up to the required diagonal phase.
    assert prior['phase_errors']==prior['HMR_coefficient_errors']==prior['input_or_reset_errors']==0
    assert prior['random_n']==102400 and prior['additional_directed_n']==40
    if grouped:
        p16=json.loads((root/'receipts'/'phase16.json').read_text(encoding="utf-8"))["VERIFIED"]
        assert p16["cohorts"]==prior["cohorts"]
        assert p16["phase_errors"]==p16["restoration_errors"]==p16["unpaid_HMR"]==0
        assert p16["ledger"]["peak_Q"]==876 and p16["ledger"]["boundary_Q"]==c.live
        stages["diagonal_from_verified_field_scan"]=p16["ledger"]["ops"]
    else:stages["diagonal_from_verified_field_scan"]=prior['ledger']['by_op']
    print("VERIFIED packed boundary",c.live,"peak",c.peak,flush=True)
    for i in reversed(range(32,35)):c.pop(R[2*(34-i)])
    for i in reversed(range(35)):
        j=2*(34-i)
        b.run(R,R[j],R[j+1],35-i)
        assert R[j:j+2]==[X[i],G[i]]
        endpoint(i,True)
        assert R[j:j+2]==truth[j:j+2]
        if first<=i<=32:
            for h in reversed(range(0 if i==first else i-1,i)):c.pop(R[2*(34-h)])
            if i==first:assert c.live==840 and not c.marker and not c.raw
    stages["unpack"]=dict(c.ops)
    stages["prefix_updates_return"]=dict(b.ops)
    assert c.ops==stages['pack']
    assert R==S and b.ops==f.ops and b.st==f.st and b.log==list(reversed(f.log))
    assert f.peak==b.peak==876 and c.peak==(867 if grouped else (876 if dynamic else 877))
    assert c.live==840
    total=Counter()
    for v in stages.values():total.update(norm(v))
    T=count(total)
    if grouped:
        assert f.ops["CCX"]==40140 and c.ops["CCX"]==861
        assert T==112357
    elif policy:
        assert T==133777-98700+2*f.ops["CCX"]
        assert T<=118351
        if policy=="neon":assert T==118351
    else:assert T==(133777 if dynamic else 135061)
    r0=json.loads((old/'obstructions.json').read_text(encoding='utf-8'))['VERIFIED']['R0']
    margin={q:290e9/r0/q**2-T for q in ((876,877,880,889) if dynamic else (877,880,889))}
    summary={"scope":"Physical pair exchanges E1,E2,E3, reverse, all variable-power updates and staggered EF packing. 32 exchanges each way still supplied by the test table. Phase tested separately on identical inputs.",
        "same_weighted_n":0 if quick else 102400,"shared_directed":0 if quick else 40,"pair_sha256":sha,
        "proven_components_T":T,"partial_peak_Q":max(c.peak,f.peak),"dynamic_packing":dynamic,"block_lengths":[[14]]*34 if grouped else ([blocks(4+4*i) for i in range(1,35)] if dynamic else None),"peak_classical_bits_with_masks":49154 if grouped else 49153,
        "before_E3_Q":width3,"at_phase_entry_Q":phase_entry,"known_exchanges":proof,"cost_by_stage":{k:count(v) for k,v in stages.items()},
        "ops":dict(total),"HMR_coefficients_weighted":0 if quick else total['HMR']*102400,
        "restoration_errors":0,"HMR_unpaid":0,"unexpected_singularities_in_implemented_modules":0,
        "peak_RSS_bytes":psutil.Process().memory_info().peak_wset,"seconds":round(time.monotonic()-begin,3)}
    report={"VERIFIED":summary,
        "PROJECTED":{"combined_remaining_T_exclusive":margin,"average_remaining_per_exchange_direction":{q:b/64 for q,b in margin.items()},
            "global_T":None,"global_Q":None,"net_gain_over_certified":None,"submission_eligible":False},
        "raw_component_ledgers":stages}
    if policy:
        report["fusion"]=f.report()
        summary["update_strategy"]=policy
        summary["first_pack_count"]=first
    print(json.dumps({key:report[key] for key in ["VERIFIED","PROJECTED"]},indent=2))
    name=("fusion_"+policy+".json") if policy else ("chain_space.json" if dynamic else "chain.json")
    if not quick:(root/"receipts"/name).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":run('--quick' in sys.argv)
