# SPDX-License-Identifier: Apache-2.0
"""Reproduce the two reported update schedules and generate constrained alternatives.
Only symbolic word graphs are saved, no VQCC output or instruction binary."""
from pathlib import Path
import runpy,random,hashlib,time,json,psutil
from collections import Counter
root=Path(__file__).resolve().parents[1]
src=root/'neon_fusion'/'check.py'
neon=runpy.run_path(str(src))
receipt=json.loads((src.parent/'receipt.json').read_text(encoding="utf-8-sig"))
def price_and_space(tape,M):
    live={("A",):1,("G",):0}
    hit=Counter()
    peak=0;charge=0;words=0;signs=0
    for cmd in tape:
        kind=cmd[0]
        if kind=="ALLOC_U3":
            assert len(live)==2
            live[("U3",)]=3
            peak=max(peak,13);charge+=42
        elif kind=="FREE_U3":
            assert len(live)==3 and live.pop(("U3",))==3
            signs+=12
        elif kind=="ALLOC":
            assert cmd[1] not in live
            live[cmd[1]]=None
        elif kind=="HMR_FREE":
            _,w,a,b,s=cmd
            assert live[w]==live[a]+(live[b]<<s)
            del live[w]
            signs+=12
        else:
            assert kind=="BURST"
            _,v,x,targets=cmd
            assert v!=x and v in live and x in live
            mask=0;seen=set()
            for s,where in targets.items():
                exponent=live[v]+(live[x]<<s)
                assert 1<=exponent<=M
                mask|=1<<s
                for out in where:
                    assert out not in seen and out not in (v,x)
                    seen.add(out)
                    assert out[1]==exponent
                    if out[0]=="R":hit[out[1]]+=1
                    else:
                        assert out[0]=="T" and live[out] is None
                        live[out]=exponent
            charge+=neon['BURST_COST'][mask]
        words=max(words,len(live)-2)
        peak=max(peak,12*(len(live)-2))
    assert len(live)==2 and hit==Counter(range(1,M+1))
    return dict(T=charge,scratch=peak,HMR=signs,words=words)
def main():
    start=time.monotonic()
    candidates={i:[] for i in range(2,36)}
    totals={}
    for s in (3,4,5,6):
        rng=random.Random(20261227+s)
        for r in range(2,36):
            if s>=5 and 12*s>876-(871-4*(35-r)):break
            M=2*r-3
            cost,cube,tape=neon['compile_step_tape'](M,s,rng)
            meta=price_and_space(tape,M)
            assert cost==meta['T'] and meta['scratch']<=12*s
            candidates[r].append(dict(cap=s,**meta,cube=cube,plan=tape))
        if s in (3,4):
            totals[s]=sum(x[s-3]['T'] for x in candidates.values())
            assert totals[s]==receipt['VERIFIED']['suite_b_directed_47'][f'S{s}_update_only']['fwd_res_ccx']
        print('VERIFIED schedules',s,totals,round(time.monotonic()-start,2),flush=True)
    # Once 8 pairs have been found, their individual high bits
    # can be packed. Pack the 40 upper bits into 39 markers, then add
    # each new high coordinate directly. Net reclaimed is 4*i-31 bits.
    for seed in range(3):
        rng=random.Random(926031+seed)
        for r in range(2,36):
            i=35-r
            cap=(876-(840 if i<8 else 871-4*i))//12
            for s in sorted({3,cap}):
                cost,cube,tape=neon["compile_step_tape"](2*r-3,s,rng)
                meta=price_and_space(tape,2*r-3)
                assert cost==meta["T"] and meta["scratch"]<=12*s
                opts=candidates[r]
                feasible=[o["T"] for o in opts if o["scratch"]<=12*s]
                if cost<min(feasible):
                    opts.append(dict(cap=s,**meta,cube=cube,plan=tape,seed=seed))
        print("VERIFIED additional seed",seed,round(time.monotonic()-start,2),flush=True)
    subtotal=0; choices=Counter()
    for r,opts in candidates.items():
        i=35-r
        Q=840 if i<8 else 871-4*i
        best=min((o for o in opts if o['scratch']+Q<=876),key=lambda a:(a['T'],a['HMR'],a['scratch'],a['cap']))
        subtotal+=best["T"];choices[best['cap']]+=1
    print('PROJECTED packed schedule',subtotal,dict(choices))
    out=dict(VERIFIED=dict(compiler_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        known_costs=totals,seconds=round(time.monotonic()-start,3),peak_RSS_bytes=psutil.Process().memory_info().peak_wset),
        PROJECTED=dict(packed_T_before_replay=subtotal,slots_used=choices),options=candidates)
    (root/'receipts'/'fusion_graphs.json').write_text(json.dumps(out,separators=(',',':'))+"\n",encoding='utf-8')
if __name__=="__main__":main()

