# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# S1 #66, 2026-12-27. Only the two extractor stage totals change.
"""Check binary resources, stage totals, register contents and all postpass deltas."""
import json,sys
from pathlib import Path
import numpy as np
from post import K,digest
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/n).read_text())
def run(variant):
    ledger=read('stack/lowering.json')
    p=root/ledger['selected']
    if not p.is_file():p=root/'dqi.kmb'
    assert p.resolve().is_relative_to(root)
    info=read(p.with_suffix('.resources.json'))
    k=K.read(str(p))
    assert k.num_qubits==info['Q']==889 and k.num_bits==info['num_bits']<699050
    assert info['bytes']==p.stat().st_size
    assert k.counts['angle']==0 and info['Z_POW']==0
    assert digest(p)==ledger['sha256']==info['sha256']
    assert len(k.op_types)==info['ops']
    cnt=sum(int(np.count_nonzero((k.op_types[i:i+1000000]&0x30)==0x30))for i in range(0,len(k.op_types),1000000))
    assert cnt==info['static_T']
    reg=dict(k.registers)
    assert len(k.registers)==len(reg)==4165
    seen=set()
    for prefix,n in [('S',70),('E',4095)]:
        for i in range(n):
            entries=reg[prefix+str(i)]
            assert len(entries)==12
            for typ,q,_ in entries:
                assert typ==(prefix=='S') and (typ,q) not in seen
                assert q<(k.num_qubits if typ else k.num_bits)
                seen.add((typ,q))
    full=variant=='Full'
    assert full or variant=='Clean'
    raw=read('stack/full.resources.json')
    stages={r['stage']:r['static_T']for r in raw['stages'] if r['static_T']}
    expected=dict(extract=55213,terminal=6389,synthesis=27720,converter=42194,
                  chien=44286 if full else 44031,converter_return=47038,synthesis_return=36102,
                  terminal_return=7453,extract_return=59987)
    assert stages==expected and raw['static_T']==sum(stages.values())==326127+255*full
    cache=ledger.get('cached',{})
    saved=42+273+ledger['retain']['toffolis_saved']+ledger['merged']+ledger['rankmerge'].get('toffolis_removed',0)+sum(cache.values())
    assert cnt+saved==raw['static_T']
    summary=dict(variant=variant,sha256=info['sha256'],Q=k.num_qubits,num_bits=k.num_bits,
        highest_index=max(k.num_bits,k.num_qubits)-1,Z_POW=0,bytes=info['bytes'],ops=len(k.op_types),
        S=70,E=4095,width=12,disjoint=True,raw_T=raw['static_T'],saved=saved,static_T=cnt)
    print(summary)
    (root/'receipts'/'resources55.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1])
