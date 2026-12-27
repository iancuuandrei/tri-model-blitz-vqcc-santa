# SPDX-License-Identifier: Apache-2.0
"""Certify the five #55 failures using source location traces and archived full-batch masks."""
from pathlib import Path
import json,sys,hashlib
home=Path(__file__).resolve().parent
src=home/'src'
sys.path.insert(0,str(src))
import diagnose63 as d
from diagnose63 import M,v
import isolation63 as chk
read=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))
def controls(name,dig):
    root=home/'control'/name/'receipts'
    return [t for directory in (root,root/'cross')for t in read(directory/('replay-'+dig+'.json'))['cases']]
control=controls("Clean","d504269242bcf1ad")
alt=controls("Full","3f213d07bb4f66eb")
def same(r,cases):
    q,=[c for c in cases if (r['origin'],r['batch'],r['lane'])==(c['origin'],c['batch'],c['lane'])]
    assert all(r[k]==q[k]for k in ('syndrome_sha256','masks_sha256','phase','weight','salt'))
    return q['wrong_bits']
wrong=[list(map(int,l.split()[2:])) for l in (src/'tmp/wrong63.log').read_text().splitlines() if l.startswith('wrong ')]
def capture(row):
    seen={}
    def watch(frame,event,arg):
        if frame.f_code==v.extractor_old.__code__ and event=="line":
            L=frame.f_locals
            if frame.f_lineno==69:
                s=L['s'];slope=v.C.fsqrt(L['P'][s][1])
                seen[s]=dict(slot=s,pivot=L['n'],slope_root=slope,pre=L["e"],e_over_n=M.kmul(L["e"],M.kinv(L["n"])),head=L['P'][s])
            elif frame.f_lineno==71:
                seen[L['s']]['x']=L['x']
        return watch
    _,Y,_,_=v.data8([None]+row['shifted'])
    sys.settrace(watch)
    try:P,_,_=v.extractor_old(Y)
    finally:sys.settrace(None)
    return P,seen
def test():
    out=[]
    rows=read(src/'tmp/controls.json')
    assert len(rows)==len(wrong)==5
    for j,row in enumerate(rows):
        bits=same(row,control)
        assert bits==same(row,alt)==wrong[j] and bits
        z=chk.checked(row,range(2048,2056))
        assert not z['regular'] and z['ratio_exact'] and z['padded'] and z['squarefree']
        rec={k:row[k]for k in ('batch','lane','weight','salt','origin','d')}
        rec.update(wires=len(bits),complete_wire_sets_equal=True,control_return=z['rt'],control_locator_degree=z['degree'])
        if z['place'][0]!='ok':
            i,s,num,den=z['place']
            assert s in ('first','second') and den==[0,0] and any(num) and not z['isolated_second']
            rec.update(cause="singular converter residue",level=i,delta=2048+i,stage=s,numerator=num,denominator=den,
                     caller="polarized_gf16_kernels.py:"+str(1196 if s=='first' else 1208))
        else:
            t,=z['isolated_second'];i=t-1;P,signals=capture(row);sg=signals[i]
            assert sg["x"]==(0,0) and sg['e_over_n']==(sg['slope_root'],0)
            assert P[t]==(0,0) and P[i]!=(0,0) and z['bad']==[i]
            N,D=z["N"],z['D']
            for slot in range(32,i,-1):
                N,D=D,M.padd(M.pmul(v.C.q(v.SLOT_NODE[slot]),N),M.pmul(list(P[slot]),D))
            a=v.SLOT_NODE[i];al=M.alpha(a);q=v.C.q(a)
            rem=M.pmod(D,q)
            prod=M.padd(M.pmul(q,N),M.pmul(list(P[i]),D))
            assert not M.trim(rem) and M.pevalK(D,al)==M.pevalK(prod,al)==(0,0)
            assert M.head_at(P[i],a)!=(0,0)
            rec.update(cause="isolated second head",second=t,lost=i,head_signal=sg,
                    label=d.order[a],quadratic=q,previous_D=D,previous_D_at_alpha=M.pevalK(D,al),new_D_at_alpha=M.pevalK(prod,al),
                    expected_head_at_alpha=M.head_at(P[i],a),recovered_head=(0,0),
                    caller="v8_model.py:69-71, stack/code/npclose.py:_body")
        print(rec['batch'],rec['lane'],rec["d"],rec['cause'],rec.get("head_signal",rec.get("level")),rec.get('expected_head_at_alpha'))
        out.append(rec)
    (home/'witness63.json').write_text(json.dumps(out,indent=2))
if __name__=="__main__":test()
