# SPDX-License-Identifier: Apache-2.0
"""Apply earlier qhdl scripts only to a fully identical central subcircuit.
The hoisted chart change lives strictly outside the checked window.
"""
from pathlib import Path
import hashlib, json, os, re, sys, time
from post import K, ED, np, ROOT, ledger, dump, digest

def signature(k,p,z):
    source=ED.Source(k)
    a=source.at(p)
    b=source.at(z)
    h=hashlib.sha256()
    def feed(arr):
        h.update(len(arr).to_bytes(8,'little'))
        h.update(memoryview(arr))
    feed(k.op_types[p:z])
    for key in ED.U32:
        i='q3' if key.startswith('qqq') else 'q2' if key.startswith('qq') else 'q1' if key=='q0' else key
        feed(source.src[key][a[i]:b[i]])
    assert b['ang']==a['ang']==0
    for tok in source.tags[a['tag']:b['tag']]:feed(tok)
    return h.hexdigest()
def mark(k,which):
    d=dict((tag[7:],int(i)) for tag,i in zip(k.info_tags(),np.flatnonzero(k.op_types==K.INFO_TAG)) if tag.startswith('hybrid/'))
    return d[which]
def transport(base,src,script,dest):
    old=K.read(str(base))
    new=K.read(str(src))
    assert old.num_qubits==new.num_qubits and old.num_bits==new.num_bits
    assert old.registers==new.registers
    windows=[(mark(k,'terminal'),mark(k,'terminal_return'),mark(k,'extract_return')) for k in (old,new)]
    (a,c,z),(a2,c2,z2)=windows
    assert z2-a2==z-a and c2-a2==c-a
    sig=signature(old,a,z)
    assert sig==signature(new,a2,z2)
    def remap(match):
        i=int(match[2])
        assert c<=i<z
        return match[1]+str(i+a2-a)
    text=script.read_text()
    assert '@' not in text and all(re.match(r'^(delete|replace|insert) \d+(?: |$)',line) for line in text.splitlines())
    relocated=re.sub(r'(?m)^((?:delete|replace|insert) )(\d+)',remap,text)
    dest.with_suffix('.qed').write_text(relocated)
    info=ED.edit_file(src,relocated,dest)
    return dict(block_sha256=sig,old_span=[a,z],new_span=[a2,z2],count=info['edits'],output_sha256=info['new_sha'],old_script_sha256=digest(script))
def run(name='early'):
    original=ROOT/'hybrid'
    op=original/'post_0_8'
    new=ROOT/name
    newp=new/'post_0_8'
    if (new/'post_0_8.done').exists():return
    assert (new/'scalar_handoffs.json').exists()
    newp.mkdir(exist_ok=False)
    initial=ledger(new/'full.kmb',new)
    a=transport(original/'full.kmb',new/'full.kmb',op/'retained.qed',newp/'retained.kmb')
    b=transport(op/'retained.kmb',newp/'retained.kmb',op/'merged.qed',newp/'merged.kmb')
    stat=ledger(newp/'merged.kmb',new)
    assert sum(r['static_T'] for r in initial)-sum(r['static_T'] for r in stat)==56
    dump(newp/'post.json',dict(input='full.kmb',output='merged.kmb',transfers=[a,b],
         note='Only terminal_return was edited. Both transfers require an identical instruction stream from terminal up to extract_return, register data and bit and qubit counts.'))
    (new/'post_0_8.done').write_text(str((newp/'merged.kmb').relative_to(ROOT).as_posix())+'\n')
    print('transported and checked',b['output_sha256'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
