# SPDX-License-Identifier: Apache-2.0
"""Replay qhdl measure-out decisions on the corresponding locally generated KMX."""
from generator import ROOT,sha,compile_binary
import sys,json

def apply(dst,m):
    src=ROOT/'output'/f'm{m}'/'invsqrt.kmx'
    text=src.read_text().splitlines()
    ops=text[23:]
    md=ROOT/'polish'/f'm{m}'
    edits=md/'invsqrt.kmb.edit.txt'
    meta=json.loads((md/'invsqrt.kmb.sites.json').read_text())
    assert meta['circuit_sha256']==sha(src.with_suffix('.kmb'))
    for line in edits.read_text().splitlines():
        if line.startswith('#'):continue
        pos,gates=line.split(' => ')
        i=int(pos.split()[1])
        assert ops[i].startswith('CCX ') and ' if ' not in ops[i]
        ops[i]='\n'.join(gates.split('; '))
    folder=(ROOT/dst/f'm{m}').resolve()
    assert folder.is_relative_to(ROOT)
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'invsqrt.kmx'
    file.write_text('\n'.join(text[:23]+ops)+'\n',newline='\n')
    print(m,file,sha(file))
    if '--compile' in sys.argv:
        info=compile_binary(file)
        assert info['kmb_sha256']==meta['out_sha256'],info
        print(info)
if __name__=='__main__':
    for m in (6,5):apply('polish_text',m)
