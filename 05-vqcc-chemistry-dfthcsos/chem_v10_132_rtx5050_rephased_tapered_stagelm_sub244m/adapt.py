# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
def edit(path,*pairs):
    p=Path(path);s=p.read_text(encoding="utf-8-sig")
    for a,b in pairs:
        assert a in s,a
        s=s.replace(a,b)
    p.write_text('# Modified by FeMoCo #132, Apache-2.0. See NOTICE.\n'+s,encoding='utf8')
edit('device.py',('min(.27,2200','min(.32,2600'),('<=2200','<=2600'),('peak()<300000000','peak()<280000000'),("assert info['max_reserved']", "assert not info['allocated'] and not info['reserved']\n    assert info['max_reserved']"))
edit('trellis.py',('in (12,16)','in (12,16,20,24)'),('def terminal(z,tag,P,l,K=40):','''def terminal(z,tag,P,l,K=40):
    # Quartets are local to banks. Bound the FP32 table to 256 MiB.
    cap=min(2048,1<<(26-(30-int(P.max()).bit_length())))
    if len(z)>cap:
        tiles=[terminal(z[i:i+cap],tag[i:i+cap],P,l,K) for i in range(0,len(z),cap)]
        return tuple(t.cat(a) for a in zip(*tiles))
'''))
edit('absorb.py',('def snap(x):return np.rint(x).clip(-32,31)','from gauge import integer as snap, grid,rephase'),('q=words(x)','q=np.zeros_like(x,dtype="u1");q[:,sel]=grid(x[:,sel])'))
p=Path('absorb.py');s=p.read_text()
s=s[:s.index('def dense(')]+s[s.index('def relax('):s.index('def wave(')]
p.write_text(s)
edit('shared_residue.py',('y=np.clip(np.rint(x),-limit,limit-1).astype(int)','''assert not np.any(d), "Only unconstrained singleton packets for #132"
    assert np.all((x>=-limit-1.e-10)&(x<=limit+1.e-10))
    # +32 is transported exactly through ancestors after packet selection.
    y=np.rint(x).astype(int)'''))
p=Path('NOTICE'); p.write_text('FeMoCo V10 #132. Apache-2.0. Reverse pair and prefix updates to #130, sign transport, exact one-body selection, rank tiling, allocator and terminal grid changes. StageLM and fine4 from #113. Exact gap snap by #126. Only unconstrained packets are used for dense prefix rounding.\n'+p.read_text())

