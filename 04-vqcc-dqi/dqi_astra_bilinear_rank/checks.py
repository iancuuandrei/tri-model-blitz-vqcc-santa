"""Positive and negative controls for exact checks and saving reduced schemes."""
from pathlib import Path
import json
import subprocess
import tempfile
import fields as f
import extras
from emit import symbolic
from orbits import packed


def controls(root):
    for filename in ['a1_crt00','a2_crt00','a3_ec00','a4_tower00']:
        b,n,t=f.read(f'seeds/{filename}.txt')
        a,d,w=t[0]
        v=1 if w!=1 else 2
        redundant=t[1:]+[(a,d,v),(a,d,w^v)]
        path=root/'redundant.txt'
        extras.write_terms(path,b,n,redundant)
        subprocess.run(['./walk',str(root/'check'),'5000','3131','1','7',str(path)],check=True)
        stats=json.loads((root/'check.json').read_text())
        assert stats['pair_merges']>0 and stats['best_rank']<=len(t)
        reduced=root/f'check_redundant.r{len(t)}.txt'
        assert f.canonical(reduced) and len(f.read(reduced)[2])==len(t)
    b,n,t=f.read('seeds/a1_crt00.txt')
    V=f.layout(b,n)[2]
    conv=f.layout(b,n)[4]
    M=f.layout(b,n)[5]
    pairs=[(i,j) for i in range(n) for j in range(i,n)]
    W=[packed(b,[(conv(f.mul(V[i],V[j]))>>(k*b))&3 for i,j in pairs]) for k in range(n)]
    square=[packed(b,[M[(u>>(2*i))&3][(u>>(2*j))&3] for i,j in pairs]) for u,v,w in t]
    assert all(u==v for u,v,w in t)
    # Synthetic singleton groupings test the complete span test independently
    # of the orbit construction. The 14-term CRT support must be accepted.
    file=root/'control.in'
    file.write_text('2 6 14 14\n'+' '.join(map(str,W))+'\n'+''.join(f'1 {x}\n' for x in square))
    stats=json.loads(subprocess.check_output(['./cyclic',str(file)]))
    assert stats['hits']>=1 and stats['unpruned_supports']==16384
    # Known cyclic regular module with W equal to the full 12-column orbit.
    W=[1<<i for i in range(12)]
    P=[f.xs(W[(i+t)%12] for t in (0,2,6,8)) for i in range(12)]
    file.write_text('1 12 12 1\n'+' '.join(map(str,W+P+[12]+W))+'\n')
    assert json.loads(subprocess.check_output(['./cyclic',str(file)]))['hits']==1
    # A deliberately damaged KMX and a damaged rank-42 factor list must fail.
    bad=root/'bad.kmx'
    lines=Path('primitives/mul12.kmx').read_text().splitlines()
    lines.pop(next(i for i,s in enumerate(lines) if s.startswith('CCX ')))
    bad.write_text('\n'.join(lines))
    try:
        symbolic(bad,'mul12',12,12,36)
    except ValueError as ex:
        assert 'symbolic gate replay mismatch' in str(ex)
    else:
        raise AssertionError('missing CCX accepted')
    g=f.canonical('seeds/a2_crt00.txt')
    a,b,w=g[0]
    g[0]=(a,b,w^(1 if w!=1 else 2))
    file.write_text('damaged 42\n'+''.join(f'{u} {v} {w}\n' for u,v,w in g))
    failed=subprocess.run(['./all_pairs',str(file)],capture_output=True,text=True)
    assert failed.returncode==1 and 'failed for a=' in failed.stderr
    try:
        f.verify_binary(g,[1<<i for i in range(12)])
    except ValueError:
        pass
    else:
        raise AssertionError('damaged factor list accepted')
    return {'split_then_recover_and_validate':4,'cyclic_positive_tests':2,
            'missing_ccx_rejected':True,'corrupt_tensor_rejected':True,'corrupt_pairs_rejected':True}


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir='tmp') as tmp:
        result=controls(Path(tmp))
    Path('results/controls.json').write_text(json.dumps(result,indent=2))
    print(result)
