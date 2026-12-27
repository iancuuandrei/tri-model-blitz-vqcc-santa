"""Independent exact checks on all retained factor lists, including graph samples."""
from pathlib import Path
import hashlib
import json
from itertools import product
import subprocess
import fields as f
import extras


def leaf_validate(rows,b):
    F=f.sub(b)
    for i,j in product(range(2*b),repeat=2):
        got=f.xs(w for a,d,w in rows if a>>i&1 and d>>j&1)
        want=F.index(f.mul(F[1<<(i%b)],F[1<<(j%b)])) if i//b==j//b else 0
        if got!=want:
            raise ValueError('bad subfield dot product')
    assert all(0<u<1<<(2*b) and 0<v<1<<(2*b) and 0<w<1<<b for u,v,w in rows)


def verified(path):
    b,n,t=f.read(path)
    assert all(len(row)==3 and min(row)>0 for row in t)
    name=path.stem
    if 'dot' in name:
        assert n*b==24
        g=list(extras.dot_lift(b,n//2,t))
        extras.verify_dot(g)
        return 'dot',b,n,len(t),g
    if 'leaf' in name:
        assert b==1 and n in (4,6)
        leaf_validate(t,n//2)
        return 'leaf',b,n,len(t),t
    g=f.canonical(path)
    assert all(max(row)<1<<(b*n) and min(row)>0 for row in g)
    return 'mul'+str(b*n),b,n,len(t),g


def run():
    report={}
    with Path('results/pairs.in').open('w') as stream:
        for directory in ['seeds','results']:
            for path in sorted(Path(directory).glob('*.txt')):
                kind,b,n,r,g=verified(path)
                report[str(path)]={'kind':kind,'base_bits':b,'dimension':n,'terms':r,'binary_terms':len(g),
                    'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tensor':'PASS'}
                if kind=='mul12':
                    print(path,len(g),file=stream)
                    for a,d,w in g:
                        print(a,d,w,file=stream)
    Path('results/verified_tensors.json').write_text(json.dumps(report,indent=2))
    print('Exact tensors checked:',len(report),flush=True)
    with Path('results/all_pairs.csv').open('w') as stream:
        subprocess.run(['./all_pairs','results/pairs.in'],stdout=stream,check=True)
    rows=Path('results/all_pairs.csv').read_text().splitlines()[1:]
    assert len(rows)==sum(x['kind']=='mul12' for x in report.values())
    assert all(row.endswith(',16777216,0') for row in rows)
    print('Exhaustive mul12 files:',len(rows))


if __name__=='__main__':
    run()
